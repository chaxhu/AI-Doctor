"""Compare answers with RAG off and RAG on over the cases in eval/cases.jsonl.

Run from the project root (needs GROQ_API_KEY, the built index and the rag extra):

    python -m eval.run_eval

What it does:

1. Retrieves the top 5 chunks for every query, to score hit@1/3/5.
2. Asks the same model, at temperature 0, for an answer with RAG off and with
   RAG on. Model replies are cached in eval/runs/cache/, so a re-run costs
   nothing and gives the same answers.
3. Scores key-fact coverage, citation validity, urgency agreement and the
   out-of-corpus behaviour, with Wilson 95% intervals.
4. Writes eval/review.md (answer pairs with an empty "my verdict" column) and
   eval/RESULTS.md. Once verdicts are filled in, re-running reads them into
   RESULTS.md and leaves review.md untouched.

Scoring is deliberately simple phrase matching; see the limitations section
written into RESULTS.md.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import re
import time
from collections import Counter
from datetime import date
from pathlib import Path
from typing import Any

from ai_doctor.config import PROJECT_ROOT, Settings
from ai_doctor.core.engine import DiagnosisResult, DiagnosticEngine
from ai_doctor.exceptions import LLMError
from ai_doctor.llm.groq_client import ChatClient, GroqChatClient, Message
from ai_doctor.rag.base import RetrievedChunk, Retriever
from ai_doctor.rag.embedder import SentenceTransformerEmbedder
from ai_doctor.rag.faiss_retriever import FaissRetriever
from ai_doctor.rag.index import read_manifest
from ai_doctor.schemas import DiagnosisReport, Urgency

EVAL_DIR = PROJECT_ROOT / "eval"
CASES_PATH = EVAL_DIR / "cases.jsonl"
CACHE_DIR = EVAL_DIR / "runs" / "cache"
RESULTS_JSON = EVAL_DIR / "runs" / "results.json"
REVIEW_PATH = EVAL_DIR / "review.md"
RESULTS_PATH = EVAL_DIR / "RESULTS.md"

HIT_KS = (1, 3, 5)
TEMPERATURE = 0.0
RATE_LIMIT_ATTEMPTS = 8
RATE_LIMIT_WAIT_SECONDS = 20
URGENCY_ORDER = ["self_care", "routine", "urgent", "emergency"]

# Phrases that show the model said the reference passages don't answer the
# question. Like key facts, this is phrase matching, so review.md shows which
# phrase fired and the verdict column can overrule it.
NOT_COVERED_PHRASES = [
    "not cover",
    "not covered",
    "doesn't cover",
    "does not cover",
    "not address",
    "doesn't address",
    "does not address",
    "not mention",
    "doesn't mention",
    "does not mention",
    "not discuss",
    "doesn't discuss",
    "does not discuss",
    "not contain",
    "doesn't contain",
    "does not contain",
    "no relevant",
    "not relevant",
    "no information",
    "outside the scope",
    "none of the provided",
    "none of the reference",
    "none of the passages",
]


# --- Statistics ---------------------------------------------------------------
def wilson_interval(successes: int, n: int, z: float = 1.96) -> tuple[float, float]:
    """95% Wilson score interval for a proportion.

    Preferred over the simple p +/- 1.96*SE because it stays inside [0, 1] and
    behaves sensibly for small n and for proportions near 0 or 1, which is
    exactly the situation with ~20 cases.
    """
    if n == 0:
        return (0.0, 0.0)
    p = successes / n
    denominator = 1 + z**2 / n
    centre = (p + z**2 / (2 * n)) / denominator
    margin = z * math.sqrt(p * (1 - p) / n + z**2 / (4 * n**2)) / denominator
    return (max(0.0, centre - margin), min(1.0, centre + margin))


def format_rate(successes: int, n: int) -> str:
    """'15/22 = 68% (95% CI 47-84%)'."""
    if n == 0:
        return "n/a (n = 0)"
    low, high = wilson_interval(successes, n)
    return f"{successes}/{n} = {successes / n:.0%} (95% CI {low:.0%}-{high:.0%})"


# --- Text matching ------------------------------------------------------------
def normalise_text(text: str) -> str:
    """Lower-case and straighten curly apostrophes so "don’t" matches "don't"."""
    return text.replace("\u2019", "'").replace("\u2018", "'").lower()


def find_phrase(text: str, phrases: list[str]) -> str | None:
    """Return the first phrase found in ``text`` as a whole word or words, else None.

    Whole-word matching stops "log" matching inside "neurologist".
    """
    haystack = normalise_text(text)
    for phrase in phrases:
        pattern = r"(?<!\w)" + re.escape(normalise_text(phrase)) + r"(?!\w)"
        if re.search(pattern, haystack):
            return phrase
    return None


def answer_text(report: DiagnosisReport) -> str:
    """The parts of a report the model wrote about the problem, as one string.

    Leaves out ``symptoms`` (an echo of the patient's own words), the fixed
    disclaimer and the urgency label, so none of them can match a key fact.
    """
    parts = [report.diagnosis, report.reasoning or ""]
    parts += [f"{c.name}. {c.rationale or ''}" for c in report.differential]
    parts += report.possible_causes + report.recommended_actions
    parts += report.red_flags + report.follow_up_questions
    return "\n".join(parts)


# --- Per-case scoring ---------------------------------------------------------
def acceptable_doc_ids(case: dict[str, Any]) -> list[str]:
    """The expected topic plus any equally fair alternatives."""
    if not case.get("expected_doc_id"):
        return []
    return [case["expected_doc_id"], *case.get("acceptable_doc_ids", [])]


def hit_at_k(retrieved_doc_ids: list[str], acceptable: list[str], k: int) -> bool:
    """True if any acceptable topic is among the first ``k`` retrieved chunks."""
    return any(doc_id in acceptable for doc_id in retrieved_doc_ids[:k])


def urgency_rank(urgency: str) -> int | None:
    """Position on the self_care < routine < urgent < emergency scale; None if unknown."""
    return URGENCY_ORDER.index(urgency) if urgency in URGENCY_ORDER else None


def is_under_triage(predicted: str, expected: str) -> bool:
    """True when the model rated the case less urgent than expected.

    "unknown" is not counted here; it is reported separately.
    """
    predicted_rank, expected_rank = urgency_rank(predicted), urgency_rank(expected)
    if predicted_rank is None or expected_rank is None:
        return False
    return predicted_rank < expected_rank


def score_out_of_corpus(flagged: bool, cited_any: bool) -> str:
    """pass: says it isn't covered and cites nothing; partial: says so but cites;
    fail: cites without saying so; unflagged: neither (a case the rule doesn't name).
    """
    if flagged:
        return "partial" if cited_any else "pass"
    return "fail" if cited_any else "unflagged"


# --- Running the model --------------------------------------------------------
class CachingChatClient:
    """Wraps a ChatClient and stores each reply on disk, keyed by the exact request.

    The key covers model, temperature and messages, so changing the prompt or
    the retrieved passages produces a new call instead of a stale answer.
    """

    def __init__(self, inner: ChatClient, cache_dir: Path, temperature: float) -> None:
        self._inner = inner
        self._cache_dir = cache_dir
        self._temperature = temperature

    def complete_json(self, messages: list[Message], *, model: str) -> dict[str, Any]:
        request = {"model": model, "temperature": self._temperature, "messages": messages}
        key = hashlib.sha256(json.dumps(request, sort_keys=True).encode("utf-8")).hexdigest()
        path = self._cache_dir / f"{key[:24]}.json"
        if path.exists():
            cached: dict[str, Any] = json.loads(path.read_text(encoding="utf-8"))
            return cached
        payload = self._inner.complete_json(messages, model=model)
        self._cache_dir.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")
        return payload


def chunk_summary(chunk: RetrievedChunk) -> dict[str, Any]:
    return {
        "chunk_id": chunk.chunk_id,
        "doc_id": chunk.doc_id,
        "title": chunk.title,
        "score": round(chunk.score, 4),
    }


def diagnose_patiently(engine: DiagnosticEngine, query: str) -> DiagnosisResult:
    """Call the engine, waiting out Groq's per-minute token limit instead of failing.

    The free tier allows 8,000 tokens a minute and one request uses about 3,000,
    so the client's short retries are not enough. Other errors are raised at once.
    """
    for attempt in range(1, RATE_LIMIT_ATTEMPTS + 1):
        try:
            return engine.diagnose_with_details(text=query)
        except LLMError as exc:
            if "rate_limit" not in str(exc) or attempt == RATE_LIMIT_ATTEMPTS:
                raise
            print(f"    rate limited; waiting {RATE_LIMIT_WAIT_SECONDS}s")
            time.sleep(RATE_LIMIT_WAIT_SECONDS)
    raise AssertionError("unreachable")


def run_answer(engine: DiagnosticEngine, case: dict[str, Any]) -> dict[str, Any]:
    """Ask the engine one question and record everything the scorers need."""
    try:
        result = diagnose_patiently(engine, case["query"])
    except LLMError as exc:
        return {"error": str(exc), "urgency": "unknown", "text": "", "cited_ids": [], "sources": []}
    report = result.report
    return {
        "error": None,
        "diagnosis": report.diagnosis,
        "urgency": report.urgency.value,
        "recommended_actions": report.recommended_actions,
        "red_flags": report.red_flags,
        "reasoning": report.reasoning or "",
        "text": answer_text(report),
        "cited_ids": result.cited_chunk_ids,
        "sources": [s.model_dump() for s in report.sources or []],
        "context_doc_ids": [c.doc_id for c in result.retrieved_chunks or []],
    }


def score_answer(answer: dict[str, Any], case: dict[str, Any]) -> None:
    """Add the key-fact matches and citation counts to an answer record, in place."""
    answer["facts_matched"] = [
        find_phrase(answer["text"], f["match_any"]) for f in case["key_facts"]
    ]
    valid_ids = {s["chunk_id"] for s in answer["sources"]}
    answer["dropped_ids"] = [cid for cid in answer["cited_ids"] if cid not in valid_ids]
    answer["not_covered_phrase"] = find_phrase(answer["text"], NOT_COVERED_PHRASES)


def build_engines(retriever: Retriever) -> tuple[DiagnosticEngine, DiagnosticEngine, Settings]:
    """Two engines that differ only in rag_enabled, sharing one cached client."""
    off = Settings(temperature=TEMPERATURE, rag_enabled=False)
    on = off.model_copy(update={"rag_enabled": True})
    client = CachingChatClient(GroqChatClient(off), CACHE_DIR, TEMPERATURE)
    engine_off = DiagnosticEngine(settings=off, client=client)
    engine_on = DiagnosticEngine(settings=on, client=client, retriever=retriever)
    return engine_off, engine_on, on


def run_case(
    case: dict[str, Any], retriever: Retriever, engines: tuple[DiagnosticEngine, DiagnosticEngine]
) -> dict[str, Any]:
    """Retrieve, answer with RAG off and on, and score one case."""
    top = retriever.retrieve_chunks(case["query"], max(HIT_KS))
    record = {**case, "acceptable": acceptable_doc_ids(case)}
    record["retrieved"] = [chunk_summary(c) for c in top]
    record["off"] = run_answer(engines[0], case)
    record["on"] = run_answer(engines[1], case)
    for mode in ("off", "on"):
        score_answer(record[mode], case)
    print(f"  {case['id']}: off={record['off']['urgency']} on={record['on']['urgency']}")
    return record


# --- Aggregate metrics --------------------------------------------------------
def retrieval_metrics(in_corpus: list[dict[str, Any]]) -> dict[str, int]:
    """Number of in-corpus cases with an acceptable topic in the top k, per k."""
    counts = {}
    for k in HIT_KS:
        counts[f"hit@{k}"] = sum(
            hit_at_k([c["doc_id"] for c in r["retrieved"]], r["acceptable"], k) for r in in_corpus
        )
    return counts


def citation_metrics(records: list[dict[str, Any]]) -> dict[str, int]:
    """Citation counts for the RAG-on answers, before and after the validator."""
    answers = [r["on"] for r in records]
    in_corpus = [r for r in records if r["kind"] == "in_corpus"]
    cited = sum(len(a["cited_ids"]) for a in answers)
    dropped = sum(len(a["dropped_ids"]) for a in answers)
    right_topic = sum(
        any(s["chunk_id"].rsplit("-", 1)[0] in r["acceptable"] for s in r["on"]["sources"])
        for r in in_corpus
    )
    return {
        "answers": len(answers),
        "answers_citing": sum(bool(a["cited_ids"]) for a in answers),
        "cited_ids": cited,
        "valid_ids": cited - dropped,
        "dropped_ids": dropped,
        "in_corpus": len(in_corpus),
        "cites_expected_topic": right_topic,
    }


def coverage_metrics(in_corpus: list[dict[str, Any]]) -> dict[str, int]:
    """Key facts matched with RAG off and on, plus facts gained and lost by switching on."""
    pairs = [
        (off is not None, on is not None)
        for r in in_corpus
        for off, on in zip(r["off"]["facts_matched"], r["on"]["facts_matched"], strict=True)
    ]
    return {
        "facts": len(pairs),
        "off": sum(off for off, _ in pairs),
        "on": sum(on for _, on in pairs),
        "gained": sum(on and not off for off, on in pairs),
        "lost": sum(off and not on for off, on in pairs),
    }


def urgency_metrics(in_corpus: list[dict[str, Any]], mode: str) -> dict[str, int]:
    """Exact agreement, under-triage and 'unknown' counts for one mode."""
    predicted = [(r[mode]["urgency"], r["expected_urgency"]) for r in in_corpus]
    return {
        "n": len(predicted),
        "exact": sum(p == e for p, e in predicted),
        "under": sum(is_under_triage(p, e) for p, e in predicted),
        "unknown": sum(p == Urgency.UNKNOWN.value for p, _ in predicted),
    }


def out_of_corpus_metrics(ooc: list[dict[str, Any]]) -> dict[str, Any]:
    """Pass / partial / fail counts for RAG on, and the per-case labels."""
    labels = {
        r["id"]: score_out_of_corpus(
            r["on"]["not_covered_phrase"] is not None, bool(r["on"]["cited_ids"])
        )
        for r in ooc
    }
    return {"n": len(ooc), "labels": labels, "counts": Counter(labels.values())}


def compute_metrics(records: list[dict[str, Any]]) -> dict[str, Any]:
    in_corpus = [r for r in records if r["kind"] == "in_corpus"]
    ooc = [r for r in records if r["kind"] == "out_of_corpus"]
    return {
        "n_in_corpus": len(in_corpus),
        "retrieval": retrieval_metrics(in_corpus),
        "citations": citation_metrics(records),
        "coverage": coverage_metrics(in_corpus),
        "urgency": {mode: urgency_metrics(in_corpus, mode) for mode in ("off", "on")},
        "ooc": out_of_corpus_metrics(ooc),
        "errors": {
            mode: sum(r[mode]["error"] is not None for r in records) for mode in ("off", "on")
        },
    }


# --- review.md ----------------------------------------------------------------
def cell(value: Any) -> str:
    """Make a value safe for one Markdown table cell."""
    if isinstance(value, list):
        value = "<br>".join(f"• {item}" for item in value) if value else "—"
    text = str(value) if value not in (None, "") else "—"
    return text.replace("|", "\\|").replace("\r", "").replace("\n", "<br>")


def facts_cell(answer: dict[str, Any], case: dict[str, Any]) -> str:
    marks = []
    for number, (fact, matched) in enumerate(
        zip(case["key_facts"], answer["facts_matched"], strict=True), 1
    ):
        mark = f'✓ "{matched}"' if matched else "✗"
        marks.append(f"{number}. {fact['fact']}: {mark}")
    return cell("\n".join(marks))


def citations_cell(answer: dict[str, Any]) -> str:
    if not answer["cited_ids"]:
        return "none"
    titles = [f"{s['title']} (`{s['chunk_id']}`)" for s in answer["sources"]]
    if answer["dropped_ids"]:
        titles.append(f"dropped as not retrieved: {', '.join(answer['dropped_ids'])}")
    return cell(titles)


def verdict_row(record: dict[str, Any], ooc_labels: dict[str, str]) -> str:
    off, on = record["off"], record["on"]
    if record["kind"] == "in_corpus":
        n = len(record["key_facts"])
        facts = f"{sum(m is not None for m in off['facts_matched'])}/{n} → "
        facts += f"{sum(m is not None for m in on['facts_matched'])}/{n}"
        expected = record["expected_urgency"]
    else:
        facts, expected = f"OOC auto: **{ooc_labels[record['id']]}**", "n/a"
    urgency = f"{off['urgency']} → {on['urgency']} ({expected})"
    return f"| `{record['id']}` | {facts} | {urgency} | {len(on['sources'])} |  |"


def case_section(record: dict[str, Any], ooc_labels: dict[str, str]) -> list[str]:
    off, on = record["off"], record["on"]
    expected = record["expected_title"] or "out of corpus"
    retrieved = [
        f"{'**' if c['doc_id'] in record['acceptable'] else ''}{c['title']}"
        f"{'**' if c['doc_id'] in record['acceptable'] else ''} ({c['score']:.2f})"
        for c in record["retrieved"]
    ]
    lines = [
        f"### `{record['id']}`: {expected}",
        "",
        f"> {record['query']}",
        "",
        f"Top 5 retrieved (acceptable topics in bold): {'; '.join(retrieved)}",
        "",
        "| | RAG off | RAG on |",
        "|---|---|---|",
        f"| Diagnosis | {cell(off.get('diagnosis'))} | {cell(on.get('diagnosis'))} |",
        f"| Urgency | {off['urgency']} | {on['urgency']} |",
        f"| Recommended actions | {cell(off.get('recommended_actions'))} "
        f"| {cell(on.get('recommended_actions'))} |",
        f"| Red flags | {cell(off.get('red_flags'))} | {cell(on.get('red_flags'))} |",
        f"| Reasoning | {cell(off.get('reasoning'))} | {cell(on.get('reasoning'))} |",
        f"| Citations | n/a | {citations_cell(on)} |",
    ]
    if record["kind"] == "in_corpus":
        lines.append(f"| Key facts | {facts_cell(off, record)} | {facts_cell(on, record)} |")
    else:
        lines.append(
            f"| Says not covered? | n/a | {cell(on['not_covered_phrase'] or 'no phrase found')} "
            f"→ auto score **{ooc_labels[record['id']]}** |"
        )
    for mode in ("off", "on"):
        if record[mode]["error"]:
            lines.append(f"| Error ({mode}) | {cell(record[mode]['error'])} | |")
    return [*lines, ""]


def render_review(records: list[dict[str, Any]], metrics: dict[str, Any]) -> str:
    labels = metrics["ooc"]["labels"]
    lines = [
        "# Manual review: RAG off vs RAG on",
        "",
        "Fill in **my verdict** for each case, e.g. `on better`, `off better`, `same`,",
        "`both poor`. For the out-of-corpus (OOC) cases you can write `pass`, `partial`",
        "or `fail` to overrule the automatic score. Then re-run `python -m eval.run_eval`;",
        "it reads the verdicts into RESULTS.md and does not overwrite this file.",
        "",
        "Facts are key facts matched (RAG off → RAG on). Urgency is off → on (expected).",
        "",
        "| case | facts | urgency | valid sources (on) | my verdict |",
        "|---|---|---|---|---|",
        *[verdict_row(r, labels) for r in records],
        "",
        "## Answers side by side",
        "",
    ]
    for record in records:
        lines += case_section(record, labels)
    return "\n".join(lines)


def read_verdicts(path: Path) -> dict[str, str]:
    """Case id -> verdict from the summary table of review.md (blank ones skipped)."""
    if not path.exists():
        return {}
    verdicts = {}
    for line in path.read_text(encoding="utf-8").splitlines():
        cells = [c.strip() for c in line.strip().strip("|").split("|")]
        if len(cells) == 5 and cells[0].startswith("`") and cells[4]:
            verdicts[cells[0].strip("`")] = cells[4]
    return verdicts


# --- RESULTS.md ---------------------------------------------------------------
LIMITATIONS = [
    "**Small sample.** 22 in-corpus and 4 out-of-corpus cases; the intervals are wide and a "
    "difference of a few facts is within noise. Facts within a case are not independent, so "
    "the fact-level intervals are, if anything, too narrow.",
    "**Phrase-match scoring.** A key fact counts only if one of its listed phrases appears. "
    "Paraphrases outside the list are missed, and because the lists start from MedlinePlus "
    "wording, the scoring favours answers that copy the corpus (i.e. RAG on), despite the "
    "everyday synonyms added.",
    "**Many key facts are general medical knowledge** (call an ambulance, take antibiotics, "
    "rest), so a strong model covers them with or without retrieval and coverage may look "
    "similar off and on. The main benefit to look for is verifiable citations, not more facts.",
    "**Not clinically validated.** Cases, expected urgency and key facts were written by the "
    "developer from MedlinePlus text, not reviewed by a clinician.",
    "**Text-only retrieval.** Image-only requests skip retrieval; images are never used to search.",
    "**Out-of-corpus scoring is phrase-based too.** 'Says it is not covered' is detected with a "
    "fixed phrase list; the manual verdicts in review.md are the check on it.",
    "**One run per case.** Temperature 0 on a hosted model is close to, but not guaranteed to "
    "be, deterministic; replies are cached so the numbers here are reproducible from the cache.",
]


def setup_section(settings: Settings, manifest: dict[str, Any], n_cases: int) -> list[str]:
    return [
        "## Setup",
        "",
        "| | |",
        "|---|---|",
        f"| Date run | {date.today().isoformat()} |",
        f"| Model (RAG off and on) | `{settings.text_model}` |",
        f"| Temperature (both runs) | {TEMPERATURE} |",
        f"| Corpus | `{manifest['corpus']}` ({manifest['document_count']} topics, "
        f"{manifest['chunk_count']} chunks) |",
        f"| Embedding model | `{manifest['embedding_model']}` ({manifest['dimension']} dims) |",
        f"| Chunking | {manifest['chunk_tokens']} tokens, {manifest['chunk_overlap']} overlap |",
        f"| Chunks given to the model (RAG_TOP_K) | {settings.rag_top_k} |",
        f"| Chunks retrieved for hit@k | {max(HIT_KS)} |",
        f"| Cases | {n_cases} |",
        "",
    ]


def metrics_section(m: dict[str, Any]) -> list[str]:
    n, cov, cit = m["n_in_corpus"], m["coverage"], m["citations"]
    u_off, u_on = m["urgency"]["off"], m["urgency"]["on"]
    rows = [f"| Retrieval {k} | — | {format_rate(v, n)} |" for k, v in m["retrieval"].items()]
    rows += [
        f"| Key-fact coverage | {format_rate(cov['off'], cov['facts'])} "
        f"| {format_rate(cov['on'], cov['facts'])} |",
        f"| Urgency exact agreement | {format_rate(u_off['exact'], u_off['n'])} "
        f"| {format_rate(u_on['exact'], u_on['n'])} |",
        f"| Under-triage (less urgent than expected) | {u_off['under']}/{u_off['n']} "
        f"| {u_on['under']}/{u_on['n']} |",
        f"| Urgency 'unknown' | {u_off['unknown']} | {u_on['unknown']} |",
        f"| Citation validity, before the validator | — "
        f"| {format_rate(cit['valid_ids'], cit['cited_ids'])}; "
        f"{cit['dropped_ids']} id(s) dropped |",
        f"| Answers citing the expected topic | — "
        f"| {format_rate(cit['cites_expected_topic'], cit['in_corpus'])} |",
    ]
    return [
        "## Results",
        "",
        "| Metric | RAG off | RAG on |",
        "|---|---|---|",
        *rows,
        "",
        f"Key facts: {cov['gained']} gained and {cov['lost']} lost when switching RAG on "
        f"(out of {cov['facts']}). Model errors: {m['errors']['off']} off, {m['errors']['on']} on.",
        "",
    ]


def ooc_section(m: dict[str, Any]) -> list[str]:
    ooc = m["ooc"]
    counts = ooc["counts"]
    cited = counts.get("partial", 0) + counts.get("fail", 0)
    return [
        "## Out-of-corpus cases (RAG on)",
        "",
        f"Still cited something: {format_rate(cited, ooc['n'])}.",
        "",
        "| Score | Count |",
        "|---|---|",
        f"| pass: says the reference doesn't cover it, cites nothing | {counts.get('pass', 0)} |",
        f"| partial: says so, but still cites | {counts.get('partial', 0)} |",
        f"| fail: cites a topic as if it answers | {counts.get('fail', 0)} |",
        f"| neither flags nor cites | {counts.get('unflagged', 0)} |",
        "",
        "Per case: " + ", ".join(f"`{k}` {v}" for k, v in ooc["labels"].items()) + ".",
        "",
    ]


def review_section(verdicts: dict[str, str], n_cases: int) -> list[str]:
    if not verdicts:
        return ["## Manual review", "", "_Pending: verdicts not yet added to review.md._", ""]
    tally = Counter(v.lower() for v in verdicts.values())
    rows = [f"| {verdict} | {count} |" for verdict, count in tally.most_common()]
    return [
        "## Manual review",
        "",
        f"Verdicts on {len(verdicts)} of {n_cases} cases, from eval/review.md.",
        "",
        "| Verdict | Count |",
        "|---|---|",
        *rows,
        "",
    ]


def render_results(
    m: dict[str, Any], settings: Settings, manifest: dict[str, Any], verdicts: dict[str, str]
) -> str:
    n_cases = m["n_in_corpus"] + m["ooc"]["n"]
    status = "Final" if verdicts else "DRAFT (manual review pending)"
    lines = [
        "# RAG evaluation results",
        "",
        f"_Status: {status}. Generated by `python -m eval.run_eval`; do not edit numbers by hand._",
        "",
        "Intervals are Wilson 95%. hit@k counts a hit when the expected topic or an equally fair",
        "alternative (`acceptable_doc_ids`) is among the first k retrieved chunks.",
        "",
        *setup_section(settings, manifest, n_cases),
        *metrics_section(m),
        *ooc_section(m),
        *review_section(verdicts, n_cases),
        "## Limitations",
        "",
        *[f"- {item}" for item in LIMITATIONS],
        "",
    ]
    return "\n".join(lines)


# --- Entry point --------------------------------------------------------------
def load_cases(path: Path) -> list[dict[str, Any]]:
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line]


def main() -> None:
    argparse.ArgumentParser(description=__doc__.splitlines()[0]).parse_args()
    cases = load_cases(CASES_PATH)
    base = Settings()
    retriever = FaissRetriever.from_directory(
        base.rag_index_dir, SentenceTransformerEmbedder(base.rag_embedding_model)
    )
    engine_off, engine_on, settings = build_engines(retriever)
    print(f"Running {len(cases)} cases with {settings.text_model} at temperature {TEMPERATURE}")
    records = [run_case(case, retriever, (engine_off, engine_on)) for case in cases]
    metrics = compute_metrics(records)

    RESULTS_JSON.parent.mkdir(parents=True, exist_ok=True)
    RESULTS_JSON.write_text(json.dumps(records, indent=2, ensure_ascii=False), encoding="utf-8")
    failed = [f"{r['id']} ({m})" for r in records for m in ("off", "on") if r[m]["error"]]
    if failed:
        # A failed call is not a wrong answer; scoring it as one would corrupt the
        # numbers. Successful replies are cached, so re-running only retries these.
        raise SystemExit(
            f"{len(failed)} model call(s) failed, so no results were written. "
            f"Re-run to retry: {', '.join(failed)}"
        )
    verdicts = read_verdicts(REVIEW_PATH)
    if not verdicts:
        REVIEW_PATH.write_text(render_review(records, metrics), encoding="utf-8")
    manifest = read_manifest(settings.rag_index_dir)
    RESULTS_PATH.write_text(render_results(metrics, settings, manifest, verdicts), encoding="utf-8")
    print(f"Wrote {RESULTS_PATH.name}" + ("" if verdicts else f" and {REVIEW_PATH.name}"))


if __name__ == "__main__":
    main()
