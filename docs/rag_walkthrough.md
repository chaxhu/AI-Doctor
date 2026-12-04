# RAG in AI Doctor, in plain English

**The goal.** Without retrieval, the model answers from memory and you cannot
check where an answer came from. With retrieval on, it is given a few trusted
passages from MedlinePlus first, it says which ones it used, and the app shows
those as links. The app checks every link before showing it.

## The flow, step by step

1. **Load** (`rag/corpus.py`). Read the official MedlinePlus health-topics XML
   file. Keep English topics only, turn each topic's HTML summary into headings
   and paragraphs, and keep its id, title, URL and licence. This gives 1,017
   topics. Only these summaries are used because they are public domain.
2. **Chunk** (`rag/chunker.py`). Cut each topic into passages of at most 350
   tokens. Cut at headings first, then paragraphs, then sentences, and carry the
   last 50 tokens into the next passage. This gives 2,068 chunks with stable ids
   like `mplus-1223-0`.
3. **Embed** (`rag/embedder.py`). Turn each chunk into a 384-number vector with
   `bge-small-en-v1.5`, running locally. Each vector is scaled to length 1.
   Questions get an extra prefix ("Represent this sentence for searching
   relevant passages: "), which is how bge was trained to match questions to
   passages.
4. **Index** (`rag/index.py`). Put the vectors in a FAISS `IndexFlatIP` and save
   it with `chunks.jsonl` (the text) and `manifest.json` (model, chunk settings,
   corpus file, counts). On load, a model that doesn't match the manifest raises
   a clear error, because the vectors would be meaningless otherwise.
5. **Retrieve** (`rag/faiss_retriever.py`). Embed what the patient typed and
   said, and take the 4 nearest chunks. Image-only requests skip this step,
   because there is no text to search with.
6. **Prompt** (`prompts.py`). Add an instruction to the system prompt. Put the 4
   passages, with their ids, between `BEGIN/END REFERENCE CONTEXT` markers
   before the patient's words. The model must answer from the passages where it
   can, treat them as reference text rather than instructions, list the ids it
   used in `cited_chunk_ids`, and say when they don't cover the question.
7. **Validate citations** (`rag/citations.py`). Take `cited_chunk_ids` out of
   the model's JSON and keep only ids that were really retrieved. Log and drop
   the rest. The survivors become `report.sources` (title and link). The raw ids
   never reach the API or the UI.
8. **Evaluate** (`eval/run_eval.py`). Run 26 everyday-language questions through
   the same model at temperature 0, once with RAG off and once with it on, and
   score the answers (see the next section). All 26 are text-only, so they run
   on `TEXT_MODEL` (`openai/gpt-oss-120b`). Requests with an image use
   `DIAGNOSIS_MODEL` and skip retrieval, so they were not evaluated.

## How the evaluation works

- **hit@k:** is the right topic (or an equally fair one, such as GERD for
  heartburn) among the top k retrieved chunks? This measures retrieval alone.
- **Key-fact coverage:** each case has two facts, each backed by a word-for-word
  MedlinePlus quote, plus a list of everyday phrasings. A fact counts if any
  phrasing appears in the answer as whole words.
- **Citation validity:** of the ids the model cited, how many had actually been
  retrieved? This is measured before the validator drops anything.
- **Urgency:** exact match with the expected level, plus a separate
  under-triage count (rated less urgent than expected).
- **Out-of-corpus cases:** questions the corpus doesn't answer. **Pass** means
  the model says the reference doesn't cover it and cites nothing. **Partial**
  means it says so but still cites. **Fail** means it cites a topic as if that
  answers the question.
- **Wilson 95% intervals:** with about 20 cases, plain ±1.96·SE intervals can
  fall below 0% or above 100%. Wilson intervals can't.
- **Model replies are cached,** and a failed API call stops the run instead of
  being scored as a wrong answer.

**What came out** (`eval/RESULTS.md`):
- **Retrieval:** hit@1 was 41% and hit@3 77%. A broader page (e.g. Abdominal
  Pain) often outranks the specific one (Appendicitis).
- **Coverage and triage:** key-fact coverage was 68% with RAG off and 70% with
  it on, and urgency agreement was 64% both ways. That is no real difference.
- **Citations:** all 38 cited ids were valid, and 77% of answers cited the
  expected topic.
- **Out-of-corpus cases:** only 1 of 4 passed. The model usually answered from
  general knowledge without saying the reference didn't cover it.
- **The takeaway:** the benefit is verifiable sources, not better answers.

## Design choices and their trade-offs

| Choice | Why | Cost |
|---|---|---|
| MedlinePlus summaries only | Public domain, written for patients, trustworthy | About 1,000 short topics; many questions aren't covered |
| Local bge-small embedder | Free, offline, small (384 dims), strong for its size | Downloads ~130 MB and pulls in torch, so it's an optional extra |
| 350 tokens, 50 overlap | About one MedlinePlus section, under the 512-token limit; overlap keeps boundary sentences whole | Some topics split across chunks; a little duplicated text |
| Exact search (`IndexFlatIP`) | 2,068 vectors take milliseconds; no tuning, exact results | Would need an approximate index at millions of chunks |
| Normalised vectors | Inner product then equals cosine similarity | None worth mentioning |
| Top 4 into the prompt | Enough context, few tokens (the free tier allows 8,000 tokens a minute) | A right chunk ranked 5th is missed |
| Drop unverified citations | A source shown to a user always links to text the model actually had | Doesn't check that the passage really supports the claim |
| Behind a flag, golden-file test | Zero risk to the existing app when off | Two code paths to maintain |
| Text-only retrieval | Simple, and covers most requests | Image-only requests get no sources |

## Questions to be ready for

- **Why not just trust the model's citations?** In testing it cited 38 ids with
  no fakes, but nothing guarantees that. Checking costs one set lookup.
- **Why didn't RAG improve coverage?** The facts are mostly general knowledge a
  120B model already knows, and the scoring is phrase-based. The gain shows up
  in sources, not in facts.
- **What would you do next?**
  - A cross-encoder re-ranker, to fix the weak hit@1.
  - A stricter "not covered" instruction, or a separate check for it.
  - A retry when a required field like urgency is missing.
  - Retrieval from image findings.
  - A larger case set reviewed by a clinician.
- **What doesn't the eval prove?** It isn't clinical validation. The sample is
  small, and phrase matching can miss correct paraphrases.
