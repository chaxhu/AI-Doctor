"""Tests for the training scripts' configuration and data-formatting logic.

Only the pure-Python parts are exercised - loading an 8B model needs a GPU, so
these tests cover the code paths that are easy to get wrong instead: config
precedence, prompt rendering and dataset validation.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import pytest

TRAINING_DIR = Path(__file__).resolve().parents[1] / "training"
sys.path.insert(0, str(TRAINING_DIR))

import finetune_text_cot as text_cot  # noqa: E402
import finetune_vision as vision  # noqa: E402
import utils as training_utils  # noqa: E402


class TestConfigPrecedence:
    def test_defaults_are_used_when_nothing_is_passed(self):
        args = text_cot.parse_args([])
        config = training_utils.load_config(text_cot.DEFAULTS, args)
        assert config["model_name"] == text_cot.DEFAULTS["model_name"]
        assert config["lora_r"] == 16

    def test_cli_flags_override_defaults(self):
        args = text_cot.parse_args(["--lora-r", "64", "--learning-rate", "1e-5"])
        config = training_utils.load_config(text_cot.DEFAULTS, args)
        assert config["lora_r"] == 64
        assert config["learning_rate"] == pytest.approx(1e-5)

    def test_config_file_overrides_defaults(self, tmp_path):
        path = tmp_path / "overrides.json"
        path.write_text(json.dumps({"lora_r": 32, "batch_size": 8}), encoding="utf-8")
        args = text_cot.parse_args(["--config", str(path)])
        config = training_utils.load_config(text_cot.DEFAULTS, args)
        assert config["lora_r"] == 32
        assert config["batch_size"] == 8

    def test_cli_flags_beat_the_config_file(self, tmp_path):
        path = tmp_path / "overrides.json"
        path.write_text(json.dumps({"lora_r": 32}), encoding="utf-8")
        args = text_cot.parse_args(["--config", str(path), "--lora-r", "64"])
        assert training_utils.load_config(text_cot.DEFAULTS, args)["lora_r"] == 64

    def test_missing_config_file_is_reported(self, tmp_path):
        args = text_cot.parse_args(["--config", str(tmp_path / "nope.yaml")])
        with pytest.raises(FileNotFoundError):
            training_utils.load_config(text_cot.DEFAULTS, args)

    def test_a_non_mapping_config_is_rejected(self, tmp_path):
        path = tmp_path / "bad.json"
        path.write_text("[1, 2, 3]", encoding="utf-8")
        args = text_cot.parse_args(["--config", str(path)])
        with pytest.raises(ValueError, match="mapping"):
            training_utils.load_config(text_cot.DEFAULTS, args)

    def test_no_4bit_flag_disables_quantisation(self):
        args = text_cot.parse_args(["--no-4bit"])
        assert training_utils.load_config(text_cot.DEFAULTS, args)["load_in_4bit"] is False

    def test_omitting_no_4bit_keeps_the_default(self):
        args = text_cot.parse_args([])
        assert training_utils.load_config(text_cot.DEFAULTS, args)["load_in_4bit"] is True


class TestTextPromptFormatting:
    def test_prompt_contains_the_question_reasoning_and_answer(self):
        prompt = text_cot.PROMPT_TEMPLATE.format(
            question="What causes a migraine?",
            reasoning="Let me think about the pathophysiology.",
            answer="Neurovascular dysfunction.",
        )
        assert "What causes a migraine?" in prompt
        assert "<think>" in prompt and "</think>" in prompt
        assert prompt.rstrip().endswith("Neurovascular dysfunction.")

    def test_inference_template_stops_at_the_open_think_tag(self):
        prompt = text_cot.INFERENCE_TEMPLATE.format(question="Why do I have a rash?")
        assert prompt.rstrip().endswith("<think>")
        assert "</think>" not in prompt

    def test_format_dataset_produces_a_text_column_ending_in_eos(self):
        datasets = pytest.importorskip("datasets", reason="the 'train' extra is not installed")
        raw = datasets.Dataset.from_dict(
            {
                "Question": ["Q1", "Q2"],
                "Complex_CoT": ["R1", "R2"],
                "Response": ["A1", "A2"],
            }
        )
        formatted = text_cot.format_dataset(raw, "<eos>")
        assert "text" in formatted.column_names
        assert len(formatted) == 2
        for row in formatted:
            assert row["text"].endswith("<eos>")
        assert "Q1" in formatted[0]["text"]


class TestVisionDomains:
    def test_both_domains_from_the_report_are_present(self):
        assert set(vision.DOMAINS) == {"radiology", "dermatology"}

    def test_every_domain_defines_the_required_keys(self):
        required = {
            "dataset_name",
            "image_column",
            "caption_column",
            "instruction",
            "output_dir",
        }
        for name, preset in vision.DOMAINS.items():
            assert required <= set(preset), f"{name} is missing keys"

    def test_domain_presets_fill_unset_fields(self):
        args = vision.parse_args(["--domain", "radiology"])
        config = vision.apply_domain_defaults(training_utils.load_config(vision.DEFAULTS, args))
        assert config["dataset_name"] == "unsloth/Radiology_mini"
        assert "radiographer" in config["instruction"]

    def test_dermatology_preset_is_selected(self):
        args = vision.parse_args(["--domain", "dermatology"])
        config = vision.apply_domain_defaults(training_utils.load_config(vision.DEFAULTS, args))
        assert "dermatologist" in config["instruction"]

    def test_explicit_flags_survive_the_domain_defaults(self):
        args = vision.parse_args(
            ["--domain", "radiology", "--dataset-name", "my/custom-set", "--image-column", "img"]
        )
        config = vision.apply_domain_defaults(training_utils.load_config(vision.DEFAULTS, args))
        assert config["dataset_name"] == "my/custom-set"
        assert config["image_column"] == "img"

    def test_an_unknown_domain_exits_with_guidance(self):
        config = dict(vision.DEFAULTS, domain="cardiology")
        with pytest.raises(SystemExit, match="Unknown domain"):
            vision.apply_domain_defaults(config)

    def test_the_effective_batch_size_matches_the_report(self):
        # The report specifies batch size 2 with 4 accumulation steps.
        assert vision.DEFAULTS["batch_size"] == 2
        assert vision.DEFAULTS["gradient_accumulation_steps"] == 4
        assert vision.DEFAULTS["learning_rate"] == pytest.approx(2e-4)


class TestConversationFormatting:
    def test_builds_a_single_turn_image_exchange(self):
        config = {"image_column": "image", "caption_column": "caption", "instruction": "Describe."}
        conversation = vision.to_conversation({"image": "PIL", "caption": "A chest CT."}, config)
        messages = conversation["messages"]
        assert [m["role"] for m in messages] == ["user", "assistant"]
        assert [part["type"] for part in messages[0]["content"]] == ["text", "image"]
        assert messages[0]["content"][0]["text"] == "Describe."
        assert messages[0]["content"][1]["image"] == "PIL"
        assert messages[1]["content"][0]["text"] == "A chest CT."


class TestColumnValidation:
    def test_accepts_a_dataset_with_the_expected_columns(self):
        class Stub:
            column_names = ["image", "caption", "image_id"]

        config = {"image_column": "image", "caption_column": "caption", "dataset_name": "x"}
        vision.validate_columns(Stub(), config)  # must not raise

    def test_rejects_a_dataset_missing_a_column(self):
        class Stub:
            column_names = ["img", "text"]

        config = {"image_column": "image", "caption_column": "caption", "dataset_name": "x"}
        with pytest.raises(SystemExit, match="were expected"):
            vision.validate_columns(Stub(), config)


class TestUtils:
    def test_unsloth_availability_is_reported_as_a_bool(self):
        assert isinstance(training_utils.unsloth_available(), bool)

    def test_yaml_config_is_read_when_pyyaml_is_present(self, tmp_path):
        pytest.importorskip("yaml")
        path = tmp_path / "c.yaml"
        path.write_text("lora_r: 8\nbatch_size: 1\n", encoding="utf-8")
        assert training_utils._read_config_file(path) == {"lora_r": 8, "batch_size": 1}

    def test_set_seed_runs_without_torch(self):
        training_utils.set_seed(1234)  # must not raise
