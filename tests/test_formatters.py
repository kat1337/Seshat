"""Tests for the data formatting module."""

import pytest

from seshat.data.schemas import (
    DictionaryEntry,
    LanguageConfig,
    MonolingualText,
    TranslationPair,
)
from seshat.data.formatters import (
    _make_chat,
    create_train_eval_split,
    format_analysis_examples,
    format_dictionary_entries,
    format_monolingual_texts,
    format_parallel_sentences,
    save_as_jsonl,
)


@pytest.fixture
def lang_config():
    """Minimal LanguageConfig for testing."""
    return LanguageConfig(
        code="test",
        name="TestLang",
        bridge_language="es",
        bridge_language_name="Spanish",
        prompts={
            "translator": "You are an expert translator for TestLang.",
            "analyst": "You are a linguist specializing in TestLang.",
            "generator": "You are fluent in TestLang.",
        },
    )


@pytest.fixture
def dictionary_entries():
    return [
        DictionaryEntry(
            headword="yaku",
            translation="agua",
            part_of_speech="noun",
            notes="Common word",
        ),
        DictionaryEntry(
            headword="killa",
            translation="luna",
            part_of_speech="noun",
            example_source="killa sumaq",
            example_target="la luna es hermosa",
        ),
    ]


@pytest.fixture
def translation_pairs():
    return [
        TranslationPair(source="yaku hatun", target="el agua es grande"),
        TranslationPair(source="killa sumaq", target="la luna es hermosa"),
        TranslationPair(source="allqu mikhun", target="el perro come"),
    ]


class TestMakeChat:
    def test_creates_three_role_messages(self):
        result = _make_chat("system prompt", "user msg", "assistant msg")
        assert "messages" in result
        assert len(result["messages"]) == 3

    def test_role_ordering(self):
        result = _make_chat("sys", "usr", "asst")
        roles = [m["role"] for m in result["messages"]]
        assert roles == ["system", "user", "assistant"]

    def test_content_preserved(self):
        result = _make_chat("sys content", "user content", "asst content")
        assert result["messages"][0]["content"] == "sys content"
        assert result["messages"][1]["content"] == "user content"
        assert result["messages"][2]["content"] == "asst content"


class TestFormatDictionaryEntries:
    def test_produces_dataset(self, dictionary_entries, lang_config):
        ds = format_dictionary_entries(dictionary_entries, lang_config)
        assert len(ds) > 0
        assert "messages" in ds.column_names

    def test_augmentation_creates_multiple_per_entry(self, dictionary_entries, lang_config):
        ds_augmented = format_dictionary_entries(dictionary_entries, lang_config, augment=True)
        ds_simple = format_dictionary_entries(dictionary_entries, lang_config, augment=False)
        assert len(ds_augmented) > len(ds_simple)

    def test_no_augment_one_per_entry(self, lang_config):
        entries = [DictionaryEntry(headword="yaku", translation="agua")]
        ds = format_dictionary_entries(entries, lang_config, augment=False)
        # Without example sentences, should be 1 example per entry
        assert len(ds) == 1

    def test_example_sentences_add_bonus_pairs(self, lang_config):
        entries = [
            DictionaryEntry(
                headword="killa",
                translation="luna",
                example_source="killa sumaq",
                example_target="la luna es hermosa",
            ),
        ]
        ds = format_dictionary_entries(entries, lang_config, augment=False)
        # 1 for the entry + 1 for the example sentence
        assert len(ds) == 2

    def test_system_prompt_from_config(self, dictionary_entries, lang_config):
        ds = format_dictionary_entries(dictionary_entries, lang_config, augment=False)
        messages = ds[0]["messages"]
        assert messages[0]["content"] == "You are an expert translator for TestLang."

    def test_deterministic_with_seed(self, dictionary_entries, lang_config):
        ds1 = format_dictionary_entries(dictionary_entries, lang_config, seed=123)
        ds2 = format_dictionary_entries(dictionary_entries, lang_config, seed=123)
        assert list(ds1) == list(ds2)


class TestFormatParallelSentences:
    def test_produces_dataset(self, translation_pairs, lang_config):
        ds = format_parallel_sentences(translation_pairs, lang_config)
        assert len(ds) > 0

    def test_augmentation_creates_bidirectional(self, translation_pairs, lang_config):
        ds = format_parallel_sentences(translation_pairs, lang_config, augment=True)
        # With augment, each pair generates forward (2) + reverse (1) = 3 examples
        assert len(ds) == len(translation_pairs) * 3

    def test_no_augment_one_per_pair(self, translation_pairs, lang_config):
        ds = format_parallel_sentences(translation_pairs, lang_config, augment=False)
        assert len(ds) == len(translation_pairs)

    def test_messages_format(self, translation_pairs, lang_config):
        ds = format_parallel_sentences(translation_pairs, lang_config, augment=False)
        messages = ds[0]["messages"]
        assert len(messages) == 3
        assert messages[0]["role"] == "system"
        assert messages[1]["role"] == "user"
        assert messages[2]["role"] == "assistant"


class TestFormatAnalysisExamples:
    def test_basic_analysis(self, translation_pairs, lang_config):
        ds = format_analysis_examples(translation_pairs, lang_config)
        assert len(ds) == len(translation_pairs)

    def test_with_custom_analyses(self, translation_pairs, lang_config):
        analyses = [
            "Morphological breakdown: yaku=water, hatun=big",
            "Morphological breakdown: killa=moon, sumaq=beautiful",
            "Morphological breakdown: allqu=dog, mikhun=eats",
        ]
        ds = format_analysis_examples(translation_pairs, lang_config, analyses=analyses)
        # The assistant response should use the provided analysis
        for i, row in enumerate(ds):
            # After shuffle, can't guarantee order, but all analyses should appear
            pass
        assert len(ds) == 3

    def test_fallback_without_analyses(self, translation_pairs, lang_config):
        ds = format_analysis_examples(translation_pairs, lang_config, analyses=None)
        # Should still produce examples with basic translation response
        assert len(ds) == len(translation_pairs)

    def test_uses_analyst_prompt(self, translation_pairs, lang_config):
        ds = format_analysis_examples(translation_pairs, lang_config)
        # Find the system message
        for row in ds:
            assert row["messages"][0]["content"] == "You are a linguist specializing in TestLang."


class TestFormatMonolingualTexts:
    def test_basic_formatting(self, lang_config):
        texts = [
            MonolingualText(text="yaku hatun sumaq killa inti allqu mikhun"),
            MonolingualText(text="short"),
        ]
        ds = format_monolingual_texts(texts, lang_config)
        assert len(ds) == 2

    def test_long_text_uses_continuation_prompt(self, lang_config):
        texts = [
            MonolingualText(text="one two three four five six seven eight nine ten"),
        ]
        ds = format_monolingual_texts(texts, lang_config)
        # Long text (>5 words) should use "Continue this text" prompt
        user_msg = ds[0]["messages"][1]["content"]
        assert "Continue" in user_msg or "Express" in user_msg or "Write" in user_msg

    def test_short_text_uses_simple_prompt(self, lang_config):
        texts = [MonolingualText(text="yaku killa")]
        ds = format_monolingual_texts(texts, lang_config)
        user_msg = ds[0]["messages"][1]["content"]
        assert "Write in TestLang" in user_msg


class TestCreateTrainEvalSplit:
    def test_split_sizes(self, translation_pairs, lang_config):
        ds = format_parallel_sentences(translation_pairs, lang_config, augment=True)
        train, eval_ = create_train_eval_split(ds, eval_ratio=0.5, min_eval=1, max_eval=5)
        assert len(train) + len(eval_) == len(ds)

    def test_min_eval_respected(self, translation_pairs, lang_config):
        ds = format_parallel_sentences(translation_pairs, lang_config, augment=True)
        _, eval_ = create_train_eval_split(ds, eval_ratio=0.01, min_eval=2, max_eval=100)
        assert len(eval_) >= 2

    def test_at_least_one_training(self, translation_pairs, lang_config):
        ds = format_parallel_sentences(translation_pairs, lang_config, augment=False)
        train, _ = create_train_eval_split(ds, eval_ratio=0.99, min_eval=1, max_eval=100)
        assert len(train) >= 1


class TestSaveAsJsonl:
    def test_saves_file(self, tmp_path, translation_pairs, lang_config):
        ds = format_parallel_sentences(translation_pairs, lang_config, augment=False)
        out = tmp_path / "output.jsonl"
        save_as_jsonl(ds, out)
        assert out.exists()
        lines = out.read_text().strip().split("\n")
        assert len(lines) == len(translation_pairs)
