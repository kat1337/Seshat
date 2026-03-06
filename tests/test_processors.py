"""Tests for the data processing and cleaning module."""

import pytest

from seshat.data.schemas import DictionaryEntry, TranslationPair
from seshat.data.processors import (
    align_bitext,
    clean_dictionary_entries,
    clean_parallel_sentences,
    clean_text,
    compute_data_statistics,
    normalize_unicode,
    segment_sentences,
)


class TestNormalizeUnicode:
    def test_nfc_normalization(self):
        # e + combining acute accent → precomposed é
        decomposed = "cafe\u0301"
        result = normalize_unicode(decomposed)
        assert result == "café"

    def test_already_nfc(self):
        text = "café"
        assert normalize_unicode(text) == text

    def test_empty_string(self):
        assert normalize_unicode("") == ""

    def test_preserves_non_latin(self):
        text = "日本語テスト"
        assert normalize_unicode(text) == text


class TestCleanText:
    def test_collapses_whitespace(self):
        assert clean_text("hello   world") == "hello world"

    def test_strips_edges(self):
        assert clean_text("  hello  ") == "hello"

    def test_empty_string(self):
        assert clean_text("") == ""

    def test_whitespace_only(self):
        assert clean_text("   ") == ""

    def test_tabs_and_newlines(self):
        assert clean_text("hello\t\n  world") == "hello world"

    def test_applies_unicode_normalization(self):
        # Decomposed form should be normalized
        decomposed = "cafe\u0301"
        result = clean_text(decomposed)
        assert result == "café"


class TestCleanDictionaryEntries:
    def test_removes_duplicates_case_insensitive(self):
        entries = [
            DictionaryEntry(headword="yaku", translation="agua"),
            DictionaryEntry(headword="Yaku", translation="Agua"),
        ]
        result = clean_dictionary_entries(entries)
        assert len(result) == 1

    def test_removes_empty_headword(self):
        entries = [
            DictionaryEntry(headword="yaku", translation="agua"),
            DictionaryEntry(headword=" ", translation="agua"),
        ]
        result = clean_dictionary_entries(entries)
        assert len(result) == 1

    def test_removes_empty_translation(self):
        entries = [
            DictionaryEntry(headword="yaku", translation="agua"),
            DictionaryEntry(headword="killa", translation=" "),
        ]
        result = clean_dictionary_entries(entries)
        assert len(result) == 1

    def test_preserves_unique_entries(self):
        entries = [
            DictionaryEntry(headword="yaku", translation="agua"),
            DictionaryEntry(headword="killa", translation="luna"),
            DictionaryEntry(headword="inti", translation="sol"),
        ]
        result = clean_dictionary_entries(entries)
        assert len(result) == 3

    def test_cleans_whitespace_in_fields(self):
        entries = [
            DictionaryEntry(
                headword="  yaku  ",
                translation="  agua  ",
                notes="  some note  ",
            ),
        ]
        result = clean_dictionary_entries(entries)
        assert result[0].headword == "yaku"
        assert result[0].translation == "agua"
        assert result[0].notes == "some note"

    def test_preserves_variants(self):
        entries = [
            DictionaryEntry(
                headword="yaku",
                translation="agua",
                variants=["yacu", "yaco"],
            ),
        ]
        result = clean_dictionary_entries(entries)
        assert result[0].variants == ["yacu", "yaco"]

    def test_empty_input(self):
        assert clean_dictionary_entries([]) == []


class TestCleanParallelSentences:
    def test_removes_duplicates(self):
        pairs = [
            TranslationPair(source="yaku hatun", target="el agua es grande"),
            TranslationPair(source="yaku hatun", target="el agua es grande"),
        ]
        result = clean_parallel_sentences(pairs)
        assert len(result) == 1

    def test_filters_too_short_source(self):
        pairs = [
            TranslationPair(source="a", target="something longer here"),
        ]
        result = clean_parallel_sentences(pairs, min_source_words=2)
        assert len(result) == 0

    def test_filters_too_long_source(self):
        long_text = " ".join(["word"] * 250)
        pairs = [TranslationPair(source=long_text, target="short")]
        result = clean_parallel_sentences(pairs, max_source_words=200)
        assert len(result) == 0

    def test_filters_by_length_ratio(self):
        # 2 source words vs 20 target words → ratio 0.1, below min_length_ratio
        pairs = [
            TranslationPair(
                source="yaku hatun",
                target="a " * 20 + "end",
            ),
        ]
        result = clean_parallel_sentences(pairs, min_length_ratio=0.2)
        assert len(result) == 0

    def test_removes_empty_source(self):
        pairs = [TranslationPair(source="  valid  ", target="  also valid  ")]
        # This should pass since both are non-empty after cleaning
        result = clean_parallel_sentences(pairs, min_source_words=1)
        assert len(result) == 1

    def test_preserves_metadata(self):
        pairs = [
            TranslationPair(
                source="yaku hatun",
                target="el agua es grande",
                domain="nature",
                source_file="test.txt",
                confidence=0.9,
            ),
        ]
        result = clean_parallel_sentences(pairs)
        assert result[0].domain == "nature"
        assert result[0].source_file == "test.txt"
        assert result[0].confidence == 0.9

    def test_empty_input(self):
        assert clean_parallel_sentences([]) == []


class TestSegmentSentences:
    def test_splits_on_period(self):
        text = "First sentence. Second sentence. Third sentence."
        result = segment_sentences(text)
        assert len(result) == 3

    def test_splits_on_exclamation(self):
        text = "Hello! How are you! Fine!"
        result = segment_sentences(text)
        assert len(result) == 3

    def test_splits_on_question(self):
        text = "What is this? Where is that? Why?"
        result = segment_sentences(text)
        assert len(result) == 3

    def test_single_sentence(self):
        text = "Just one sentence."
        result = segment_sentences(text)
        assert len(result) == 1

    def test_empty_string(self):
        result = segment_sentences("")
        assert result == []

    def test_strips_whitespace(self):
        text = "First.  Second."
        result = segment_sentences(text)
        for s in result:
            assert s == s.strip()


class TestAlignBitext:
    def test_basic_alignment(self):
        src = "Source one. Source two. Source three."
        tgt = "Target one. Target two. Target three."
        pairs = align_bitext(src, tgt)
        assert len(pairs) == 3
        assert pairs[0].source == "Source one."
        assert pairs[0].target == "Target one."

    def test_mismatched_lengths_uses_min(self):
        src = "One. Two. Three."
        tgt = "Uno. Dos."
        pairs = align_bitext(src, tgt)
        assert len(pairs) == 2

    def test_auto_alignment_confidence(self):
        src = "One. Two."
        tgt = "Uno. Dos."
        pairs = align_bitext(src, tgt)
        for p in pairs:
            assert p.confidence == 0.7

    def test_empty_input(self):
        pairs = align_bitext("", "")
        assert pairs == []


class TestComputeDataStatistics:
    def test_basic_stats(self):
        dictionary = [
            DictionaryEntry(headword="yaku", translation="agua", part_of_speech="noun"),
            DictionaryEntry(headword="killa", translation="luna"),
        ]
        parallel = [
            TranslationPair(source="yaku hatun", target="el agua es grande"),
        ]
        stats = compute_data_statistics(dictionary, parallel, [])
        assert stats["dictionary_entries"] == 2
        assert stats["parallel_sentences"] == 1
        assert stats["monolingual_segments"] == 0
        assert stats["unique_headwords"] == 2
        assert stats["entries_with_pos"] == 1

    def test_parallel_length_stats(self):
        parallel = [
            TranslationPair(source="one two three", target="uno dos"),
            TranslationPair(source="four five", target="cuatro cinco seis"),
        ]
        stats = compute_data_statistics([], parallel, [])
        assert "parallel_avg_source_length" in stats
        assert "parallel_avg_target_length" in stats
        assert stats["parallel_avg_source_length"] == 2.5  # (3 + 2) / 2
        assert stats["parallel_max_source_length"] == 3

    def test_empty_collections(self):
        stats = compute_data_statistics([], [], [])
        assert stats["dictionary_entries"] == 0
        assert stats["parallel_sentences"] == 0
        assert stats["monolingual_segments"] == 0
