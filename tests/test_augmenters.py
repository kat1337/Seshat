"""Tests for the data augmentation module."""

import pytest

from seshat.data.schemas import DictionaryEntry, TranslationPair
from seshat.data.augmenters import (
    augment_dictionary_with_phrases,
    augment_with_context_variation,
    create_curriculum_subsets,
)


@pytest.fixture
def translation_pairs():
    return [
        TranslationPair(source="yaku hatun", target="el agua es grande"),
        TranslationPair(source="killa sumaq", target="la luna es hermosa"),
    ]


@pytest.fixture
def dictionary_entries():
    return [
        DictionaryEntry(
            headword="yaku",
            translation="agua",
            example_source="yaku hatun",
            example_target="el agua es grande",
        ),
        DictionaryEntry(headword="killa", translation="luna"),
    ]


class TestAugmentWithContextVariation:
    def test_creates_more_examples(self, translation_pairs):
        result = augment_with_context_variation(
            translation_pairs, "TestLang", "Spanish", multiplier=3
        )
        # Originals + multiplier variations per original
        assert len(result) > len(translation_pairs)

    def test_preserves_originals(self, translation_pairs):
        result = augment_with_context_variation(
            translation_pairs, "TestLang", "Spanish", multiplier=2
        )
        # First N should be the originals
        for i, pair in enumerate(translation_pairs):
            assert result[i].source == pair.source
            assert result[i].target == pair.target

    def test_reduces_confidence_for_augmented(self, translation_pairs):
        result = augment_with_context_variation(
            translation_pairs, "TestLang", "Spanish", multiplier=1
        )
        # Augmented entries (after originals) have lower confidence
        augmented = result[len(translation_pairs):]
        for aug in augmented:
            assert aug.confidence < 1.0

    def test_deterministic_with_seed(self, translation_pairs):
        r1 = augment_with_context_variation(
            translation_pairs, "TestLang", "Spanish", seed=42
        )
        r2 = augment_with_context_variation(
            translation_pairs, "TestLang", "Spanish", seed=42
        )
        assert len(r1) == len(r2)
        for a, b in zip(r1, r2):
            assert a.source == b.source

    def test_empty_input(self):
        result = augment_with_context_variation([], "TestLang", "Spanish")
        assert result == []


class TestAugmentDictionaryWithPhrases:
    def test_adds_phrase_entries(self, dictionary_entries):
        result = augment_dictionary_with_phrases(dictionary_entries)
        # Only the first entry has examples, so +1
        assert len(result) == len(dictionary_entries) + 1

    def test_phrase_entry_format(self, dictionary_entries):
        result = augment_dictionary_with_phrases(dictionary_entries)
        phrase_entries = [e for e in result if e.part_of_speech == "phrase"]
        assert len(phrase_entries) == 1
        assert phrase_entries[0].headword == "yaku hatun"
        assert phrase_entries[0].translation == "el agua es grande"

    def test_no_examples_no_new_entries(self):
        entries = [DictionaryEntry(headword="word", translation="palabra")]
        result = augment_dictionary_with_phrases(entries)
        assert len(result) == 1

    def test_empty_input(self):
        result = augment_dictionary_with_phrases([])
        assert result == []


class TestCreateCurriculumSubsets:
    def test_splits_by_word_count(self):
        pairs = [
            TranslationPair(source="one two", target="uno dos"),  # easy
            TranslationPair(
                source=" ".join(["w"] * 12), target="medium"
            ),  # medium
            TranslationPair(
                source=" ".join(["w"] * 25), target="hard"
            ),  # hard
        ]
        subsets = create_curriculum_subsets(pairs, easy_max_words=8, medium_max_words=20)
        assert len(subsets["easy"]) == 1
        assert len(subsets["medium"]) == 1
        assert len(subsets["hard"]) == 1

    def test_all_easy(self):
        pairs = [
            TranslationPair(source="one two", target="uno dos"),
            TranslationPair(source="three four", target="tres cuatro"),
        ]
        subsets = create_curriculum_subsets(pairs, easy_max_words=8)
        assert len(subsets["easy"]) == 2
        assert len(subsets["medium"]) == 0
        assert len(subsets["hard"]) == 0

    def test_empty_input(self):
        subsets = create_curriculum_subsets([])
        assert subsets == {"easy": [], "medium": [], "hard": []}
