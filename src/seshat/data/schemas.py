"""Pydantic data schemas for Seshat ground truth data.

Defines validated schemas for dictionary entries, translation pairs,
monolingual texts, and language configuration. These are the canonical
representations for all input data flowing through the pipeline.

All schemas are language-agnostic — language-specific details come from
configuration, not from hardcoded fields.
"""

from __future__ import annotations

from enum import Enum
from pathlib import Path
from typing import Any

import yaml
from pydantic import BaseModel, Field, field_validator, model_validator


# --- Enums ---


class PartOfSpeech(str, Enum):
    """Standard part-of-speech tags (Universal Dependencies tagset subset)."""

    NOUN = "noun"
    VERB = "verb"
    ADJ = "adjective"
    ADV = "adverb"
    PRON = "pronoun"
    DET = "determiner"
    ADP = "adposition"  # preposition/postposition
    CONJ = "conjunction"
    PART = "particle"
    INTJ = "interjection"
    NUM = "numeral"
    AUX = "auxiliary"
    PHRASE = "phrase"
    SUFFIX = "suffix"
    PREFIX = "prefix"
    CLITIC = "clitic"
    OTHER = "other"
    UNKNOWN = ""


class AlignmentMethod(str, Enum):
    """How a translation pair was aligned."""

    MANUAL = "manual"  # Human-verified alignment
    DICTIONARY = "dictionary"  # From a published dictionary
    AUTO_SENTENCE = "auto_sentence"  # Automatic sentence alignment
    AUTO_PARAGRAPH = "auto_paragraph"  # Automatic paragraph alignment
    OCR = "ocr"  # Extracted via OCR pipeline
    TRANSCRIPTION = "transcription"  # From audio transcription
    ELICITATION = "elicitation"  # From fieldwork elicitation sessions


class DataDomain(str, Enum):
    """Semantic domain tags for organizing training data."""

    GENERAL = "general"
    NARRATIVE = "narrative"
    DIALOGUE = "dialogue"
    RELIGIOUS = "religious"
    LEGAL = "legal"
    EDUCATIONAL = "educational"
    MEDICAL = "medical"
    AGRICULTURAL = "agricultural"
    KINSHIP = "kinship"
    NATURE = "nature"
    MYTHOLOGY = "mythology"
    DAILY_LIFE = "daily_life"
    CEREMONY = "ceremony"
    SONG = "song"
    OTHER = "other"


# --- Core Data Schemas ---


class DictionaryEntry(BaseModel):
    """A single dictionary entry with headword, translation, and linguistic metadata.

    This is the ground truth schema for lexical data. Each entry represents
    one sense of a word — polysemous words should have multiple entries.
    """

    headword: str = Field(
        ..., min_length=1, description="Word or morpheme in the target (indigenous) language"
    )
    translation: str = Field(
        ..., min_length=1, description="Translation in the bridge language (e.g., Spanish)"
    )
    part_of_speech: PartOfSpeech | str = Field(
        default="", description="Part of speech (use PartOfSpeech enum or free text)"
    )

    # Linguistic detail
    phonetic: str = Field(default="", description="IPA or practical phonetic transcription")
    morpheme_breakdown: str = Field(
        default="",
        description="Morphological segmentation, e.g., 'yaku-kuna' → 'water-PL'",
    )
    semantic_domain: DataDomain | str = Field(
        default="general", description="Semantic domain for curriculum organization"
    )

    # Examples
    example_source: str = Field(default="", description="Example sentence in target language")
    example_target: str = Field(default="", description="Translation of example sentence")

    # Variants and related forms
    variants: list[str] = Field(
        default_factory=list, description="Orthographic or dialectal variants"
    )
    related_forms: list[str] = Field(
        default_factory=list,
        description="Morphologically related forms (plurals, conjugations, derivations)",
    )

    # Metadata
    notes: str = Field(default="", description="Linguistic or cultural notes")
    source_reference: str = Field(default="", description="Citation or source of this entry")
    confidence: float = Field(
        default=1.0, ge=0.0, le=1.0, description="Confidence in the entry's accuracy"
    )
    culturally_sensitive: bool = Field(
        default=False,
        description="Flag for culturally restricted content requiring access control",
    )

    @field_validator("headword", "translation")
    @classmethod
    def strip_whitespace(cls, v: str) -> str:
        return v.strip()


class TranslationPair(BaseModel):
    """A sentence-aligned translation pair — the core parallel corpus unit.

    This replaces the old ParallelSentence dataclass with richer metadata
    to support speaker-aware translation and quality tracking.
    """

    source: str = Field(
        ..., min_length=1, description="Text in the target (indigenous) language"
    )
    target: str = Field(
        ..., min_length=1, description="Text in the bridge language (e.g., Spanish)"
    )

    # Quality and provenance
    alignment_method: AlignmentMethod | str = Field(
        default=AlignmentMethod.MANUAL,
        description="How this pair was aligned",
    )
    confidence: float = Field(
        default=1.0,
        ge=0.0,
        le=1.0,
        description="Alignment confidence (1.0 = human-verified, lower = auto-aligned)",
    )

    # Context
    domain: DataDomain | str = Field(default="general", description="Content domain")
    source_file: str = Field(default="", description="Originating file for traceability")

    # Speaker metadata (for future speaker-aware translation)
    speaker_id: str = Field(default="", description="Anonymous speaker identifier")
    speaker_age_group: str = Field(default="", description="e.g., 'elder', 'adult', 'youth'")
    speaker_dialect: str = Field(default="", description="Dialect or regional variant")
    formality: str = Field(default="", description="Register: 'formal', 'informal', 'ritual'")

    # Linguistic annotations (optional, for analysis training)
    morpheme_gloss: str = Field(
        default="",
        description="Interlinear morpheme gloss (Leipzig glossing conventions)",
    )
    grammar_notes: str = Field(default="", description="Grammatical structure notes")

    @field_validator("source", "target")
    @classmethod
    def strip_whitespace(cls, v: str) -> str:
        return v.strip()

    @model_validator(mode="after")
    def source_and_target_differ(self) -> "TranslationPair":
        if self.source == self.target:
            # Same text in both — likely a data error, but don't crash
            pass
        return self


class MonolingualText(BaseModel):
    """A monolingual text passage in the target language.

    Used for language modeling / text generation training phases.
    """

    text: str = Field(..., min_length=1, description="Text in the target language")
    source_file: str = Field(default="", description="Originating file")
    domain: DataDomain | str = Field(default="general", description="Content domain")
    speaker_id: str = Field(default="", description="Anonymous speaker identifier")
    is_narrative: bool = Field(default=False, description="Whether this is connected narrative")


class GrammarExample(BaseModel):
    """A sentence with grammatical analysis — for training the model to explain structure."""

    sentence: str = Field(..., min_length=1, description="Sentence in the target language")
    translation: str = Field(default="", description="Translation in the bridge language")
    morpheme_gloss: str = Field(
        default="", description="Interlinear morpheme-by-morpheme gloss"
    )
    grammatical_analysis: str = Field(
        default="",
        description="Free-text explanation of grammatical structures",
    )
    phenomena: list[str] = Field(
        default_factory=list,
        description="Grammatical phenomena illustrated (e.g., 'evidentiality', 'ergativity')",
    )


# --- Language Configuration Schema ---


class TypologyConfig(BaseModel):
    """Linguistic typology of the target language."""

    word_order: str = Field(default="SOV", description="Dominant word order")
    morphology: str = Field(default="agglutinative", description="Morphological type")
    head_direction: str = Field(default="head-final", description="Head directionality")
    tone: bool = Field(default=False, description="Is it tonal?")
    ergativity: bool = Field(default=False, description="Ergative-absolutive alignment?")
    noun_classes: bool = Field(default=False, description="Grammatical gender / noun classes?")
    notes: str = Field(default="")


class DataSourceConfig(BaseModel):
    """Configuration for a single data source (dictionary, parallel texts, etc.)."""

    path: str = Field(..., description="Path relative to data/raw/")
    format: str = Field(default="csv", description="File format")
    columns: dict[str, str] = Field(default_factory=dict, description="Column mappings for CSV")
    encoding: str = Field(default="utf-8")
    separator: str = Field(default=",")
    source_suffix: str = Field(default=".src")
    target_suffix: str = Field(default=".tgt")
    estimated_entries: int = Field(default=0)
    estimated_sentences: int = Field(default=0)


class LanguageConfig(BaseModel):
    """Complete configuration for a target language.

    Loaded from YAML config files in configs/languages/.
    """

    code: str = Field(..., description="ISO 639-3 code or descriptive code")
    name: str = Field(..., description="Human-readable language name")
    bridge_language: str = Field(default="es", description="Bridge language ISO 639-1 code")
    bridge_language_name: str = Field(default="Spanish")
    family: str = Field(default="")
    subfamily: str = Field(default="")
    region: str = Field(default="")
    script: str = Field(default="Latin")
    has_standard_orthography: bool = Field(default=False)
    typology: TypologyConfig = Field(default_factory=TypologyConfig)
    prompts: dict[str, str] = Field(default_factory=dict)
    data_config: dict[str, Any] = Field(default_factory=dict)

    @classmethod
    def from_yaml(cls, path: Path) -> "LanguageConfig":
        """Load language configuration from a YAML file."""
        with open(path) as f:
            config = yaml.safe_load(f)

        lang = config["language"]
        prompts = config.get("prompts", {})

        # Format prompt templates with language info
        formatted_prompts = {}
        for key, template in prompts.items():
            formatted_prompts[key] = template.format(**lang)

        typology_data = lang.get("typology", {})
        typology = TypologyConfig(**typology_data) if typology_data else TypologyConfig()

        return cls(
            code=lang["code"],
            name=lang["name"],
            bridge_language=lang["bridge_language"],
            bridge_language_name=lang["bridge_language_name"],
            family=lang.get("family", ""),
            subfamily=lang.get("subfamily", ""),
            region=lang.get("region", ""),
            script=lang.get("script", "Latin"),
            has_standard_orthography=lang.get("has_standard_orthography", False),
            typology=typology,
            prompts=formatted_prompts,
            data_config=config.get("data", {}),
        )


# --- Dataset Container ---


class LanguageDataset(BaseModel):
    """Container for all loaded data for a language.

    This is the top-level object passed through the pipeline.
    """

    language: LanguageConfig
    dictionary: list[DictionaryEntry] = Field(default_factory=list)
    translation_pairs: list[TranslationPair] = Field(default_factory=list)
    monolingual: list[MonolingualText] = Field(default_factory=list)
    grammar_examples: list[GrammarExample] = Field(default_factory=list)

    @property
    def total_examples(self) -> int:
        return (
            len(self.dictionary)
            + len(self.translation_pairs)
            + len(self.monolingual)
            + len(self.grammar_examples)
        )

    def summary(self) -> dict[str, int]:
        return {
            "dictionary_entries": len(self.dictionary),
            "translation_pairs": len(self.translation_pairs),
            "monolingual_texts": len(self.monolingual),
            "grammar_examples": len(self.grammar_examples),
            "total": self.total_examples,
        }
