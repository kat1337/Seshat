Seshat — Sample Data Files
==========================

These sample files demonstrate the expected input formats for Seshat.
They use Quechua (Runasimi) as an illustrative example — the actual
target language is configured in configs/languages/.

Files:
------

dictionary_sample.csv
  CSV format dictionary with all supported columns.
  Minimum required columns: headword, translation
  Optional columns: part_of_speech, phonetic, morpheme_breakdown,
    example, example_target, notes, semantic_domain

dictionary_sample.json
  JSON format dictionary with all supported fields.
  Supports additional fields: variants, related_forms, confidence,
    culturally_sensitive, source_reference

parallel_sample.src / parallel_sample.tgt
  Parallel text files (sentence-aligned). Line N in .src corresponds
  to line N in .tgt. The .src file contains the target language,
  the .tgt file contains the bridge language (e.g., Spanish).

Usage:
------

To use these as a starting point, copy them to data/raw/ and update
your language config file (configs/languages/your_lang.yaml) to
point to the correct paths.

To validate loading works:
  python -c "
  from seshat.data.loaders import load_dictionary_csv, load_parallel_texts
  from pathlib import Path
  entries = load_dictionary_csv(Path('data/samples/dictionary_sample.csv'))
  pairs = load_parallel_texts(Path('data/samples'), source_suffix='.src', target_suffix='.tgt')
  print(f'Loaded {len(entries)} dictionary entries and {len(pairs)} translation pairs')
  "
