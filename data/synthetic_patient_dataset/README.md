---
pretty_name: Synthetic Patient DR Data
language:
- en
license: other
annotations_creators:
- machine-generated
language_creators:
- machine-generated
multilinguality: monolingual
source_datasets:
- synthetic
task_categories:
- text-generation
size_categories:
- n<1K
tags:
- synthetic
- healthcare
- doctor-patient
- south-african-english
- audio
- text-to-speech
---

# Synthetic Patient DR Data

Synthetic doctor-patient consultation dataset with structured clinical outputs and optional full-consultation audio.

## Dataset Summary

This dataset was generated for research and prototyping in:

- clinical dialogue generation
- structured clinical extraction
- text-to-audio workflows
- conversational healthcare modeling

All consultations are synthetic and should not be treated as real clinical encounters.

## Export Metadata

- Mode: `audio`
- Repo target: `TumeloKonaite/synthetic-patient-dr-data`
- Exported records: 50
- Skipped due to missing audio: 0

## Dataset Description

Each exported row contains:

- consultation metadata
- scenario and patient context
- multi-turn doctor-patient conversation
- TTS-ready script
- transcript reference
- structured clinical outputs
- optional full WAV consultation audio

## Supported Tasks

- conversational text generation
- dialogue summarization and extraction
- structured clinical information extraction
- speech synthesis research

## Languages

- English (`en`)
- Accent target: South African English

## Dataset Structure

Each row includes fields such as:

- `consultation_id`
- `scenario`
- `conversation`
- `tts_script`
- `clinical_outputs`
- `quality_labels`
- `full_transcript`
- `audio_available`
- `audio`

## Audio

For audio exports:

- format: WAV
- sample rate: 16000 Hz
- channel layout: mono
- generation provider: OpenAI TTS
- retained artifact: full consultation audio only

## Splits

- `train`: 50 record(s)

## Generation Process

The dataset was created in multiple stages:

1. Scenario generation
2. Conversation generation
3. Dialogue validation
4. Quality critique and optional revision
5. Structured clinical extraction
6. TTS script construction
7. Optional audio synthesis

## Intended Uses

Recommended uses:

- synthetic data experiments
- benchmarking extraction pipelines
- conversational healthcare NLP prototyping
- speech generation experiments

## Out-of-Scope Uses

This dataset should not be used for:

- real patient care
- clinical diagnosis
- medical triage
- evaluating real-world safety without additional validation

## Limitations

- fully synthetic, not real consultations
- may contain model style artifacts
- limited domain and linguistic coverage
- not representative of all patient populations or care settings
- clinical realism is approximate, not guaranteed

## Biases

Potential sources of bias include:

- model-generated language patterns
- constrained prompt design
- South African English localization focus
- uneven coverage of specialties, symptoms, and demographics

## Files

- `data/*.jsonl`: normalized dataset rows by split
- `audio/`: copied full-consultation audio assets when exporting in audio mode
- `manifests/`: copied generated audio manifests when exporting in audio mode
- `transcripts/`: copied transcript reference files when exporting in audio mode
- `export_summary.json`: machine-readable export summary

## Source Code

- GitHub repository: https://github.com/TumeloKonaite/synthetic_data

## Citation

If you use this dataset, cite the GitHub repository and the Hugging Face dataset page.

## Contact

Maintainer: Tumelo Konaite
