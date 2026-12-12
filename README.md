# FTR-RAG

A retrieval-augmented system for answering physiotherapy questions from clinical practice guidelines.

## Start here

- [`data/benchmarks/expert_150_20261211/`](data/benchmarks/expert_150_20261211/) — current English benchmark, frozen split files, source workbook, Turkish questions for later Turkish-query experiments, and the prior 50-question archive and dated legacy 100-question benchmark.
- [`data/processed/chunks/`](data/processed/chunks/) — guideline chunks and table context used by the current pipeline.
- [`notebooks/`](notebooks/) — Colab workflows and experiment notebooks.
- [`src/`](src/) — ingestion, chunking, retrieval, generation, and evaluation code.
- [`tests/`](tests/) — automated checks.
- [`experiments/archive/`](experiments/archive/) — dated frozen experiment materials and visual review artifacts.
- [`docs/`](docs/) — setup instructions and dated historical notes.

## Frozen benchmark (2026-12-12)

The active English set has 200 questions in ID order. `splits/` contains the fixed development set FTR-001–075, validation set FTR-076–150, and test set FTR-151–200. The previous FTR-051–100 records remain in `archive_previous_questions_051_100.json` for reproducibility. New expert questions retain their reference answers and source passages; corpus chunk matching is still pending.

Guideline metadata is retained with its source workbook and verified runtime copy. See `import_manifest.json` for provenance and validation details.

## Setup

See [`docs/COLAB_SETUP.md`](docs/COLAB_SETUP.md). Install dependencies from `requirements.txt` for local use or `requirements-colab.txt` in Colab.

## Experiment status

Older CRAG, JEV/reranker, metadata, and RAGAS runs are historical evidence. Treat their outputs as frozen snapshots; do not overwrite them when running new experiments. Give each new run a dated directory under `outputs/` and record its configuration and question split.

The scoped FTR-001–FTR-075 Kev reranking pilot has project-owner authorization for Google-hosted Colab processing recorded in [`configs/ftr_kev_75_colab.json`](configs/ftr_kev_75_colab.json). This does not authorize Kaggle uploads or public redistribution. The separate Kaggle pilot remains subject to its own gates; authorization does not resolve its gold-adjudication, matching-index, or implementation requirements.
