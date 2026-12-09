# AI Education — Educational Content Processing and Retrieval

## Project Overview

AI Education is a project focused on transforming educational video
resources into structured textual data for an AI-powered learning
platform.

The long-term objective is to support university students through a
Retrieval-Augmented Generation (RAG) system that can retrieve relevant
educational content and provide contextual answers.

The repository currently contains two separate processing pipelines.

## 1. MOOC FUN — French Educational Video Pipeline

This pipeline processes French educational video resources.

Main processing stages:

1. Video ingestion.
2. Audio extraction using FFmpeg (mono, 16 kHz WAV).
3. Speech-to-text transcription using Faster-Whisper.
4. Text cleaning and normalization.
5. Thematic segmentation.
6. Overlapping text chunk generation.
7. Approximate timestamp alignment.

Technical documentation:

[`documentation/README.md`](documentation/README.md)

## 2. YouTube Neural Networks — Semantic Retrieval Pipeline

This pipeline processes English subtitle files from a playlist about
neural networks, deep learning and large language models.

### Processing stages

1. VTT subtitle import into JSON and TXT.
2. Text preprocessing and normalization.
3. Semantic section segmentation.
4. Overlapping chunk generation with timestamps.
5. Embedding generation using multilingual sentence-transformer models.
6. Semantic search and retrieval.
7. Comparative evaluation of retrieval quality.

### Current progress

- 10 videos have subtitle import and preprocessing data.
- Videos 01–03 have completed segmentation and chunking.
- 72 chunks are available for the current retrieval experiments.
- Two embedding models have been evaluated:
  - `paraphrase-multilingual-MiniLM-L12-v2` (384 dimensions).
  - `intfloat/multilingual-e5-base` (768 dimensions).

### Benchmark results

The current annotated benchmark contains 12 questions and 116
question–chunk relevance judgments.

| Model | Recall@5 | MRR@5 | nDCG@5 |
|---|---:|---:|---:|
| MiniLM | 46.64% | 95.83% | 60.37% |
| E5 | 61.41% | 100.00% | 78.24% |

E5 achieves higher aggregate scores across the three metrics in this
experiment. The benchmark is preliminary because only a subset of all
possible question–chunk pairs has been annotated.

Technical documentation:

[`documentation/youtube_pipeline.md`](documentation/youtube_pipeline.md)

## Repository Structure

```text
AI_Education/
├── scripts/                 # Processing, embedding and retrieval scripts
├── documentation/           # Technical documentation for both pipelines
├── benchmarks/              # Benchmark annotations and evaluation results
├── results/                 # Exploratory model comparison results
├── embeddings/               # Generated embeddings (selected outputs ignored)
├── transcripts/              # Local transcript data (not published)
├── subtitles/                # Local subtitle files (not published)
├── videos/                   # Source videos (not published)
├── audio/                    # Extracted audio (not published)
├── requirements-youtube.txt  # YouTube pipeline dependencies
├── .gitignore
└── README.md
```
## Technologies

- Python
- Faster-Whisper
- FFmpeg
- Sentence Transformers
- MiniLM and multilingual E5
- NumPy
- JSON and CSV
- Git and GitHub

## Data and Reproducibility

Source videos, audio, subtitle files, raw transcripts, cleaned transcripts
and generated embedding metadata are kept locally and excluded from
publication.

The repository contains processing scripts, technical documentation,
benchmark annotations and aggregated evaluation results.

The YouTube retrieval benchmark currently covers only the first three
videos. Extending segmentation, chunking and evaluation to videos 04–10
is part of the ongoing work.

## Future Work

- Extend YouTube segmentation and chunking to the remaining videos.
- Expand and improve the manually annotated retrieval benchmark.
- Investigate multilingual and Algerian Darija queries.
- Integrate a vector database.
- Develop the RAG generation and answer-grounding components.
- Build an educational interface for university students.
