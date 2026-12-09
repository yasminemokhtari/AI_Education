# YouTube Neural Networks — Retrieval Pipeline

## 1. Project scope

This pipeline processes English subtitle files from a YouTube playlist about
neural networks, deep learning and large language models.

It is maintained separately from the French MOOC FUN pipeline.

### Current progress

The playlist contains 10 videos.

- Videos 01–10: subtitle import and text preprocessing.
- Videos 01–03: semantic section segmentation and chunk generation.
- Videos 01–03: embeddings generated with two multilingual models.
- Videos 01–03: semantic retrieval and comparative evaluation.

Therefore, the current retrieval benchmark covers 3 videos and 72 chunks,
not the complete 10-video playlist.

The source subtitle files and generated transcripts are kept locally and
are not published in this repository.

## 2. Processing architecture

The pipeline follows these steps:

1. **Subtitle import:** convert VTT subtitle files into structured JSON and TXT.
2. **Preprocessing:** normalize and clean subtitle text while preserving timestamps.
3. **Semantic segmentation:** organize the first three videos into meaningful sections.
4. **Chunking:** divide sections into overlapping text chunks.
5. **Embedding generation:** encode chunks with MiniLM and E5.
6. **Semantic retrieval:** rank chunks according to their similarity to a question.
7. **Evaluation:** compare retrieval quality using manually annotated relevance.

### Data organization

Local input subtitles:

`subtitles/youtube_neural_networks/`

Local processed transcripts:

`transcripts/youtube_neural_networks/youtube_XX/`

Each processed video can contain:

- `raw.json` and `raw.txt`
- `cleaned.json` and `cleaned.txt`
- `sections.json` (videos 01–03)
- `chunks.json` (videos 01–03)

Generated embeddings are stored separately:

- `embeddings/youtube_neural_networks/`
- `embeddings/youtube_neural_networks_e5/`

These embedding directories are ignored by Git because their metadata
contains the full text of the source chunks.

## 3. Scripts

| Script | Purpose |
|---|---|
| `convert_vtt_to_json.py` | Convert VTT subtitles into raw JSON and TXT files. |
| `preprocess_youtube.py` | Clean and normalize the imported subtitle text. |
| `detect_youtube_sections.py` | Generate semantic sections for videos 01–03. |
| `chunk_youtube_sections.py` | Generate timestamped, overlapping chunks. |
| `generate_youtube_embeddings.py` | Generate MiniLM embeddings. |
| `generate_youtube_e5_embeddings.py` | Generate E5 embeddings. |
| `search_youtube.py` | Retrieve chunks using MiniLM. |
| `search_youtube_e5.py` | Retrieve chunks using E5. |
| `evaluate_youtube_models.py` | Evaluate both models on the annotated benchmark. |
| `compare_youtube_models.py` | Run a separate exploratory target-chunk comparison. |

## 4. Chunking configuration

The current chunking configuration is:

- Target chunk size: 170 words.
- Overlap: 35 words.
- Minimum chunk size: 40 words.

Chunks retain section information and approximate start and end timestamps.
Chunk identifiers are unique across the three processed videos.

## 5. Embedding models

Two multilingual sentence-transformer models are compared.

### Model A — MiniLM

- Model: `paraphrase-multilingual-MiniLM-L12-v2`
- Embedding dimension: 384
- Chunk encoding: no special prefix.
- Query encoding: no special prefix.

### Model B — E5

- Model: `intfloat/multilingual-e5-base`
- Embedding dimension: 768
- Chunk encoding prefix: `passage: `
- Query encoding prefix: `query: `

Both models use normalized embeddings. Similarity is calculated using
the dot product of normalized vectors, equivalent to cosine similarity.

## 6. Retrieval benchmark

The benchmark contains 12 manually annotated questions.

Each question–chunk relevance judgment uses the following scale:

- `2`: directly answers the question.
- `1`: provides useful complementary context.
- `0`: not relevant.

The benchmark contains 116 relevance annotations.

The corpus contains 72 chunks, giving 864 possible question–chunk pairs.
Only 116 pairs have been judged (approximately 13.4%).

The reported metrics are therefore preliminary and based on the annotated
pool. Unjudged chunks are not treated as confirmed relevant results.
Recall is calculated against the annotated relevant chunks for each question.

### Metrics

- **Recall@5:** proportion of annotated relevant chunks retrieved in the top 5.
- **MRR@5:** reciprocal rank of the first relevant result, averaged over questions.
- **nDCG@5:** ranking quality that accounts for graded relevance.

### Results

| Model | Recall@5 | MRR@5 | nDCG@5 |
|---|---:|---:|---:|
| MiniLM | 46.64% | 95.83% | 60.37% |
| E5 | 61.41% | 100.00% | 78.24% |

E5 achieves higher aggregate scores on all three metrics in this benchmark.
This is an overall result, not a claim that E5 wins on every individual
question.

An MRR@5 of 100% means that every benchmark question had at least one
relevant result ranked first.

The detailed and summary results are available in:

- `benchmarks/results/detailed_results.csv`
- `benchmarks/results/summary_results.csv`

## 7. Exploratory multilingual comparison

A separate experiment is implemented in `compare_youtube_models.py`.

It tests retrieval of the target chunk `youtube_03_C13` using six query
formulations, including English, French, Arabic and Algerian Darija.

This experiment is distinct from the 12-question annotated benchmark.
It evaluates a single target chunk under a small set of query variations
and must not be interpreted as a general multilingual benchmark.

The output is:

`results/youtube_model_comparison.csv`

## 8. Environment and installation

The scripts were tested with:

- Python 3.11.18
- NumPy 2.4.6
- Sentence Transformers 6.3.0

Create and activate a virtual environment:

```bash
python -m venv .venv
source .venv/bin/activate
pip install -r requirements-youtube.txt
```

## 9. Execution order

Place the required VTT subtitle files in `subtitles/youtube_neural_networks/`.

Run the processing steps in this order:

1. `python scripts/convert_vtt_to_json.py`
2. `python scripts/preprocess_youtube.py`
3. `python scripts/detect_youtube_sections.py`
4. `python scripts/chunk_youtube_sections.py`
5. `python scripts/generate_youtube_embeddings.py`
6. `python scripts/generate_youtube_e5_embeddings.py`
7. `python scripts/search_youtube.py`
8. `python scripts/search_youtube_e5.py`
9. `python scripts/evaluate_youtube_models.py`
10. `python scripts/compare_youtube_models.py`

Segmentation and chunking currently cover videos 01–03 only. Retrieval and evaluation require the corresponding local transcripts, chunks and embedding files.

Important: processing and embedding scripts may overwrite generated files. Check existing outputs before rerunning them. The E5 embedding generator includes an output-directory protection check.

## 10. Data management and reproducibility

The repository contains processing code, benchmark annotations and aggregated evaluation results.

The following data is intentionally excluded from Git:

- Original video and subtitle files.
- Raw and cleaned transcripts.
- Generated embedding arrays.
- Embedding metadata containing full chunk text.
- Intermediate benchmark backups.

VTT files are required to reproduce the import step. They must be obtained and used in accordance with the relevant source's terms and applicable copyright rules.

The benchmark should be interpreted in light of its limited annotated pool. Future work should expand segmentation and chunking to videos 04–10, increase the number of annotated questions, and judge a broader set of retrieved candidates.
