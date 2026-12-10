# Embedding Model Selection: E5 vs BGE-M3

## Decision

We selected **E5** as the embedding model for the AI_Education RAG pipeline.

## Benchmark results

The models were evaluated using the same preliminary benchmark:
- 12 manually annotated questions
- 72 text chunks from 3 educational videos
- Top-K = 5
- Metrics: Recall@5, MRR@5 and nDCG@5

| Model | Recall@5 | MRR@5 | nDCG@5 |
|---|---:|---:|---:|
| E5 | **61.41%** | **100%** | 78.24% |
| BGE-M3 Dense | 55.36% | 100% | **78.67%** |
| BGE-M3 Hybrid | 49.51% | 95.83% | 71.88% |

## Why E5?

1. **Best retrieval coverage:** E5 achieved the highest Recall@5 (61.41%).
2. **Strong ranking performance:** E5 achieved an MRR@5 of 100%.
3. **Competitive relevance ranking:** Its nDCG@5 (78.24%) is very close to BGE-M3 Dense (78.67%).
4. **Simpler implementation:** E5 avoids the additional complexity of combining dense and sparse retrieval.

## Final decision

E5 is selected as the embedding model for the next RAG development stage.

For correct usage:
- Use the `query: ` prefix for user questions.
- Use the `passage: ` prefix for document chunks.

## Limitation

These results are preliminary because the benchmark contains only 12 questions. The model selection may be revisited after expanding the evaluation dataset.

**Status:** E5 selected for the RAG prototype.
