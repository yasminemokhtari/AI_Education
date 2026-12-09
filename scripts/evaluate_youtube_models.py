import json
from pathlib import Path

import numpy as np
import csv
from sentence_transformers import SentenceTransformer


# ==================================================
# 1. CONFIGURATION
# ==================================================

BASE_DIR = Path(__file__).resolve().parent.parent

VIDEO_IDS = ["youtube_01", "youtube_02", "youtube_03"]
TOP_K = 5

ANNOTATIONS_FILE = BASE_DIR / "benchmarks" / "benchmark_annotations.json"

MODELS = {
    "MiniLM": {
        "model_name": "paraphrase-multilingual-MiniLM-L12-v2",
        "embeddings_dir": BASE_DIR / "embeddings" / "youtube_neural_networks",
        "dimension": 384,
        "prefix": ""
    },
    "E5": {
        "model_name": "intfloat/multilingual-e5-base",
        "embeddings_dir": BASE_DIR / "embeddings" / "youtube_neural_networks_e5",
        "dimension": 768,
        "prefix": "query: "
    }
}

OUTPUT_DIR = BASE_DIR / "benchmarks" / "results"
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)


# ==================================================
# 2. CHARGEMENT DES ANNOTATIONS
# ==================================================

with open(ANNOTATIONS_FILE, encoding="utf-8") as f:
    benchmark = json.load(f)

questions = benchmark["questions"]

if len(questions) != 12:
    raise ValueError(
        f"12 questions attendues, {len(questions)} trouvées."
    )

print("=" * 65)
print("BENCHMARK : YOUTUBE NEURAL NETWORKS")
print("=" * 65)
print("Questions :", len(questions))


# ==================================================
# 3. CHARGEMENT DES CHUNKS ET EMBEDDINGS
# ==================================================

def load_dataset(embeddings_dir, expected_dimension):

    all_embeddings = []
    all_metadata = []

    for video_id in VIDEO_IDS:

        embeddings_file = (
            embeddings_dir / f"{video_id}_embeddings.npy"
        )
        metadata_file = (
            embeddings_dir / f"{video_id}_metadata.json"
        )

        embeddings = np.load(embeddings_file)

        with open(metadata_file, encoding="utf-8") as f:
            metadata = json.load(f)

        if embeddings.ndim != 2:
            raise ValueError(
                f"Embeddings invalides : {video_id}"
            )

        if embeddings.shape[1] != expected_dimension:
            raise ValueError(
                f"Dimension incorrecte pour {video_id}: "
                f"{embeddings.shape}"
            )

        if len(embeddings) != len(metadata):
            raise ValueError(
                f"Nombre de vecteurs et métadonnées différent : "
                f"{video_id}"
            )

        all_embeddings.append(embeddings)
        all_metadata.extend(metadata)

    all_embeddings = np.vstack(all_embeddings)

    chunk_ids = [chunk["chunk_id"] for chunk in all_metadata]

    if len(chunk_ids) != len(set(chunk_ids)):
        raise ValueError("Des chunk_id sont dupliqués.")

    return all_embeddings, all_metadata


# ==================================================
# 4. METRIQUES
# ==================================================

def calculate_metrics(ranked_ids, relevance, k=TOP_K):

    retrieved = ranked_ids[:k]

    relevant_count = sum(
        1 for grade in relevance.values() if grade > 0
    )

    hits = sum(
        1 for chunk_id in retrieved
        if relevance.get(chunk_id, 0) > 0
    )

    recall = hits / relevant_count if relevant_count else 0.0

    reciprocal_rank = 0.0

    for rank, chunk_id in enumerate(retrieved, start=1):
        if relevance.get(chunk_id, 0) > 0:
            reciprocal_rank = 1.0 / rank
            break

    def dcg(ids):
        return sum(
            (2 ** relevance.get(chunk_id, 0) - 1)
            / np.log2(rank + 1)
            for rank, chunk_id in enumerate(ids, start=1)
        )

    ideal_grades = sorted(
        relevance.values(), reverse=True
    )[:k]

    ideal_ids = [
        f"ideal_{i}" for i in range(len(ideal_grades))
    ]

    ideal_relevance = {
        ideal_ids[i]: ideal_grades[i]
        for i in range(len(ideal_grades))
    }

    ideal_dcg = sum(
        (2 ** ideal_relevance[chunk_id] - 1)
        / np.log2(rank + 1)
        for rank, chunk_id in enumerate(ideal_ids, start=1)
    )

    ndcg = (
        dcg(retrieved) / ideal_dcg
        if ideal_dcg > 0 else 0.0
    )

    return recall, reciprocal_rank, ndcg


# ==================================================
# 5. EVALUATION D'UN MODELE
# ==================================================

def evaluate_model(model_label, config):

    print("\n" + "=" * 65)
    print("MODELE :", model_label)
    print("=" * 65)

    embeddings, metadata = load_dataset(
        config["embeddings_dir"],
        config["dimension"]
    )

    metadata_ids = [chunk["chunk_id"] for chunk in metadata]

    print("Embeddings :", embeddings.shape)
    print("Chunks :", len(metadata))

    print("\nChargement du modèle...")
    model = SentenceTransformer(config["model_name"])

    if model.get_embedding_dimension() != config["dimension"]:
        raise ValueError("Dimension du modèle incorrecte.")

    results = []

    for question_data in questions:

        question_id = question_data["question_id"]
        question = question_data["question"]
        relevance = question_data["relevant_chunks"]

        unknown_ids = set(relevance) - set(metadata_ids)

        if unknown_ids:
            raise ValueError(
                f"{question_id}: chunks absents des métadonnées : "
                f"{unknown_ids}"
            )

        query = config["prefix"] + question

        query_embedding = model.encode(
            [query],
            normalize_embeddings=True
        )[0]

        scores = np.dot(embeddings, query_embedding)

        ranked_indices = np.argsort(scores)[::-1]
        ranked_ids = [
            metadata[index]["chunk_id"]
            for index in ranked_indices
        ]

        recall, mrr, ndcg = calculate_metrics(
            ranked_ids,
            relevance
        )

        top_results = ranked_ids[:TOP_K]

        results.append({
            "model": model_label,
            "question_id": question_id,
            "video_id": question_data["video_id"],
            "recall@5": recall,
            "mrr@5": mrr,
            "ndcg@5": ndcg,
            "top_5": ", ".join(top_results)
        })

        print(
            f"{question_id} | "
            f"Recall@5: {recall:.3f} | "
            f"MRR@5: {mrr:.3f} | "
            f"nDCG@5: {ndcg:.3f}"
        )

    return results


# ==================================================
# 6. EXECUTION ET COMPARAISON
# ==================================================

all_results = []

for model_label, config in MODELS.items():

    model_results = evaluate_model(model_label, config)
    all_results.extend(model_results)


# ==================================================

# ==================================================
# 7. TABLEAU DES RESULTATS
# ==================================================

print("\n" + "=" * 65)
print("RESULTATS DETAILLES")
print("=" * 65)

for result in all_results:
    print(
        f"{result['model']} | "
        f"{result['question_id']} | "
        f"Recall@5: {result['recall@5']:.3f} | "
        f"MRR@5: {result['mrr@5']:.3f} | "
        f"nDCG@5: {result['ndcg@5']:.3f}"
    )


# ==================================================
# 8. MOYENNES
# ==================================================

summary = []

for model_label in MODELS:
    model_results = [
        result for result in all_results
        if result["model"] == model_label
    ]

    summary_row = {"model": model_label}

    for metric in ["recall@5", "mrr@5", "ndcg@5"]:
        summary_row[metric] = (
            sum(result[metric] for result in model_results)
            / len(model_results)
        )

    summary.append(summary_row)

print("\n" + "=" * 65)
print("COMPARAISON FINALE")
print("=" * 65)

for row in summary:
    print(
        f"{row['model']} | "
        f"Recall@5: {row['recall@5']:.4f} | "
        f"MRR@5: {row['mrr@5']:.4f} | "
        f"nDCG@5: {row['ndcg@5']:.4f}"
    )


# ==================================================
# 9. SAUVEGARDE CSV
# ==================================================

detailed_file = OUTPUT_DIR / "detailed_results.csv"
summary_file = OUTPUT_DIR / "summary_results.csv"

with open(detailed_file, "w", newline="", encoding="utf-8") as f:
    writer = csv.DictWriter(
        f,
        fieldnames=[
            "model",
            "question_id",
            "video_id",
            "recall@5",
            "mrr@5",
            "ndcg@5",
            "top_5"
        ]
    )
    writer.writeheader()
    writer.writerows(all_results)

with open(summary_file, "w", newline="", encoding="utf-8") as f:
    writer = csv.DictWriter(
        f,
        fieldnames=[
            "model",
            "recall@5",
            "mrr@5",
            "ndcg@5"
        ]
    )
    writer.writeheader()
    writer.writerows(summary)

print("\nFichiers sauvegardés :")
print(detailed_file)
print(summary_file)

print("\nÉVALUATION TERMINÉE.")
