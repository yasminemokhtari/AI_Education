import csv
import gc
import json
from pathlib import Path

import numpy as np
from sentence_transformers import SentenceTransformer


# ==========================================
# 1. CONFIGURATION
# ==========================================

BASE_DIR = Path(__file__).resolve().parent.parent

MINILM_DIR = BASE_DIR / "embeddings" / "youtube_neural_networks"
E5_DIR = BASE_DIR / "embeddings" / "youtube_neural_networks_e5"

VIDEO_IDS = ["youtube_01", "youtube_02", "youtube_03"]

MINILM_MODEL = "paraphrase-multilingual-MiniLM-L12-v2"
E5_MODEL = "intfloat/multilingual-e5-base"

TARGET_CHUNK = "youtube_03_C13"
TOP_K = 5

QUESTIONS = [
    {
        "id": 1,
        "language": "English technical",
        "text": "How does backpropagation propagate errors from the output layer to hidden layers?"
    },
    {
        "id": 2,
        "language": "English indirect",
        "text": "What happens to the earlier neurons when the network tries to correct its final predictions?"
    },
    {
        "id": 3,
        "language": "French",
        "text": "Pourquoi faut-il combiner les contributions de tous les neurones de sortie pour ajuster la couche cachée précédente ?"
    },
    {
        "id": 4,
        "language": "Arabic",
        "text": "لماذا يجب جمع مساهمات جميع عصبونات طبقة الإخراج لتحديد التعديلات اللازمة في الطبقة المخفية السابقة؟"
    },
    {
        "id": 5,
        "language": "Darija",
        "text": "كيفاش تنتقل التغييرات من طبقة الإخراج للطبقات المخفية في عملية الانتشار العكسي?"
    },
    {
        "id": 6,
        "language": "English targeted",
        "text": "Why are the contributions from all output neurons summed when updating the previous hidden layer?"
    }
]


# ==========================================
# 2. CHARGEMENT ET VALIDATION DES DONNEES
# ==========================================

def load_dataset(directory, expected_dimension=None):
    embeddings_list = []
    metadata_list = []

    for video_id in VIDEO_IDS:
        embeddings = np.load(
            directory / f"{video_id}_embeddings.npy"
        )

        with open(
            directory / f"{video_id}_metadata.json",
            "r",
            encoding="utf-8"
        ) as file:
            metadata = json.load(file)

        if len(embeddings) != len(metadata):
            raise ValueError(
                f"Nombre de vecteurs et métadonnées différent : {video_id}"
            )

        if expected_dimension and embeddings.shape[1] != expected_dimension:
            raise ValueError(
                f"Dimension incorrecte pour {video_id}: {embeddings.shape}"
            )

        embeddings_list.append(embeddings)
        metadata_list.extend(metadata)

    return np.vstack(embeddings_list), metadata_list


print("\nValidation des données...")

minilm_embeddings, minilm_metadata = load_dataset(
    MINILM_DIR, expected_dimension=384
)

e5_embeddings, e5_metadata = load_dataset(
    E5_DIR, expected_dimension=768
)

minilm_ids = [item["chunk_id"] for item in minilm_metadata]
e5_ids = [item["chunk_id"] for item in e5_metadata]

if minilm_ids != e5_ids:
    raise ValueError("Les identifiants des chunks ne correspondent pas.")

if minilm_ids.count(TARGET_CHUNK) != 1:
    raise ValueError("Le chunk cible doit apparaître exactement une fois.")

print("Nombre de chunks :", len(minilm_metadata))
print("Identifiants identiques :", True)
print("Chunk cible :", TARGET_CHUNK)


# ==========================================
# 3. CALCUL DES CLASSEMENTS
# ==========================================

def evaluate_model(model_name, embeddings, prefix=""):
    print(f"\nChargement du modèle : {model_name}")

    model = SentenceTransformer(model_name)

    questions = [
        prefix + item["text"]
        for item in QUESTIONS
    ]

    query_vectors = model.encode(
        questions,
        normalize_embeddings=True,
        show_progress_bar=False
    )

    if query_vectors.shape[1] != embeddings.shape[1]:
        raise ValueError("Dimension des questions incorrecte.")

    results = []

    for question, query_vector in zip(QUESTIONS, query_vectors):
        scores = np.dot(embeddings, query_vector)
        ranked_indices = np.argsort(scores)[::-1]

        target_index = minilm_ids.index(TARGET_CHUNK)
        target_positions = np.where(ranked_indices == target_index)[0]

        target_rank = int(target_positions[0]) + 1

        top_chunks = [
            minilm_metadata[index]["chunk_id"]
            for index in ranked_indices[:TOP_K]
        ]

        results.append({
            "question_id": question["id"],
            "language": question["language"],
            "question": question["text"],
            "target_rank": target_rank,
            "target_score": float(scores[target_index]),
            "top5": top_chunks
        })

    del model
    del query_vectors
    gc.collect()

    return results


# ==========================================
# 4. COMPARAISON DES DEUX MODELES
# ==========================================

minilm_results = evaluate_model(
    MINILM_MODEL,
    minilm_embeddings
)

e5_results = evaluate_model(
    E5_MODEL,
    e5_embeddings,
    prefix="query: "
)


# ==========================================
# 5. AFFICHAGE DES RESULTATS
# ==========================================

print("\n" + "=" * 75)
print("COMPARAISON MINILM / E5")
print("=" * 75)

for mini, e5 in zip(minilm_results, e5_results):
    print(f"\nQuestion {mini['question_id']} - {mini['language']}")
    print("MiniLM : rang", mini["target_rank"],
          "| Top 5 :", ", ".join(mini["top5"]))
    print("E5     : rang", e5["target_rank"],
          "| Top 5 :", ", ".join(e5["top5"]))


def calculate_metrics(results):
    ranks = [item["target_rank"] for item in results]

    recall_at_5 = sum(rank <= TOP_K for rank in ranks) / len(ranks)

    mrr_at_5 = sum(
        1 / rank if rank <= TOP_K else 0
        for rank in ranks
    ) / len(ranks)

    found_ranks = [rank for rank in ranks if rank <= TOP_K]

    mean_rank = (
        sum(found_ranks) / len(found_ranks)
        if found_ranks else None
    )

    return recall_at_5, mrr_at_5, mean_rank


mini_metrics = calculate_metrics(minilm_results)
e5_metrics = calculate_metrics(e5_results)

print("\n" + "=" * 75)
print("METRIQUES FINALES")
print("=" * 75)

print(f"{'Métrique':<25} {'MiniLM':>12} {'E5':>12}")
print("-" * 52)

print(
    f"{'Recall@5':<25} "
    f"{mini_metrics[0]:>11.2%} "
    f"{e5_metrics[0]:>11.2%}"
)

print(
    f"{'MRR@5':<25} "
    f"{mini_metrics[1]:>12.4f} "
    f"{e5_metrics[1]:>12.4f}"
)

mini_rank = (
    f"{mini_metrics[2]:.2f}"
    if mini_metrics[2] is not None else "N/A"
)

e5_rank = (
    f"{e5_metrics[2]:.2f}"
    if e5_metrics[2] is not None else "N/A"
)

print(f"{'Rang moyen (trouvés)':<25} {mini_rank:>12} {e5_rank:>12}")


# ==========================================
# 6. EXPORT CSV
# ==========================================

output_dir = BASE_DIR / "results"
output_dir.mkdir(exist_ok=True)

output_file = output_dir / "youtube_model_comparison.csv"

with open(output_file, "w", newline="", encoding="utf-8-sig") as file:
    fieldnames = [
        "question_id",
        "language",
        "question",
        "minilm_rank",
        "e5_rank",
        "minilm_target_score",
        "e5_target_score",
        "minilm_top5",
        "e5_top5"
    ]

    writer = csv.DictWriter(file, fieldnames=fieldnames)
    writer.writeheader()

    for mini, e5 in zip(minilm_results, e5_results):
        writer.writerow({
            "question_id": mini["question_id"],
            "language": mini["language"],
            "question": mini["question"],
            "minilm_rank": mini["target_rank"],
            "e5_rank": e5["target_rank"],
            "minilm_target_score": round(mini["target_score"], 4),
            "e5_target_score": round(e5["target_score"], 4),
            "minilm_top5": " | ".join(mini["top5"]),
            "e5_top5": " | ".join(e5["top5"])
        })

print("\nRésultats sauvegardés dans :", output_file)
print("Comparaison terminée.")
