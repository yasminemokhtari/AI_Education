import json
from pathlib import Path

import numpy as np
from sentence_transformers import SentenceTransformer


# ==========================================
# 1. CONFIGURATION
# ==========================================

BASE_DIR = Path(__file__).resolve().parent.parent

EMBEDDINGS_DIR = (
    BASE_DIR / "embeddings" / "youtube_neural_networks_e5"
)

MODEL_NAME = "intfloat/multilingual-e5-base"

VIDEO_IDS = ["youtube_01", "youtube_02", "youtube_03"]

TOP_K = 5


# ==========================================
# 2. CHARGEMENT DU MODELE
# ==========================================

print("Chargement du modèle E5...")

model = SentenceTransformer(MODEL_NAME)

print("Modèle chargé.")
print("Dimension :", model.get_embedding_dimension())


# ==========================================
# 3. CHARGEMENT DES EMBEDDINGS
# ==========================================

all_embeddings = []
all_metadata = []

for video_id in VIDEO_IDS:

    embeddings_file = (
        EMBEDDINGS_DIR / f"{video_id}_embeddings.npy"
    )

    metadata_file = (
        EMBEDDINGS_DIR / f"{video_id}_metadata.json"
    )

    embeddings = np.load(embeddings_file)

    with open(metadata_file, "r", encoding="utf-8") as f:
        metadata = json.load(f)

    if len(embeddings) != len(metadata):
        raise ValueError(
            f"Nombre de vecteurs et métadonnées différent : {video_id}"
        )

    if embeddings.shape[1] != 768:
        raise ValueError(
            f"Dimension incorrecte pour {video_id} : {embeddings.shape}"
        )

    all_embeddings.append(embeddings)
    all_metadata.extend(metadata)


all_embeddings = np.vstack(all_embeddings)

print("Embeddings chargés :", all_embeddings.shape)
print("Nombre de chunks :", len(all_metadata))


# ==========================================
# 4. RECHERCHE SEMANTIQUE
# ==========================================

def search(query, top_k=TOP_K):

    # Préfixe obligatoire pour les questions avec E5
    query_embedding = model.encode(
        ["query: " + query],
        normalize_embeddings=True
    )

    # Similarité cosinus
    scores = np.dot(
        all_embeddings,
        query_embedding[0]
    )

    # Classement du plus pertinent au moins pertinent
    best_indices = np.argsort(scores)[::-1][:top_k]

    print("\n" + "=" * 70)
    print("QUESTION :", query)
    print("=" * 70)

    for rank, index in enumerate(best_indices, start=1):

        chunk = all_metadata[index]

        print(f"\nRésultat {rank}")
        print("-" * 50)

        print("Score :", round(float(scores[index]), 4))
        print("Vidéo :", chunk["video_id"])
        print("Section :", chunk["section_title"])
        print("Chunk :", chunk["chunk_id"])

        print(
            "Timestamp :",
            round(chunk["start_time"], 2),
            "s -",
            round(chunk["end_time"], 2),
            "s"
        )

        print("\nTexte :")
        print(chunk["text"])


# ==========================================
# 5. INTERFACE DE RECHERCHE
# ==========================================

if __name__ == "__main__":

    print("\nMoteur de recherche sémantique YouTube - E5")
    print("Tape 'exit' pour quitter.")

    while True:

        query = input("\nPose ta question : ").strip()

        if query.lower() in ["exit", "quit"]:
            print("Fin de la recherche.")
            break

        if not query:
            print("Veuillez saisir une question.")
            continue

        search(query)
