import json
from pathlib import Path

import numpy as np
from sentence_transformers import SentenceTransformer


# ==========================================
# 1. CONFIGURATION
# ==========================================

BASE_DIR = Path(__file__).resolve().parent.parent

TRANSCRIPTS_DIR = (
    BASE_DIR / "transcripts" / "youtube_neural_networks"
)

VIDEO_FOLDERS = ["youtube_01", "youtube_02", "youtube_03"]

MODEL_NAME = "intfloat/multilingual-e5-base"

OUTPUT_DIR = BASE_DIR / "embeddings" / "youtube_neural_networks_e5"


# ==========================================
# 2. VERIFICATION DE LA DESTINATION
# ==========================================

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

existing_files = list(OUTPUT_DIR.glob("*"))

if existing_files:
    raise RuntimeError(
        "Le dossier de sortie n'est pas vide. "
        "Arrêt pour éviter d'écraser des fichiers."
    )


# ==========================================
# 3. CHARGEMENT DU MODELE
# ==========================================

print("Chargement du modèle E5...")

model = SentenceTransformer(MODEL_NAME)

dimension = model.get_embedding_dimension()

print("Modèle chargé.")
print("Dimension :", dimension)

if dimension != 768:
    raise ValueError("Dimension inattendue : 768 attendues.")


# ==========================================
# 4. GENERATION DES EMBEDDINGS
# ==========================================

total_chunks = 0

for video_id in VIDEO_FOLDERS:

    print(f"\nTraitement de {video_id}...")

    input_file = TRANSCRIPTS_DIR / video_id / "chunks.json"

    if not input_file.exists():
        raise FileNotFoundError(input_file)

    with open(input_file, "r", encoding="utf-8") as f:
        data = json.load(f)

    chunks = data["chunks"]

    if not chunks:
        raise ValueError(f"Aucun chunk trouvé pour {video_id}.")

    # Préfixe obligatoire pour E5
    texts = [
        "passage: " + chunk["text"]
        for chunk in chunks
    ]

    embeddings = model.encode(
        texts,
        batch_size=16,
        show_progress_bar=True,
        normalize_embeddings=True
    )

    # Sauvegarde des vecteurs
    output_file = OUTPUT_DIR / f"{video_id}_embeddings.npy"
    np.save(output_file, embeddings)

    # Sauvegarde des métadonnées originales
    metadata = []

    for chunk in chunks:
        metadata.append({
            "chunk_id": chunk["chunk_id"],
            "video_id": chunk["video_id"],
            "section_id": chunk["section_id"],
            "section_title": chunk["section_title"],
            "start_time": chunk["start_time"],
            "end_time": chunk["end_time"],
            "text": chunk["text"]
        })

    metadata_file = OUTPUT_DIR / f"{video_id}_metadata.json"

    with open(metadata_file, "w", encoding="utf-8") as f:
        json.dump(metadata, f, ensure_ascii=False, indent=4)

    total_chunks += len(chunks)

    print("Nombre de chunks :", len(chunks))
    print("Dimensions :", embeddings.shape)
    print("Embeddings sauvegardés :", output_file)
    print("Métadonnées sauvegardées :", metadata_file)


print("\nGénération E5 terminée !")
print("Total de chunks :", total_chunks)

if total_chunks != 72:
    raise ValueError(f"72 chunks attendus, {total_chunks} obtenus.")

print("Corpus vérifié : 72 chunks.")
