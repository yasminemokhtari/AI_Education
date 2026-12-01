
import json
from pathlib import Path

import numpy as np
from sentence_transformers import SentenceTransformer


# ==========================================
# 1. CONFIGURATION
# ==========================================

BASE_DIR = Path(__file__).resolve().parent.parent

VIDEO_FOLDERS = ["video_01", "video_02", "video_03"]

MODEL_NAME = "paraphrase-multilingual-MiniLM-L12-v2"

OUTPUT_DIR = BASE_DIR / "embeddings"


# ==========================================
# 2. CHARGEMENT DU MODELE
# ==========================================

print("Chargement du modèle...")
model = SentenceTransformer(MODEL_NAME)

print("Modèle chargé.")
print("Dimension :", model.get_embedding_dimension())


# ==========================================
# 3. GENERATION DES EMBEDDINGS
# ==========================================

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

for video_id in VIDEO_FOLDERS:

    print(f"\nTraitement de {video_id}...")

    input_file = BASE_DIR / "transcripts" / video_id / "chunks_v2.json"

    with open(input_file, "r", encoding="utf-8") as f:
        data = json.load(f)

    chunks = data["chunks"]

    texts = [chunk["text"] for chunk in chunks]

    embeddings = model.encode(
        texts,
        batch_size=16,
        show_progress_bar=True,
        normalize_embeddings=True
    )

    # Sauvegarde des vecteurs
    output_file = OUTPUT_DIR / f"{video_id}_embeddings.npy"
    np.save(output_file, embeddings)

    # Sauvegarde des métadonnées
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

    print(f"Nombre de chunks : {len(chunks)}")
    print(f"Dimensions : {embeddings.shape}")
    print(f"Embeddings sauvegardés : {output_file}")
    print(f"Métadonnées sauvegardées : {metadata_file}")


print("\nGénération des embeddings terminée !")
