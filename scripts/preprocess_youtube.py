
from pathlib import Path
import json
import re
import unicodedata

# 1. Dossiers
BASE_DIR = Path(__file__).resolve().parent.parent
INPUT_DIR = BASE_DIR / "transcripts" / "youtube_neural_networks"
OUTPUT_DIR = INPUT_DIR

def clean_text(text):
    """Nettoie le texte sans modifier son sens."""

    # Normalisation Unicode
    text = unicodedata.normalize("NFKC", text)

    # Supprimer les caractères de contrôle inutiles
    text = "".join(
        char for char in text
        if unicodedata.category(char)[0] != "C" or char in "\t\n"
    )

    # Supprimer les espaces multiples
    text = re.sub(r"\s+", " ", text)

    return text.strip()


def preprocess_video(video_dir):
    """Nettoie la transcription d'une vidéo."""

    raw_path = video_dir / "raw.json"

    if not raw_path.exists():
        print(f"Fichier manquant : {raw_path}")
        return

    with open(raw_path, "r", encoding="utf-8") as f:
        data = json.load(f)

    cleaned_segments = []

    for segment in data["segments"]:
        cleaned = clean_text(segment["text"])

        if cleaned:
            cleaned_segments.append({
                "start": segment["start"],
                "end": segment["end"],
                "text": cleaned
            })

    # Reconstruire le texte complet
    full_text = " ".join(
        segment["text"] for segment in cleaned_segments
    )

    cleaned_data = {
        "source": data["source"],
        "language": data["language"],
        "language_probability": data["language_probability"],
        "duration": data["duration"],
        "text": full_text,
        "segments": cleaned_segments
    }

    # Enregistrer cleaned.json
    output_path = video_dir / "cleaned.json"

    with open(output_path, "w", encoding="utf-8") as f:
        json.dump(cleaned_data, f, ensure_ascii=False, indent=2)

    # Enregistrer cleaned.txt
    txt_path = video_dir / "cleaned.txt"

    with open(txt_path, "w", encoding="utf-8") as f:
        f.write(full_text)

    print(
        f"{video_dir.name}: "
        f"{len(cleaned_segments)} segments conservés | "
        f"{len(full_text)} caractères"
    )


def main():
    video_dirs = sorted(INPUT_DIR.glob("youtube_*"))

    if not video_dirs:
        print("Aucun dossier vidéo trouvé.")
        return

    for video_dir in video_dirs:
        if video_dir.is_dir():
            preprocess_video(video_dir)

    print("\nNettoyage terminé.")


if __name__ == "__main__":
    main()
