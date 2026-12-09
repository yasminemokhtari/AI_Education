
import json
from pathlib import Path

# ==========================================
# 1. CONFIGURATION
# ==========================================

BASE_DIR = Path(__file__).resolve().parent.parent

TRANSCRIPTS_DIR = (
    BASE_DIR / "transcripts" / "youtube_neural_networks"
)

VIDEO_FOLDERS = ["youtube_01", "youtube_02", "youtube_03"]

CHUNK_SIZE = 170
OVERLAP = 35
MIN_CHUNK_SIZE = 40


# ==========================================
# 2. FONCTION DE CHUNKING
# ==========================================

def create_chunks(text, chunk_size, overlap):

    words = text.split()
    chunks = []

    start = 0
    chunk_number = 1

    while start < len(words):

        end = min(start + chunk_size, len(words))

        remaining = len(words) - end

        if 0 < remaining < MIN_CHUNK_SIZE:
            end = len(words) - MIN_CHUNK_SIZE

        chunk_words = words[start:end]

        chunks.append({
            "chunk_number": chunk_number,
            "start_word": start,
            "end_word": end,
            "text": " ".join(chunk_words)
        })

        if end == len(words):
            break

        chunk_number += 1
        start = end - overlap

    return chunks


# ==========================================
# 3. TRAITEMENT D'UNE VIDÉO
# ==========================================

def process_video(video_name):

    print(f"\nProcessing {video_name}...")

    video_dir = TRANSCRIPTS_DIR / video_name

    sections_file = video_dir / "sections.json"
    transcription_file = video_dir / "cleaned.json"

    output_file = video_dir / "chunks.json"

    # Vérification des fichiers nécessaires

    if not sections_file.exists():
        raise FileNotFoundError(
            f"Sections file not found: {sections_file}"
        )

    if not transcription_file.exists():
        raise FileNotFoundError(
            f"Transcription file not found: {transcription_file}"
        )

    # Chargement des données

    with open(sections_file, "r", encoding="utf-8") as f:
        sections = json.load(f)

    with open(transcription_file, "r", encoding="utf-8") as f:
        transcription = json.load(f)

    all_chunks = []
    global_chunk_id = 1

    # ======================================
    # 4. TRAITEMENT SECTION PAR SECTION
    # ======================================

    for section in sections:

        print(
            f"Processing section {section['section_id']}..."
        )

        # Sélection des segments appartenant à la section

        section_segments = [
            seg for seg in transcription["segments"]
            if section["start"] <= seg["start"] < section["end"]
        ]

        # Suppression des segments vides

        section_segments = [
            seg for seg in section_segments
            if seg.get("text", "").strip()
        ]

        # Construction du texte de la section

        section_text = " ".join(
            seg["text"].strip()
            for seg in section_segments
        )

        # Vérification des sections vides

        if not section_text.strip():

            print(
                f"Section {section['section_id']} "
                "is empty. Skipping..."
            )

            continue

        # Association des mots aux timestamps des segments

        word_times = []

        for seg in section_segments:

            for word in seg["text"].split():

                word_times.append({
                    "start": seg["start"],
                    "end": seg["end"]
                })

        # Création des chunks

        section_chunks = create_chunks(
            section_text,
            CHUNK_SIZE,
            OVERLAP
        )

        # ==================================
        # 5. AJOUT DES MÉTADONNÉES
        # ==================================

        for chunk in section_chunks:

            start_index = chunk["start_word"]
            end_index = chunk["end_word"]

            chunk["start_time"] = (
                word_times[start_index]["start"]
            )

            chunk["end_time"] = (
                word_times[end_index - 1]["end"]
            )

            chunk["chunk_id"] = (
                f"{video_name}_C{global_chunk_id}"
            )

            chunk["video_id"] = video_name

            chunk["section_id"] = section["section_id"]

            chunk["section_title"] = section["title"]

            all_chunks.append(chunk)

            global_chunk_id += 1

    # ======================================
    # 6. SAUVEGARDE DES CHUNKS
    # ======================================

    result = {
        "source": video_name,
        "language": transcription.get("language"),
        "chunk_size": CHUNK_SIZE,
        "overlap": OVERLAP,
        "number_of_chunks": len(all_chunks),
        "chunks": all_chunks
    }

    with open(output_file, "w", encoding="utf-8") as f:

        json.dump(
            result,
            f,
            ensure_ascii=False,
            indent=4
        )

    print(f"\nChunking completed for {video_name}!")

    print("Number of chunks:", len(all_chunks))

    print("Output:", output_file)


# ==========================================
# 7. EXÉCUTION PRINCIPALE
# ==========================================

def main():

    for video_name in VIDEO_FOLDERS:

        process_video(video_name)

    print("\nAll YouTube videos processed successfully!")


if __name__ == "__main__":
    main()
