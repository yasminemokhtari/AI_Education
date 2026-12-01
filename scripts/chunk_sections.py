
import json
from pathlib import Path

# ==========================================
# 1. CONFIGURATION
# ==========================================

BASE_DIR = Path(__file__).resolve().parent.parent

VIDEO_DIR = BASE_DIR / "transcripts" / "video_01"

INPUT_FILE = VIDEO_DIR / "sections.json"
TRANSCRIPTION_FILE = VIDEO_DIR / "cleaned.json"
OUTPUT_FILE = VIDEO_DIR / "chunks.json"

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

        # Avoid a very small final chunk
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
# 3. CHARGEMENT DES DONNÉES
# ==========================================

def main():

    print("Loading thematic sections...")

    with open(INPUT_FILE, "r", encoding="utf-8") as f:
        data = json.load(f)

    with open(TRANSCRIPTION_FILE, "r", encoding="utf-8") as f:
        transcription = json.load(f)

    all_chunks = []
    global_chunk_id = 1

    # ======================================
    # 4. TRAITEMENT SECTION PAR SECTION
    # ======================================

    for section in data["sections"]:

        print(f"Processing section {section['section_id']}...")

        # Retrieve original segments belonging to this section
        section_segments = [
            seg for seg in transcription["segments"]
            if section["start"] <= seg["start"] < section["end"]
        ]

        # Associate each word with its segment timestamps
        word_times = []

        for seg in section_segments:

            words = seg["text"].split()

            for word in words:

                word_times.append({
                    "start": seg["start"],
                    "end": seg["end"]
                })

        # Verify word/timestamp alignment
        section_word_count = len(section["text"].split())

        if section_word_count != len(word_times):

            raise ValueError(
                f"Word/timestamp mismatch in section "
                f"{section['section_id']}: "
                f"{section_word_count} words vs "
                f"{len(word_times)} timestamps"
            )

        # Create chunks for the current section
        section_chunks = create_chunks(
            section["text"],
            CHUNK_SIZE,
            OVERLAP
        )

        # Add timestamps and metadata to each chunk
        for chunk in section_chunks:

            start_index = chunk["start_word"]
            end_index = chunk["end_word"]

            chunk["start_time"] = word_times[start_index]["start"]
            chunk["end_time"] = word_times[end_index - 1]["end"]

            chunk["chunk_id"] = f"C{global_chunk_id}"
            chunk["section_id"] = section["section_id"]
            chunk["section_title"] = section["title"]

            all_chunks.append(chunk)

            global_chunk_id += 1

    # ======================================
    # 5. SAUVEGARDE DES CHUNKS
    # ======================================

    result = {
        "source": data.get("source"),
        "language": data.get("language"),
        "chunk_size": CHUNK_SIZE,
        "overlap": OVERLAP,
        "number_of_chunks": len(all_chunks),
        "chunks": all_chunks
    }

    with open(OUTPUT_FILE, "w", encoding="utf-8") as f:

        json.dump(
            result,
            f,
            ensure_ascii=False,
            indent=4
        )

    # ======================================
    # 6. AFFICHAGE DES RÉSULTATS
    # ======================================

    print("\nChunking completed!")

    print("Number of chunks:", len(all_chunks))
    print("Output:", OUTPUT_FILE)

    for section in data["sections"]:

        count = sum(
            1 for chunk in all_chunks
            if chunk["section_id"] == section["section_id"]
        )

        print(
            f"Section {section['section_id']}: "
            f"{count} chunks"
        )


# ==========================================
# 7. EXECUTION
# ==========================================

if __name__ == "__main__":
    main()
