
import json
from pathlib import Path

# ==========================================
# 1. CONFIGURATION
# ==========================================

BASE_DIR = Path(__file__).resolve().parent.parent
TRANSCRIPTS_DIR = BASE_DIR / "transcripts"

VIDEO_FOLDERS = ["video_01", "video_02", "video_03"]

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

    # Video 1 keeps its previous segmentation
    if video_name == "video_01":
        sections_file = video_dir / "sections.json"
    else:
        sections_file = video_dir / "sections_v3.json"

    transcription_file = video_dir / "cleaned.json"
    output_file = video_dir / "chunks_v2.json"

    with open(sections_file, "r", encoding="utf-8") as f:
        data = json.load(f)

    with open(transcription_file, "r", encoding="utf-8") as f:
        transcription = json.load(f)

    all_chunks = []
    global_chunk_id = 1

    # ======================================
    # 4. TRAITEMENT SECTION PAR SECTION
    # ======================================

    for section in data["sections"]:

        print(f"Processing section {section['section_id']}...")

        section_segments = [
            seg for seg in transcription["segments"]
            if section["start"] <= seg["start"] < section["end"]
        ]

        word_times = []

        for seg in section_segments:
            for word in seg["text"].split():
                word_times.append({
                    "start": seg["start"],
                    "end": seg["end"]
                })

                section_text = " ".join(
            seg["text"].strip()
            for seg in section_segments
            if seg.get("text", "").strip()
        )

        section_chunks = create_chunks(
            section_text,
            CHUNK_SIZE,
            OVERLAP
        )

        for chunk in section_chunks:

            start_index = chunk["start_word"]
            end_index = chunk["end_word"]

            chunk["start_time"] = word_times[start_index]["start"]
            chunk["end_time"] = word_times[end_index - 1]["end"]

            chunk["chunk_id"] = f"{video_name}_C{global_chunk_id}"
            chunk["video_id"] = video_name
            chunk["section_id"] = section["section_id"]
            chunk["section_title"] = section["title"]

            all_chunks.append(chunk)
            global_chunk_id += 1

    # ======================================
    # 5. SAUVEGARDE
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
        json.dump(result, f, ensure_ascii=False, indent=4)

    print(f"\nChunking completed for {video_name}!")
    print("Number of chunks:", len(all_chunks))
    print("Output:", output_file)


# ==========================================
# 6. EXECUTION
# ==========================================

def main():

    for video_name in VIDEO_FOLDERS:
        process_video(video_name)

    print("\nAll videos processed successfully!")


if __name__ == "__main__":
    main()
