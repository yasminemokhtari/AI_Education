
import json
from pathlib import Path


# ==========================================
# 1. CONFIGURATION
# ==========================================

BASE_DIR = Path(__file__).resolve().parent.parent
TRANSCRIPTS_DIR = BASE_DIR / "transcripts"

VIDEO_FOLDERS = ["video_02", "video_03"]

# Frontières choisies après inspection sémantique.
# Chaque valeur correspond au début d'une nouvelle section.

BOUNDARIES = {
   "video_02": [
    (125.56, "Apprentissage supervisé et par renforcement"),
    (205.30, "Réseaux de neurones et Deep Learning"),
    (358.5, "Données d'entraînement et généralisation"),
    (419.7, "Annotation, origine et protection des données"),
    (524.7, "Infrastructures et consommation énergétique"),
],

"video_03": [
    (161.30, "Applications de l'IA et aide à la décision"),
    (230.08, "Explicabilité et boîte noire"),
    (291.1, "Biais dans les données et les algorithmes"),
    (373.6, "Responsabilité humaine et gouvernance"),
],
}


# ==========================================
# 2. CHARGEMENT DES TRANSCRIPTIONS
# ==========================================

def load_transcription(video_name):

    input_file = TRANSCRIPTS_DIR / video_name / "cleaned.json"

    with open(input_file, "r", encoding="utf-8") as file:
        data = json.load(file)

    return data


# ==========================================
# 3. CONSTRUCTION DES SECTIONS
# ==========================================

def create_sections(video_name, segments):

    boundaries = BOUNDARIES[video_name]

    # La première section commence au début de la vidéo.
    section_starts = [
        (float("-inf"), "Introduction")
    ] + boundaries

    sections = []

    for i, (boundary, title) in enumerate(section_starts):

        if i + 1 < len(section_starts):
            next_boundary = section_starts[i + 1][0]
        else:
            next_boundary = float("inf")

        selected_segments = [
            segment for segment in segments
            if float(segment["start"]) >= boundary
            and float(segment["start"]) < next_boundary
        ]

        if not selected_segments:
            print(f"Warning: empty section {i + 1}")
            continue

        start = float(selected_segments[0]["start"])
        end = float(selected_segments[-1]["end"])

        text = " ".join(
            segment.get("text", "").strip()
            for segment in selected_segments
            if segment.get("text", "").strip()
        )

        sections.append({
            "section_id": len(sections) + 1,
            "title": title,
            "start": start,
            "end": end,
            "duration": round(end - start, 3),
            "text": text
        })

    return sections


# ==========================================
# 4. TRAITEMENT DES VIDÉOS
# ==========================================

def main():

    for video_name in VIDEO_FOLDERS:

        print(f"\nProcessing {video_name}...")

        video_dir = TRANSCRIPTS_DIR / video_name

        data = load_transcription(video_name)
        segments = data.get("segments", [])

        sections = create_sections(video_name, segments)

        output_data = {
            "video": video_name,
            "version": 3,
            "method": "Human-validated semantic boundaries",
            "number_of_sections": len(sections),
            "sections": sections
        }

        output_file = video_dir / "sections_v3.json"

        with open(output_file, "w", encoding="utf-8") as file:
            json.dump(
                output_data,
                file,
                ensure_ascii=False,
                indent=4
            )

        print(f"Number of sections: {len(sections)}")

        for section in sections:
            print(
                f"Section {section['section_id']} | "
                f"{section['start']:.1f}s - "
                f"{section['end']:.1f}s | "
                f"{section['title']}"
            )

        print(f"Saved: {output_file}")

    print("\nVersion 3 completed!")


if __name__ == "__main__":
    main()
