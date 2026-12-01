
import json
from pathlib import Path

# ==========================================
# CONFIGURATION DES CHEMINS
# ==========================================

BASE_DIR = Path(__file__).resolve().parent.parent

VIDEO_DIR = BASE_DIR / "transcripts" / "video_01"

INPUT_FILE = VIDEO_DIR / "cleaned.json"

OUTPUT_FILE = VIDEO_DIR / "sections.json"
# Définition des sections thématiques
SECTIONS = [
    {
        "section_id": 1,
        "title": "Introduction à l'intelligence artificielle",
        "start": 0.0,
        "end": 45.1
    },
    {
        "section_id": 2,
        "title": "Qu'est-ce qu'un algorithme ?",
        "start": 45.1,
        "end": 116.12
    },
    {
        "section_id": 3,
        "title": "Histoire et évolution de l'intelligence artificielle",
        "start": 116.12,
        "end": 181.2
    },
    {
        "section_id": 4,
        "title": "Intelligence biologique et fonctions cognitives",
        "start": 181.2,
        "end": 254.2
    },
    {
        "section_id": 5,
        "title": "L'approche symbolique et les systèmes experts",
        "start": 254.2,
        "end": 313.04
    },
    {
        "section_id": 6,
        "title": "L'approche numérique ou connexionniste",
        "start": 313.04,
        "end": 345.72
    },
    {
        "section_id": 7,
        "title": "Qu'est-ce que l'intelligence biologique ?",
        "start": 345.72,
        "end": 393.2
    },
    {
        "section_id": 8,
        "title": "Les limites et la spécialisation de l'IA",
        "start": 393.2,
        "end": 429.14
    },
    {
        "section_id": 9,
        "title": "Développement et applications de l'IA dans la société",
        "start": 429.14,
        "end": 493.82
    }
]


def main():
    print("Loading cleaned transcription...")

    with open(INPUT_FILE, "r", encoding="utf-8") as f:
        transcription = json.load(f)

    sections_output = []

    for section in SECTIONS:
        section_segments = []

        for segment in transcription["segments"]:
            # Garder les segments appartenant à cette section
            if (
                segment["start"] >= section["start"]
                and segment["start"] < section["end"]
            ):
                section_segments.append(segment)

        # Reconstruire le texte de la section
        section_text = " ".join(
            segment["text"].strip()
            for segment in section_segments
        )

        sections_output.append({
            **section,
            "text": section_text
        })

    # Informations générales + sections
    result = {
        "source": transcription.get("source"),
        "language": transcription.get("language"),
        "duration": transcription.get("duration"),
        "number_of_sections": len(sections_output),
        "sections": sections_output
    }

    print("Saving thematic sections...")

    with open(OUTPUT_FILE, "w", encoding="utf-8") as f:
        json.dump(result, f, ensure_ascii=False, indent=4)

    print("\nStructuring completed!")
    print("Number of sections:", len(sections_output))
    print("Output:", OUTPUT_FILE)

    for section in sections_output:
        print(
            f"\nSection {section['section_id']}: "
            f"{section['title']}"
        )
        print("Segments:", len([
            s for s in transcription["segments"]
            if section["start"] <= s["start"] < section["end"]
        ]))


if __name__ == "__main__":
    main()
