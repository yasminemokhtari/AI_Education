
from pathlib import Path
import json
import re
from html import unescape

# 1. Dossiers du projet
BASE_DIR = Path(__file__).resolve().parent.parent
SUBTITLE_DIR = BASE_DIR / "subtitles" / "youtube_neural_networks"
OUTPUT_DIR = BASE_DIR / "transcripts" / "youtube_neural_networks"

# 2. Reconnaître les timestamps WebVTT
TIMESTAMP_PATTERN = re.compile(
    r"(\d{2}:\d{2}:\d{2}\.\d{3})\s+-->\s+(\d{2}:\d{2}:\d{2}\.\d{3})"
)


def timestamp_to_seconds(timestamp):
    """Convertit HH:MM:SS.mmm en secondes."""
    hours, minutes, seconds = timestamp.split(":")
    return int(hours) * 3600 + int(minutes) * 60 + float(seconds)


def convert_vtt_file(vtt_path, video_number):
    """Convertit un fichier VTT en raw.json et raw.txt."""

    content = vtt_path.read_text(encoding="utf-8-sig")
    lines = content.splitlines()

    segments = []
    current_start = None
    current_end = None
    current_text = []

    def save_segment():
        if current_start is not None and current_text:
            text = " ".join(current_text)
            text = unescape(re.sub(r"<[^>]+>", "", text)).strip()

            if text:
                segments.append({
                    "start": current_start,
                    "end": current_end,
                    "text": text
                })

    for line in lines:
        line = line.strip()

        match = TIMESTAMP_PATTERN.match(line)

        if match:
            save_segment()
            current_start = timestamp_to_seconds(match.group(1))
            current_end = timestamp_to_seconds(match.group(2))
            current_text = []

        elif line and not line.startswith(
            ("WEBVTT", "Kind:", "Language:")
        ):
            if current_start is not None:
                current_text.append(line)

    save_segment()

    # 3. Construire la transcription complète
    full_text = " ".join(segment["text"] for segment in segments)

    # 4. Calculer la durée
    duration = max(
        (segment["end"] for segment in segments),
        default=0
    )

    # 5. Construire le fichier JSON
    result = {
        "source": vtt_path.name,
        "language": "en",
        "language_probability": None,
        "duration": duration,
        "text": full_text,
        "segments": segments
    }

    # 6. Créer un dossier pour chaque vidéo
    video_dir = OUTPUT_DIR / f"youtube_{video_number:02d}"
    video_dir.mkdir(parents=True, exist_ok=True)

    # 7. Enregistrer raw.json
    with open(video_dir / "raw.json", "w", encoding="utf-8") as f:
        json.dump(result, f, ensure_ascii=False, indent=2)

    # 8. Enregistrer raw.txt
    with open(video_dir / "raw.txt", "w", encoding="utf-8") as f:
        f.write(full_text)

    print(
        f"Video {video_number:02d}: "
        f"{len(segments)} segments | "
        f"{duration:.2f} secondes | "
        f"{len(full_text)} caractères"
    )


def main():
    vtt_files = sorted(SUBTITLE_DIR.glob("*.vtt"))

    if not vtt_files:
        print("Aucun fichier VTT trouvé.")
        return

    for number, vtt_path in enumerate(vtt_files, start=1):
        convert_vtt_file(vtt_path, number)

    print("\nConversion terminée.")


if __name__ == "__main__":
    main()
