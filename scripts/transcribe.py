
from faster_whisper import WhisperModel
from pathlib import Path
import json

# 1. Define project paths
BASE_DIR = Path(__file__).resolve().parent.parent

AUDIO_DIR = BASE_DIR / "audio"
OUTPUT_DIR = BASE_DIR / "transcripts"

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

# 2. Load Whisper model
print("Loading Whisper model...")

model = WhisperModel(
    "small",
    device="cpu",
    compute_type="int8"
)

# 3. Find all WAV files
audio_files = list(AUDIO_DIR.glob("*.wav"))

if not audio_files:
    print("No WAV files found in the audio folder.")

# 4. Transcribe each audio file
for AUDIO_FILE in audio_files:

    print(f"\nTranscribing: {AUDIO_FILE.name}")

    segments, info = model.transcribe(
        str(AUDIO_FILE),
        beam_size=5,
        vad_filter=True
    )

    results = []
    full_text = []

    for segment in segments:

        item = {
            "start": round(segment.start, 2),
            "end": round(segment.end, 2),
            "text": segment.text.strip()
        }

        results.append(item)
        full_text.append(segment.text.strip())

    transcription = " ".join(full_text)

    # 5. Save TXT
    txt_path = OUTPUT_DIR / f"{AUDIO_FILE.stem}.txt"

    txt_path.write_text(
        transcription,
        encoding="utf-8"
    )

    # 6. Save JSON
    json_data = {
        "source": AUDIO_FILE.name,
        "language": info.language,
        "language_probability": info.language_probability,
        "duration": info.duration,
        "text": transcription,
        "segments": results
    }

    json_path = OUTPUT_DIR / f"{AUDIO_FILE.stem}.json"

    json_path.write_text(
        json.dumps(json_data, ensure_ascii=False, indent=4),
        encoding="utf-8"
    )

    print(f"Detected language: {info.language}")
    print(f"Number of segments: {len(results)}")
    print(f"TXT saved: {txt_path.name}")
    print(f"JSON saved: {json_path.name}")

    # 7. Delete WAV after successful transcription
    if json_path.exists() and txt_path.exists():
        AUDIO_FILE.unlink()
        print(f"WAV deleted: {AUDIO_FILE.name}")

print("\nAll transcriptions completed!")