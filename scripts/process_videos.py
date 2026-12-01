
from pathlib import Path
import subprocess
import json
from faster_whisper import WhisperModel

# 1. Define project paths
BASE_DIR = Path(__file__).resolve().parent.parent

VIDEO_DIR = BASE_DIR / "videos"
AUDIO_DIR = BASE_DIR / "audio"
OUTPUT_DIR = BASE_DIR / "transcripts"

AUDIO_DIR.mkdir(parents=True, exist_ok=True)
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

# 2. Load Whisper model
print("Loading Whisper model...")

model = WhisperModel(
    "small",
    device="cpu",
    compute_type="int8"
)

# 3. Find all MP4 videos
video_files = list(VIDEO_DIR.glob("*.mp4"))

if not video_files:
    print("No MP4 videos found.")

# 4. Process each video
for video_file in video_files:

    print(f"\nProcessing: {video_file.name}")
    video_output_dir = OUTPUT_DIR / video_file.stem
    video_output_dir.mkdir(parents=True, exist_ok=True)
    audio_file = AUDIO_DIR / f"{video_file.stem}.wav"

    # 5. Extract audio with FFmpeg
    print("Extracting audio...")

    subprocess.run([
        "ffmpeg",
        "-i", str(video_file),
        "-vn",
        "-ac", "1",
        "-ar", "16000",
        "-c:a", "pcm_s16le",
        "-y",
        str(audio_file)
    ], check=True)

    # 6. Transcribe audio
    print("Starting transcription...")

    segments, info = model.transcribe(
        str(audio_file),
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

    # 7. Save TXT
    txt_path = video_output_dir / "raw.txt"

    txt_path.write_text(
        transcription,
        encoding="utf-8"
    )

    # 8. Save JSON
    json_data = {
        "source": video_file.name,
        "language": info.language,
        "language_probability": info.language_probability,
        "duration": info.duration,
        "text": transcription,
        "segments": results
    }

    json_path = video_output_dir / "raw.json"

    json_path.write_text(
        json.dumps(json_data, ensure_ascii=False, indent=4),
        encoding="utf-8"
    )

    # 9. Delete temporary WAV
    if txt_path.exists() and json_path.exists():
        audio_file.unlink()
        print("Temporary WAV deleted.")

    print(f"Detected language: {info.language}")
    print(f"TXT saved: {txt_path.name}")
    print(f"JSON saved: {json_path.name}")

print("\nAll videos processed!")
