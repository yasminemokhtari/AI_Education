# AI Education — Educational Video Processing Pipeline

## Project Overview

This project focuses on building a pipeline to process educational video resources and transform them into structured textual data for an AI-powered learning platform.

The processed resources are intended to support a future Retrieval-Augmented Generation (RAG) system designed to help university students access and understand educational content.

## Processing Pipeline

The pipeline consists of the following steps:

1. **Video ingestion:** Organizing educational video resources.
2. **Audio extraction:** Extracting audio and converting it into WAV format (mono, 16 kHz).
3. **Speech-to-text transcription:** Generating timestamped transcripts using Faster-Whisper.
4. **Text preprocessing:** Cleaning and normalizing transcription text.
5. **Thematic segmentation:** Organizing transcripts into coherent educational sections.
6. **Chunking:** Dividing sections into smaller text units with controlled overlap.
7. **Timestamp alignment:** Associating each chunk with approximate start and end timestamps.

## Repository Structure

```text
AI_Education/
├── scripts/          # Python processing scripts
├── documentation/    # Technical documentation
├── transcripts/      # Generated transcription data (not published)
├── videos/           # Source videos (not published)
├── audio/            # Audio files (not published)
├── .gitignore
└── README.md
```

## Technologies

- Python
- Faster-Whisper
- FFmpeg
- JSON
- Git and GitHub

## Current Progress

- One educational video processed.
- French transcription generated.
- Text preprocessing completed.
- Transcript organized into 9 thematic sections.
- 13 text chunks generated.
- Approximate timestamps associated with chunks.
- Chunk metadata validated through automated checks.

## Future Work

- Process additional educational videos.
- Improve transcription correction and validation.
- Refine semantic chunking.
- Improve timestamp alignment precision.
- Prepare the corpus for embedding generation and vector storage.
- Integrate processed resources into the future RAG system.

## Note

Source videos, audio files, and generated transcripts are excluded from this public repository. They are not distributed as part of this project.
