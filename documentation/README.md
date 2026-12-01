# AI Education — Educational Resource Processing Pipeline

## 1. Project Overview

This project aims to prepare educational video resources for integration into an AI-powered learning platform designed for university students.

The processing pipeline transforms educational videos into structured and searchable textual data that can later be used to build a Retrieval-Augmented Generation (RAG) system.

## 2. Processing Pipeline

Each educational video goes through the following steps:

1. **Video ingestion:** collect and organize source videos.
2. **Audio extraction:** extract audio from video files and convert it into WAV format (mono, 16 kHz).
3. **Speech-to-text transcription:** generate a timestamped transcript using Faster-Whisper.
4. **Text preprocessing:** normalize text, clean transcription artifacts and apply corrections.
5. **Thematic segmentation:** organize the transcript into coherent educational sections.
6. **Chunking and timestamp alignment:** divide thematic sections into smaller text units with controlled overlap and associate each chunk with its approximate start and end timestamps.
7. **Documentation:** record metadata, processing parameters and output structure.

## 3. Project Structure

```text
AI_Education/
├── videos/          # Original educational videos
├── audio/           # Extracted or temporary audio files
├── transcripts/     # Transcription and structured text data
│   └── video_01/
├── scripts/         # Python processing scripts
└── documentation/   # Technical documentation
```

## 4. Current Progress

- First educational video processed.
- French transcription generated using Faster-Whisper.
- Text preprocessing completed.
- Transcript organized into 9 thematic sections.
- 13 text chunks generated.
- Chunk metadata inspected and validated.
- Chunk timestamps extracted from the original transcription segments.
- Chunk metadata validated through six automated checks.

## 5. Current Chunking Parameters

| Parameter | Value |
|---|---:|
| Chunk size | 170 words |
| Overlap | 35 words |
| Number of chunks | 13 |
| Language | French |

## 6. Future Work

- Process additional educational videos.
- Improve transcription correction and validation.
- Refine semantic chunking.
- Add metadata such as source timestamps.
- Prepare the corpus for embedding generation and vector storage.
- Integrate the processed resources into the future RAG system.
