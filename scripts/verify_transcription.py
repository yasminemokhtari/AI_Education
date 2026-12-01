
import json
from pathlib import Path

# Charger la transcription corrigée
p = Path("../transcripts/1699798282_480_cleaned.json")

with open(p, "r", encoding="utf-8") as file:
    data = json.load(file)

# Afficher tous les segments avec leurs timestamps
for segment in data["segments"]:
    start = segment["start"]
    end = segment["end"]
    text = segment["text"]

    print(f"[{start:.2f}s - {end:.2f}s] {text}")
