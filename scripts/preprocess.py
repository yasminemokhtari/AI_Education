
import re
import json
import unicodedata
from pathlib import Path


# ==========================================
# 1. NETTOYAGE DU TEXTE
# ==========================================

def clean_text(text):
    """
    Nettoie le texte brut d'une transcription.
    """

    # Normaliser les caractères Unicode
    text = unicodedata.normalize("NFC", text)

    # Supprimer les caractères de contrôle indésirables
    text = "".join(
        char for char in text
        if unicodedata.category(char) != "Cc"
        or char in "\n\t"
    )

    # Remplacer les espaces multiples par un seul espace
    text = re.sub(r"\s+", " ", text)

    # Supprimer les espaces au début et à la fin
    text = text.strip()

    # Supprimer les espaces avant la ponctuation,
    # sauf avant ! ? ; : en typographie française
    text = re.sub(r"\s+([,.])", r"\1", text)

    return text


# ==========================================
# 2. CORRECTION DES ERREURS DE TRANSCRIPTION
# ==========================================

# Corrections vérifiées manuellement avec l'audio
CORRECTIONS = {
    "ponché": "penché",
    "cache": "tâche",
    "étour de riz": "erreur",
    "rêveux": "vais",
    "paraissait et erreur": "par essais et erreurs",
    "exponentielle": "exponentiel",
    "devenue numérique": "devenu numérique",
    "enceintes connectés": "enceintes connectées", 
}


def correct_text(text):
    """
    Applique les corrections validées manuellement.
    """

    for wrong, correct in CORRECTIONS.items():

        text = re.sub(
            rf"\b{re.escape(wrong)}\b",
            correct,
            text,
            flags=re.IGNORECASE
        )

    return text


# ==========================================
# 3. CONFIGURATION DES CHEMINS
# ==========================================

BASE_DIR = Path(__file__).resolve().parent.parent

VIDEO_ID = "1699798282_480"

VIDEO_DIR = BASE_DIR / "transcripts" / "video_01"

INPUT_FILE = VIDEO_DIR / "raw.json"

OUTPUT_FILE = VIDEO_DIR / "cleaned.json"
# ==========================================
# 4. CHARGEMENT DE LA TRANSCRIPTION
# ==========================================

print("Loading transcription...")

with open(INPUT_FILE, "r", encoding="utf-8") as file:
    data = json.load(file)


# ==========================================
# 5. NETTOYAGE ET CORRECTION DES SEGMENTS
# ==========================================

print("Cleaning and correcting segments...")

for segment in data["segments"]:

    original_text = segment["text"]

    # Nettoyage
    cleaned_text = clean_text(original_text)

    # Correction
    corrected_text = correct_text(cleaned_text)

    # Mise à jour du segment
    segment["text"] = corrected_text


# ==========================================
# 6. RECONSTRUCTION DU TEXTE COMPLET
# ==========================================

data["text"] = " ".join(
    segment["text"]
    for segment in data["segments"]
)


# ==========================================
# 7. SAUVEGARDE DU RÉSULTAT
# ==========================================

with open(OUTPUT_FILE, "w", encoding="utf-8") as file:

    json.dump(
        data,
        file,
        ensure_ascii=False,
        indent=4
    )


# ==========================================
# 8. AFFICHAGE DU RÉSULTAT
# ==========================================

print("\nPreprocessing completed successfully!")

print("Language:", data["language"])

print("Segments processed:", len(data["segments"]))

print("Corrections applied:", len(CORRECTIONS))

print("Output file:", OUTPUT_FILE.name)
