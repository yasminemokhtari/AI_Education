
import json
from pathlib import Path

# Chemins du projet
BASE_DIR = Path(__file__).resolve().parent.parent
TRANSCRIPTS_DIR = BASE_DIR / "transcripts" / "youtube_neural_networks"

# Frontières des sections pour chaque vidéo
VIDEO_BOUNDARIES = {
    "youtube_01": [
        (0.00, "Introduction to Neural Networks"),
        (163.38, "Neural Network Architecture"),
        (348.92, "Hierarchical Feature Recognition"),
        (531.44, "Network Parameters, Weights and Weighted Sums"),
        (614.26, "Sigmoid Function and Bias"),
        (751.04, "Learning and Network Parameters"),
        (820.52, "Matrix and Vector Representation"),
        (917.82, "Neural Networks as Mathematical Functions"),
        (1050.28, "Modern Activation Functions: ReLU vs Sigmoid"),
    ],

    "youtube_02": [
        (4.18, "Neural Network Recap and Learning Objectives"),
        (164.90, "Cost Function and Neural Network Learning"),
        (320.78, "Gradient Descent in One Dimension"),
        (415.94, "Multivariable Gradient and Neural Network Optimization"),
        (563.82, "Gradient Descent and the Importance of Network Parameters"),
        (739.88, "Model Performance and Generalization"),
        (861.08, "What Hidden Layers Actually Learn"),
        (998.48, "Further Learning Resources"),
        (1058.28, "Memorization, Generalization and Optimization Landscape"),
    ],

    "youtube_03": [
        (4.06, "Introduction to Backpropagation"),
        (103.26, "The Gradient and Sensitivity of Network Parameters"),
        (168.42, "How One Training Example Influences Learning"),
        (282.04, "Adjusting Weights and Biases in the Output Layer"),
        (401.94, "Backpropagating Changes Through Hidden Layers"),
        (508.96, "Combining Gradients Across Training Examples"),
        (573.96, "Mini-Batch Gradient Descent and Stochastic Optimization"),
        (635.96, "Summary of the Backpropagation Algorithm"),
        (717.34, "Training Data and the MNIST Database"),
    ],

}

# Fin spécifique de youtube_02 pour exclure le générique
VIDEO_ENDS = {
    "youtube_02": 1198.16
}


def detect_sections(video_folder):
    video_name = video_folder.name

    if video_name not in VIDEO_BOUNDARIES:
        print(f"Configuration introuvable pour {video_name}")
        return

    input_file = video_folder / "cleaned.json"

    if not input_file.exists():
        print(f"Fichier introuvable : {input_file}")
        return

    with open(input_file, "r", encoding="utf-8") as f:
        data = json.load(f)

    segments = data["segments"]
    boundaries = VIDEO_BOUNDARIES[video_name]
    sections = []

    for i, (start, title) in enumerate(boundaries):
        if i + 1 < len(boundaries):
            end = boundaries[i + 1][0]
        else:
            end = VIDEO_ENDS.get(video_name, data["duration"])

        section_segments = [
            segment for segment in segments
            if segment["start"] >= start and segment["start"] < end
        ]

        section_text = " ".join(
            segment["text"] for segment in section_segments
        )

        sections.append({
            "section_id": i + 1,
            "title": title,
            "start": start,
            "end": end,
            "text": section_text,
            "num_segments": len(section_segments)
        })

    output_file = video_folder / "sections.json"

    with open(output_file, "w", encoding="utf-8") as f:
        json.dump(sections, f, ensure_ascii=False, indent=4)

    print(f"\nVidéo : {video_name}")
    print(f"Nombre de sections : {len(sections)}")

    for section in sections:
        print(
            f"\nSection {section['section_id']} : "
            f"{section['title']}"
        )
        print(
            f"Durée : {section['start']:.2f}s - "
            f"{section['end']:.2f}s"
        )
        print(f"Segments : {section['num_segments']}")


if __name__ == "__main__":
    for video_name in VIDEO_BOUNDARIES:
        video_folder = TRANSCRIPTS_DIR / video_name
        detect_sections(video_folder)
