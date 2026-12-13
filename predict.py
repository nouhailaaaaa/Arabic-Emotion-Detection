
import torch
import numpy as np

from transformers import AutoTokenizer, AutoModelForSequenceClassification
from arabert.preprocess import ArabertPreprocessor

# Chemin du modèle sauvegardé
MODEL_PATH = "nouhailaaa-N/arabic-emotion-arabert"

# Les 11 émotions
EMOTIONS = [
    "anger",
    "anticipation",
    "disgust",
    "fear",
    "joy",
    "love",
    "optimism",
    "pessimism",
    "sadness",
    "surprise",
    "trust"
]

# Seuils optimisés sur les données de validation
THRESHOLDS = np.array([
    0.30, 0.13, 0.20, 0.39, 0.33,
    0.45, 0.33, 0.28, 0.22, 0.05, 0.11
])

# Charger le tokenizer
tokenizer = AutoTokenizer.from_pretrained(MODEL_PATH)

# Prétraitement arabe
arabert_prep = ArabertPreprocessor(
    model_name="aubmindlab/bert-base-arabertv02-twitter"
)

# Déterminer le matériel disponible
device = torch.device("cpu")

# Charger le modèle
model = AutoModelForSequenceClassification.from_pretrained(
    MODEL_PATH
)

model.to(device)
model.eval()


def predict_emotions(text, optimized=True):

    # Prétraiter le texte
    processed_text = arabert_prep.preprocess(text)

    # Tokeniser
    inputs = tokenizer(
        processed_text,
        return_tensors="pt",
        truncation=True,
        padding="max_length",
        max_length=64
    )

    inputs = {
        key: value.to(device)
        for key, value in inputs.items()
    }

    # Prédiction
    with torch.no_grad():
        outputs = model(**inputs)

    # Calculer les probabilités
    probabilities = torch.sigmoid(
        outputs.logits
    ).cpu().numpy()[0]

    # Choisir les seuils
    thresholds = THRESHOLDS if optimized else np.full(11, 0.5)

    # Détecter les émotions
    predictions = probabilities >= thresholds

    results = []

    for i, emotion in enumerate(EMOTIONS):
        results.append({
            "emotion": emotion,
            "probability": float(probabilities[i]),
            "detected": bool(predictions[i])
        })

    return results
