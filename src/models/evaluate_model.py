
from sklearn.metrics import (
    classification_report,
    f1_score,
    precision_score,
    recall_score,
    hamming_loss
)


def evaluate_model(y_true, y_pred, emotion_names):

    print("\n========== ÉVALUATION DU MODÈLE ==========")

    print("\nF1-score Micro :")
    print(f1_score(y_true, y_pred, average="micro", zero_division=0))

    print("\nF1-score Macro :")
    print(f1_score(y_true, y_pred, average="macro", zero_division=0))

    print("\nPrecision Micro :")
    print(precision_score(y_true, y_pred, average="micro", zero_division=0))

    print("\nRecall Micro :")
    print(recall_score(y_true, y_pred, average="micro", zero_division=0))

    print("\nHamming Loss :")
    print(hamming_loss(y_true, y_pred))

    print("\nRapport détaillé par émotion :")
    print(classification_report(
        y_true,
        y_pred,
        target_names=emotion_names,
        zero_division=0
    ))
