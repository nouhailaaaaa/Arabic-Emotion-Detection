
import numpy as np
import pandas as pd

from sklearn.model_selection import KFold
from sklearn.metrics import (
    f1_score,
    precision_recall_curve
)

from src.features.tfidf_features import create_tfidf_features
from src.models.prepare_labels import EMOTION_COLUMNS
from src.models.train_logistic_regression import train_logistic_regression
from src.models.evaluate_model import evaluate_model


# 1. Charger les données
train = pd.read_csv("data/processed/train_processed.csv")
dev = pd.read_csv("data/processed/dev_processed.csv")

X = train["Processed_Tweet"]
y = train[EMOTION_COLUMNS]

X_dev = dev["Processed_Tweet"]
y_dev = dev[EMOTION_COLUMNS]


# 2. Générer les prédictions hors échantillon
print("Validation croisée à 5 folds...")

kf = KFold(n_splits=5, shuffle=True, random_state=42)

oof_probabilities = np.zeros((len(train), len(EMOTION_COLUMNS)))

for fold, (train_idx, val_idx) in enumerate(kf.split(X), start=1):

    print(f"\nFold {fold}/5")

    X_fold_train = X.iloc[train_idx]
    X_fold_val = X.iloc[val_idx]

    y_fold_train = y.iloc[train_idx]

    X_fold_train_tfidf, X_fold_val_tfidf, _, vectorizer = (
        create_tfidf_features(
            X_fold_train,
            X_fold_val,
            X_fold_val
        )
    )

    model = train_logistic_regression(
        X_fold_train_tfidf,
        y_fold_train,
        C=5.0
    )

    oof_probabilities[val_idx] = model.predict_proba(
        X_fold_val_tfidf
    )

print("\nPrédictions hors échantillon terminées !")


# 3. Trouver un seuil pour chaque émotion
thresholds = []

print("\n========== SEUILS OPTIMAUX ==========")

for i, emotion in enumerate(EMOTION_COLUMNS):

    precision, recall, candidate_thresholds = (
        precision_recall_curve(
            y.iloc[:, i],
            oof_probabilities[:, i]
        )
    )

    f1_values = (
        2 * precision[:-1] * recall[:-1]
        / (precision[:-1] + recall[:-1] + 1e-10)
    )

    best_index = np.argmax(f1_values)
    best_threshold = candidate_thresholds[best_index]

    thresholds.append(best_threshold)

    print(
        f"{emotion:15s} "
        f"Seuil = {best_threshold:.3f} | "
        f"F1 = {f1_values[best_index]:.3f}"
    )


# 4. Entraîner le modèle final sur tout Train
print("\nEntraînement du modèle final...")

X_train_tfidf, X_dev_tfidf, _, vectorizer = (
    create_tfidf_features(
        X,
        X_dev,
        X_dev
    )
)

final_model = train_logistic_regression(
    X_train_tfidf,
    y,
    C=5.0
)

# 5. Prédictions sur Dev
probabilities = final_model.predict_proba(X_dev_tfidf)

# Seuil classique : 0.5
predictions_default = (probabilities >= 0.5).astype(int)

# Seuil optimisé pour chaque émotion
predictions_tuned = (
    probabilities >= np.array(thresholds)
).astype(int)


# 6. Comparaison des résultats
print("\n========== SEUIL CLASSIQUE (0.5) ==========")

evaluate_model(
    y_dev,
    predictions_default,
    EMOTION_COLUMNS
)

print("\n========== SEUILS OPTIMISÉS ==========")

evaluate_model(
    y_dev,
    predictions_tuned,
    EMOTION_COLUMNS
)
