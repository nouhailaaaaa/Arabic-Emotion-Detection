
import pandas as pd

from src.features.tfidf_features import create_tfidf_features
from src.models.prepare_labels import EMOTION_COLUMNS
from src.models.train_logistic_regression import train_logistic_regression

from sklearn.metrics import (
    f1_score,
    precision_score,
    recall_score,
    hamming_loss
)

# 1. Charger les données
train = pd.read_csv("data/processed/train_processed.csv")
dev = pd.read_csv("data/processed/dev_processed.csv")

# 2. Transformer les textes avec TF-IDF
X_train, X_dev, _, vectorizer = create_tfidf_features(
    train["Processed_Tweet"],
    dev["Processed_Tweet"],
    dev["Processed_Tweet"]
)

# 3. Préparer les labels
y_train = train[EMOTION_COLUMNS]
y_dev = dev[EMOTION_COLUMNS]

# 4. Tester différentes valeurs de C
C_values = [0.1, 1, 5, 10]

results = []

for C in C_values:

    print(f"\nEntraînement avec C = {C}...")

    model = train_logistic_regression(
        X_train,
        y_train,
        C=C
    )

    y_pred = model.predict(X_dev)

    results.append({
        "C": C,
        "F1 Micro": f1_score(y_dev, y_pred, average="micro", zero_division=0),
        "F1 Macro": f1_score(y_dev, y_pred, average="macro", zero_division=0),
        "Precision": precision_score(y_dev, y_pred, average="micro", zero_division=0),
        "Recall": recall_score(y_dev, y_pred, average="micro", zero_division=0),
        "Hamming Loss": hamming_loss(y_dev, y_pred)
    })

# 5. Afficher les résultats
results_df = pd.DataFrame(results)

print("\n========== COMPARAISON DES VALEURS DE C ==========")
print(results_df.to_string(index=False))
