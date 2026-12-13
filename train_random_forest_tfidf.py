
import pandas as pd

from sklearn.ensemble import RandomForestClassifier
from sklearn.multiclass import OneVsRestClassifier

from src.features.tfidf_features import create_tfidf_features
from src.models.prepare_labels import EMOTION_COLUMNS
from src.models.evaluate_model import evaluate_model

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

# 4. Construire Random Forest
print("Entraînement de Random Forest avec TF-IDF...")

model = OneVsRestClassifier(
    RandomForestClassifier(
        n_estimators=200,
        max_depth=None,
        class_weight="balanced",
        random_state=42,
        n_jobs=-1
    )
)

# 5. Entraîner le modèle
model.fit(X_train, y_train)

print("\nEntraînement terminé !")

# 6. Prédictions
y_pred = model.predict(X_dev)

# 7. Évaluation
evaluate_model(y_dev, y_pred, EMOTION_COLUMNS)
