
import pandas as pd

from sklearn.multiclass import OneVsRestClassifier
from xgboost import XGBClassifier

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

# 4. Construire le modèle XGBoost
print("Entraînement de XGBoost avec TF-IDF...")

model = OneVsRestClassifier(
    XGBClassifier(
        n_estimators=100,
        max_depth=5,
        learning_rate=0.1,
        objective="binary:logistic",
        eval_metric="logloss",
        random_state=42,
        n_jobs=2
    )
)

# 5. Entraîner le modèle
model.fit(X_train, y_train)

print("\nEntraînement terminé !")

# 6. Effectuer les prédictions
y_pred = model.predict(X_dev)

# 7. Évaluer le modèle
evaluate_model(y_dev, y_pred, EMOTION_COLUMNS)
