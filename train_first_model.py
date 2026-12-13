
import pandas as pd

from src.features.tfidf_features import create_tfidf_features
from src.models.prepare_labels import prepare_labels, EMOTION_COLUMNS
from src.models.train_logistic_regression import train_logistic_regression
from src.models.evaluate_model import evaluate_model

# 1. Charger les datasets
train = pd.read_csv("data/processed/train_processed.csv")
dev = pd.read_csv("data/processed/dev_processed.csv")
test = pd.read_csv("data/processed/test_processed.csv")

# 2. Préparer les textes avec TF-IDF
X_train, X_dev, X_test, vectorizer = create_tfidf_features(
    train["Processed_Tweet"],
    dev["Processed_Tweet"],
    test["Processed_Tweet"]
)

# 3. Préparer les labels
y_train, y_dev, y_test = prepare_labels(train, dev, test)

# 4. Entraîner le modèle
print("Entraînement de Logistic Regression avec TF-IDF...")

model = train_logistic_regression(X_train, y_train)

print("\nEntraînement terminé !")

# 5. Prédire les émotions sur Dev
y_pred = model.predict(X_dev)

print("\nDimensions des prédictions :", y_pred.shape)

# 6. Évaluer le modèle
evaluate_model(y_dev, y_pred, EMOTION_COLUMNS)
