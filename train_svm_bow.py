
import pandas as pd

from src.features.bow_features import create_bow_features
from src.models.prepare_labels import prepare_labels, EMOTION_COLUMNS
from src.models.evaluate_model import evaluate_model

from sklearn.multiclass import OneVsRestClassifier
from sklearn.svm import LinearSVC

# 1. Charger les datasets
train = pd.read_csv("data/processed/train_processed.csv")
dev = pd.read_csv("data/processed/dev_processed.csv")
test = pd.read_csv("data/processed/test_processed.csv")

# 2. Préparer les textes avec BoW
X_train, X_dev, X_test, vectorizer = create_bow_features(
    train["Processed_Tweet"],
    dev["Processed_Tweet"],
    test["Processed_Tweet"]
)

# 3. Préparer les labels
y_train, y_dev, y_test = prepare_labels(train, dev, test)

# 4. Construire et entraîner SVM
print("Entraînement de SVM avec BoW...")

model = OneVsRestClassifier(
    LinearSVC(
        class_weight="balanced",
        random_state=42,
        max_iter=5000
    )
)

model.fit(X_train, y_train)

print("\nEntraînement terminé !")

# 5. Prédictions sur Dev
y_pred = model.predict(X_dev)

# 6. Évaluation
evaluate_model(y_dev, y_pred, EMOTION_COLUMNS)
