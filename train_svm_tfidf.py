
import pandas as pd

from sklearn.multiclass import OneVsRestClassifier
from sklearn.svm import LinearSVC

from src.features.tfidf_features import create_tfidf_features
from src.models.prepare_labels import prepare_labels, EMOTION_COLUMNS
from src.models.evaluate_model import evaluate_model

# 1. Charger les données
train = pd.read_csv("data/processed/train_processed.csv")
dev = pd.read_csv("data/processed/dev_processed.csv")
test = pd.read_csv("data/processed/test_processed.csv")

# 2. Créer les caractéristiques TF-IDF
X_train, X_dev, X_test, vectorizer = create_tfidf_features(
    train["Processed_Tweet"],
    dev["Processed_Tweet"],
    test["Processed_Tweet"]
)

# 3. Préparer les labels
y_train, y_dev, y_test = prepare_labels(train, dev, test)

# 4. Créer le modèle SVM
model = OneVsRestClassifier(
    LinearSVC(
        C=1.0,
        class_weight="balanced",
        max_iter=5000,
        random_state=42
    )
)

# 5. Entraîner le modèle
print("Entraînement de SVM avec TF-IDF...")

model.fit(X_train, y_train)

print("\nEntraînement terminé !")

# 6. Prédire sur Dev
y_pred = model.predict(X_dev)

# 7. Évaluer le modèle
evaluate_model(y_dev, y_pred, EMOTION_COLUMNS)
