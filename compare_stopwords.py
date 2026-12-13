
import pandas as pd

from src.preprocessing.arabic_preprocessing import preprocess_text
from src.features.tfidf_features import create_tfidf_features
from src.models.prepare_labels import EMOTION_COLUMNS
from src.models.train_logistic_regression import train_logistic_regression
from src.models.evaluate_model import evaluate_model
from sklearn.metrics import f1_score, precision_score, recall_score, hamming_loss


# 1. Charger les données originales
train = pd.read_csv(
    "data/raw/SemEval2018-Task1-all-data/Arabic/E-c/2018-E-c-Ar-train.txt",
    sep="\t"
)

dev = pd.read_csv(
    "data/raw/SemEval2018-Task1-all-data/Arabic/E-c/2018-E-c-Ar-dev.txt",
    sep="\t"
)

# 2. Prétraitement SANS suppression des stopwords
X_train = train["Tweet"].apply(preprocess_text)
X_dev = dev["Tweet"].apply(preprocess_text)

y_train = train[EMOTION_COLUMNS]
y_dev = dev[EMOTION_COLUMNS]

# 3. Extraction TF-IDF
X_train_tfidf, X_dev_tfidf, _, vectorizer = create_tfidf_features(
    X_train,
    X_dev,
    X_dev
)

print("Nombre de caractéristiques :", X_train_tfidf.shape[1])

# 4. Entraînement du modèle
model = train_logistic_regression(
    X_train_tfidf,
    y_train,
    C=5
)

# 5. Prédiction
y_pred = model.predict(X_dev_tfidf)

# 6. Évaluation
evaluate_model(y_dev, y_pred, EMOTION_COLUMNS)

print("\n========== RÉSULTATS SANS SUPPRESSION DES STOPWORDS ==========")

print("F1 Micro :", round(f1_score(y_dev, y_pred, average="micro") * 100, 2), "%")
print("F1 Macro :", round(f1_score(y_dev, y_pred, average="macro") * 100, 2), "%")
print("Precision Micro :", round(precision_score(y_dev, y_pred, average="micro") * 100, 2), "%")
print("Recall Micro :", round(recall_score(y_dev, y_pred, average="micro") * 100, 2), "%")
print("Hamming Loss :", round(hamming_loss(y_dev, y_pred) * 100, 2), "%")
