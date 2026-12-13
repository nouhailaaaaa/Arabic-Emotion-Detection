
import pandas as pd
from src.features.tfidf_features import create_tfidf_features

# Charger les trois datasets prétraités
train = pd.read_csv("data/processed/train_processed.csv")
dev = pd.read_csv("data/processed/dev_processed.csv")
test = pd.read_csv("data/processed/test_processed.csv")

# Récupérer les tweets prétraités
X_train = train["Processed_Tweet"]
X_dev = dev["Processed_Tweet"]
X_test = test["Processed_Tweet"]

# Appliquer TF-IDF
X_train_tfidf, X_dev_tfidf, X_test_tfidf, vectorizer = create_tfidf_features(
    X_train, X_dev, X_test
)

# Afficher les résultats
print("Dimensions TF-IDF :")
print("Train :", X_train_tfidf.shape)
print("Dev   :", X_dev_tfidf.shape)
print("Test  :", X_test_tfidf.shape)

print("\nNombre de caractéristiques :", len(vectorizer.get_feature_names_out()))

print("\nQuelques caractéristiques :")
print(vectorizer.get_feature_names_out()[:20])

print("\nExemple de tweet transformé :")
print(X_train_tfidf[0].toarray())

# Vérification de la représentation TF-IDF
print("\nNombre de valeurs non nulles dans le premier tweet :")
print(X_train_tfidf[0].nnz)

print("\nSomme des poids TF-IDF du premier tweet :")
print(X_train_tfidf[0].sum())

print("\nQuelques tokens contenant des emojis :")
emoji_features = [
    word for word in vectorizer.get_feature_names_out()
    if any(ord(char) > 10000 for char in word)
]
print(emoji_features[:20])