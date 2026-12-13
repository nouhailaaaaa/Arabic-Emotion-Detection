
import pandas as pd
from src.features.bow_features import create_bow_features

# Charger les datasets prétraités
train = pd.read_csv("data/processed/train_processed.csv")
dev = pd.read_csv("data/processed/dev_processed.csv")
test = pd.read_csv("data/processed/test_processed.csv")

# Récupérer les tweets prétraités
X_train = train["Processed_Tweet"]
X_dev = dev["Processed_Tweet"]
X_test = test["Processed_Tweet"]

# Appliquer Bag of Words
X_train_bow, X_dev_bow, X_test_bow, vectorizer = create_bow_features(
    X_train, X_dev, X_test
)

# Afficher les dimensions
print("Dimensions BoW :")
print("Train :", X_train_bow.shape)
print("Dev   :", X_dev_bow.shape)
print("Test  :", X_test_bow.shape)

print("\nNombre de caractéristiques :", len(vectorizer.get_feature_names_out()))

print("\nQuelques caractéristiques :")
print(vectorizer.get_feature_names_out()[:20])

print("\nNombre de mots présents dans le premier tweet :")
print(X_train_bow[0].nnz)

print("\nSomme des occurrences dans le premier tweet :")
print(X_train_bow[0].sum())
