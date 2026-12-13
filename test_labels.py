
import pandas as pd
from src.models.prepare_labels import prepare_labels, EMOTION_COLUMNS

# Charger les datasets
train = pd.read_csv("data/processed/train_processed.csv")
dev = pd.read_csv("data/processed/dev_processed.csv")
test = pd.read_csv("data/processed/test_processed.csv")

# Préparer les labels
y_train, y_dev, y_test = prepare_labels(train, dev, test)

# Vérifier les dimensions
print("Dimensions des labels :")
print("Train :", y_train.shape)
print("Dev   :", y_dev.shape)
print("Test  :", y_test.shape)

# Vérifier les 11 émotions
print("\nÉmotions :", EMOTION_COLUMNS)

# Vérifier les valeurs
print("\nValeurs possibles :", sorted(y_train.values.flatten().tolist()))
print("\nNombre de labels positifs par émotion :")
print(y_train.sum())

# Vérifier le nombre d'émotions par tweet
print("\nNombre d'émotions par tweet :")
print(y_train.sum(axis=1).value_counts().sort_index())
