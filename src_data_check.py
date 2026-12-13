
import pandas as pd

# Chemin du dataset d'entraînement
file_path = "data/raw/SemEval2018-Task1-all-data/Arabic/E-c/2018-E-c-Ar-train.txt"

# Noms des colonnes
columns = [
    "ID", "Tweet", "anger", "anticipation", "disgust",
    "fear", "joy", "love", "optimism", "pessimism",
    "sadness", "surprise", "trust"
]

# Chargement du fichier
df = pd.read_csv(
    file_path,
    sep="\t",
    names=columns,
    skiprows=1
)

# Informations générales
print("Dimensions :", df.shape)
print("\nPremières lignes :")
print(df.head())

print("\nValeurs manquantes :")
print(df.isnull().sum())

# Nombre d'annotations positives par émotion
emotions = columns[2:]

print("\nRépartition des émotions :")
print(df[emotions].sum().sort_values(ascending=False))


# Nombre d'émotions présentes dans chaque tweet
df["nb_emotions"] = df[emotions].sum(axis=1)

print("\nNombre d'émotions par tweet :")
print(df["nb_emotions"].value_counts().sort_index())

# Nombre de tweets neutres
neutral_count = (df["nb_emotions"] == 0).sum()

print("\nNombre de tweets neutres :", neutral_count)

# Nombre de tweets avec plusieurs émotions
multi_label_count = (df["nb_emotions"] > 1).sum()

print("Tweets avec plusieurs émotions :", multi_label_count)

# Nombre de tweets avec au moins une émotion
print(
    "Tweets avec au moins une émotion :",
    (df["nb_emotions"] > 0).sum()
)

print("\nExemples de tweets arabes :")

for i, tweet in enumerate(df["Tweet"].head(10), start=1):
    print(f"\nTweet {i} : {tweet}")