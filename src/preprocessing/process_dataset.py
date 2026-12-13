
import pandas as pd
from pathlib import Path

from src.preprocessing.arabic_preprocessing import full_preprocessing


# Chemins des données
DATA_DIR = Path("data/raw/SemEval2018-Task1-all-data/Arabic/E-c")
OUTPUT_DIR = Path("data/processed")

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)


# Colonnes du dataset
columns = [
    "ID", "Tweet", "anger", "anticipation", "disgust",
    "fear", "joy", "love", "optimism", "pessimism",
    "sadness", "surprise", "trust"
]


# Fichiers à traiter
datasets = {
    "train": "2018-E-c-Ar-train.txt",
    "dev": "2018-E-c-Ar-dev.txt",
    "test": "2018-E-c-Ar-test-gold.txt"
}


for name, filename in datasets.items():

    print(f"\nTraitement de {name}...")

    # Charger le dataset
    file_path = DATA_DIR / filename
    df = pd.read_csv(
        file_path,
        sep="\t",
        names=columns,
        skiprows=1
    )

    # Prétraiter les tweets
    df["Processed_Tweet"] = df["Tweet"].apply(full_preprocessing)

    # Sauvegarder les résultats
    output_path = OUTPUT_DIR / f"{name}_processed.csv"
    df.to_csv(output_path, index=False, encoding="utf-8-sig")

    # Afficher les informations
    print("Nombre de tweets :", len(df))
    print("Dimensions :", df.shape)
    print("Valeurs manquantes :", df.isnull().sum().sum())
    print("Fichier sauvegardé :", output_path)

print("\nPrétraitement terminé !")
