
import pandas as pd
import numpy as np
from pathlib import Path

# ==================================================
# 1. CONFIGURATION DES CHEMINS
# ==================================================

BASE_DIR = Path(__file__).resolve().parent
DATA_DIR = BASE_DIR.parent / "data" / "raw" 

OUTPUT_FILE = BASE_DIR / "flows_clean.parquet"

# ==================================================
# 2. IDENTIFIER LES FICHIERS CSV
# ==================================================

csv_files = sorted(DATA_DIR.glob("*.csv"))

print(f"Nombre de fichiers CSV : {len(csv_files)}")

if not csv_files:
    raise FileNotFoundError("Aucun fichier CSV trouvé !")

# ==================================================
# 3. SELECTIONNER LES COLONNES NECESSAIRES
# ==================================================

required_columns = {
    "Destination Port",
    "Flow Duration",
    "Total Length of Fwd Packets",
    "Flow Bytes/s",
    "Label"
}

dataframes = []

# ==================================================
# 4. CHARGER ET TRANSFORMER LES DONNEES
# ==================================================

for file in csv_files:

    print(f"\nChargement : {file.name}")

    df = pd.read_csv(
        file,
        usecols=lambda col: col.strip() in required_columns,
        encoding="utf-8-sig",
        skipinitialspace=True,
        low_memory=False
    )

    # Nettoyer les espaces dans les noms de colonnes
    df.columns = df.columns.str.strip()

    # Vérifier les colonnes nécessaires
    missing = required_columns - set(df.columns)

    if missing:
        raise ValueError(
            f"Colonnes manquantes dans {file.name} : {missing}"
        )

    # Renommer les colonnes
    df = df.rename(columns={
        "Destination Port": "dst_port",
        "Flow Duration": "duration_ms",
        "Total Length of Fwd Packets": "bytes_sent",
        "Flow Bytes/s": "flow_rate",
        "Label": "label"
    })

    df["label"] = df["label"].str.replace(
        "�", "-", regex=False
    )

    # Convertir les colonnes numériques
    numeric_columns = [
        "dst_port",
        "duration_ms",
        "bytes_sent",
        "flow_rate"
    ]

    for col in numeric_columns:
        df[col] = pd.to_numeric(df[col], errors="coerce")

    # Convertir la durée de microsecondes en millisecondes
    df["duration_ms"] = df["duration_ms"] / 1000

    # Nettoyer les labels
    df["label"] = df["label"].astype("string").str.strip()

    # Normaliser la classe normale
    df["label"] = df["label"].replace({
        "BENIGN": "Benign"

    })

    # Remplacer les valeurs infinies par NaN
    df[numeric_columns] = df[numeric_columns].replace(
        [np.inf, -np.inf],
        np.nan
    )

    # Supprimer les lignes incomplètes
    df = df.dropna(subset=numeric_columns + ["label"])

    # Vérifier la validité des ports
    df = df[
        df["dst_port"].between(0, 65535)
    ]

    # Convertir les ports en entiers
    df["dst_port"] = df["dst_port"].astype("int64")

    print("Nombre de lignes conservées :", len(df))

    dataframes.append(df)

# ==================================================
# 5. FUSIONNER LES FICHIERS
# ==================================================

print("\nFusion des fichiers...")

df_final = pd.concat(
    dataframes,
    ignore_index=True
)

# ==================================================
# 6. VERIFICATION DU DATASET
# ==================================================

print("\nDimensions finales :", df_final.shape)

print("\nColonnes :")
print(df_final.columns.tolist())

print("\nValeurs manquantes :")
print(df_final.isnull().sum())

print("\nRépartition des labels :")
print(df_final["label"].value_counts())

# ==================================================
# 7. EXPORTATION AU FORMAT PARQUET
# ==================================================

df_final.to_parquet(
    OUTPUT_FILE,
    index=False,
    compression="snappy"
)

print("\nDataset créé avec succès !")
print("Chemin :", OUTPUT_FILE)
print("Taille :", round(OUTPUT_FILE.stat().st_size / (1024**2), 2), "MB")
