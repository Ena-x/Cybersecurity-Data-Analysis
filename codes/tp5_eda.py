
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

from pathlib import Path
from sklearn.model_selection import train_test_split
from sklearn.feature_selection import mutual_info_classif

# Dossier contenant ce script
BASE_DIR = Path(__file__).resolve().parent

# Fichier Parquet dans le même dossier
file_path = BASE_DIR / "flows_clean.parquet"

print("Chemin du fichier :", file_path)
print("Fichier existe :", file_path.exists())

# Chargement
df = pd.read_parquet(file_path)

print("\nPremières lignes :")
print(df.head())

print("\nDimensions :")
print(df.shape)

print("\nInformations :")
df.info()



# ==========================================
# EXERCICE 1 - PARTIE 1
# Déséquilibre des classes
# ==========================================

print("\n========== 1. DÉSÉQUILIBRE DES CLASSES ==========")

# Effectifs de chaque classe
label_counts = df["label"].value_counts()

print("\nEffectifs par classe :")
print(label_counts)

# Proportions en pourcentage
label_percentages = df["label"].value_counts(normalize=True) * 100

print("\nProportions en pourcentage :")
print(label_percentages.round(4))

# Précision du classifieur naïf
naive_accuracy = label_counts.max() / len(df) * 100

print("\nPrécision du classifieur naïf :")
print(f"{naive_accuracy:.4f} %")

print("\nClasse majoritaire :")
print(label_counts.idxmax())

# ==========================================
# EXERCICE 1 - PARTIE 2
# Quantiles, IQR et moyenne
# ==========================================

print("\n========== 2. QUANTILES ET DISPERSION ==========")

# Variables étudiées
columns = ["bytes_sent", "duration_ms", "flow_rate"]

# Quantiles demandés
quantiles = [0.50, 0.90, 0.95, 0.99, 0.999]

# Calcul des quantiles en un seul appel
quantile_results = df[columns].quantile(quantiles)

print("\nQuantiles :")
print(quantile_results)

# Calcul de Q1 et Q3
q1 = df[columns].quantile(0.25)
q3 = df[columns].quantile(0.75)

# Calcul de l'IQR
iqr = q3 - q1

# Calcul des moyennes
means = df[columns].mean()

# Tableau récapitulatif
summary = pd.DataFrame({
    "Mean": means,
    "Median (P50)": df[columns].median(),
    "Q1": q1,
    "Q3": q3,
    "IQR": iqr
})

print("\nTableau récapitulatif :")
print(summary)

# ==========================================
# EXERCICE 1 - PARTIE 3
# Asymétrie et aplatissement
# ==========================================

print("\n========== 3. SKEWNESS ET KURTOSIS ==========")

# Variables étudiées
skew_kurt_columns = ["bytes_sent", "duration_ms"]

# Calcul des indicateurs
skewness = df[skew_kurt_columns].skew()
kurtosis = df[skew_kurt_columns].kurt()

# Tableau récapitulatif
distribution_stats = pd.DataFrame({
    "Skewness": skewness,
    "Kurtosis": kurtosis
})

print("\nAsymétrie et aplatissement :")
print(distribution_stats)

# ==========================================
# EXERCICE 1 - PARTIE 4
# Ports fréquents et ports rares
# ==========================================

print("\n========== 4. ANALYSE DES PORTS ==========")

# Nombre total de flux
total_flows = len(df)

# Effectifs par port
port_counts = df["dst_port"].value_counts()

# Proportion de chaque port en pourcentage
port_percentages = (port_counts / total_flows) * 100

# Top 10 des ports
top_10_ports = pd.DataFrame({
    "Count": port_counts.head(10),
    "Percentage": port_percentages.head(10)
})

# Part cumulée
top_10_ports["Cumulative_Percentage"] = (
    top_10_ports["Percentage"].cumsum()
)

print("\nTop 10 des ports les plus fréquents :")
print(top_10_ports)

# Ports rares : moins de 0,1 % du trafic
rare_ports = port_percentages[port_percentages < 0.1]

print("\nNombre de ports rares :")
print(len(rare_ports))

print("\nNombre de ports rares :", len(rare_ports))

print("\nAperçu des 20 ports les plus rares :")
print(rare_ports.sort_values().head(20))

# Observations appartenant aux ports rares
rare_flows = df[df["dst_port"].isin(rare_ports.index)]

# Répartition des labels sur les ports rares
rare_labels = rare_flows["label"].value_counts()

print("\nLabels présents sur les ports rares :")
print(rare_labels)

print("\nProportions des labels sur les ports rares :")
print(
    rare_flows["label"]
    .value_counts(normalize=True)
    .mul(100)
    .round(4)
)
