
import pandas as pd
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent.parent
DATA_DIR = BASE_DIR / "data" / "raw" 


csv_files = list(DATA_DIR.glob("*.csv"))

print("Nombre de fichiers CSV :", len(csv_files))

for file in csv_files:
    print("\nFichier :", file.name)

    df = pd.read_csv(file, nrows=5, encoding="utf-8")

    print("Dimensions :", df.shape)
    print("Colonnes :")
    print(df.columns.tolist())

    print("\nPremières lignes :")
    print(df.head(2))
    
    break
