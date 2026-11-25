"""Extrait le fichier train.csv du dataset PIAF archive."""
import zipfile
from pathlib import Path

ZIP_PATH = Path(r"C:\Users\Lenovo\Downloads\archive.zip")
OUTPUT_DIR = Path(__file__).parent / "data"

print(f"Extraction de {ZIP_PATH}...")

if not ZIP_PATH.exists():
    print(f"Erreur: fichier introuvable {ZIP_PATH}")
    print("\nVeuillez extraire manuellement:")
    print("1. Ouvrir l'archive C:/Users/Lenovo/Downloads/archive.zip")
    print("2. Extraire train.csv dans le dossier data/")
else:
    with zipfile.ZipFile(ZIP_PATH, 'r') as z:
        print("\nFichiers dans l'archive:")
        for info in z.infolist():
            print(f"  {info.filename} ({info.file_size} bytes)")

        # Chercher train.csv
        train_csv = None
        for info in z.infolist():
            if 'train.csv' in info.filename.lower():
                train_csv = info
                break

        if not train_csv:
            print("\nAucun fichier train.csv trouve dans l'archive.")
            print("Nom du fichier dans l'archive:", [info.filename for info in z.infolist()])
        else:
            # Extraire
            OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
            chemin_dest = OUTPUT_DIR / "train.csv"
            with z.open(train_csv) as src, chemin_dest.open('wb') as dst:
                dst.write(src.read())

            print(f"\ntrain.csv extrait vers: {chemin_dest}")
            print(f"Taille: {chemin_dest.stat().st_size} bytes")
