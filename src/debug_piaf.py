"""Script de debug pour voir ce que chercher() retourne sur PIAF."""
import csv
import re
import sys
from pathlib import Path

RACINE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(RACINE))

from src.query import chercher


def nettoyer_html(texte: str) -> str:
    """Retire le balisage HTML d'un titre."""
    nettoye = re.sub(r"<[^>]+>", " ", texte)
    nettoye = re.sub(r"\s+", " ", nettoye).strip()
    return nettoye


def main():
    # Lire les 5 premieres questions de train.csv
    with open(RACINE / "data" / "train.csv", encoding="utf-8", newline="") as f:
        reader = csv.DictReader(f)
        rows = [next(reader) for _ in range(5)]

    for row in rows:
        print("=" * 60)
        print(f"Question: {row['question']}")
        print(f"Titre brut: '{row['title']}'")
        print(f"Titre nettoye: '{nettoyer_html(row['title'])}'")
        print(f"Context: '{row['context'][:80]}...'")

        # Chercher
        passages = chercher(row["question"], k=5)
        print(f"\nPassages retournes: {len(passages)}")
        for i, p in enumerate(passages, 1):
            src_clean = p['source'].strip().lower()
            ref_clean = nettoyer_html(row['title']).strip().lower()
            match = src_clean == ref_clean
            print(f"\n  Passage {i}:")
            print(f"    source='{p['source']}'")
            print(f"    source_clean='{src_clean}'")
            print(f"    ref_clean='{ref_clean}'")
            print(f"    distance={p['distance']:.4f}")
            print(f"    Match titre: {match}")
            print(f"    Texte='{p['texte'][:100]}...'")

        # Aussi essayer avec k=10
        passages10 = chercher(row["question"], k=10)
        print(f"\nAvec k=10: {len(passages10)} passages")
        for i, p in enumerate(passages10, 1):
            src_clean = p['source'].strip().lower()
            ref_clean = nettoyer_html(row['title']).strip().lower()
            if src_clean == ref_clean:
                print(f"  >>> MATCH trouvé a la position {i}: {p['source']} (dist={p['distance']:.4f})")


if __name__ == "__main__":
    main()
