"""Interface en ligne de commande du paquet rag-agent."""
from __future__ import annotations

import argparse

from src.generate import repondre


def main() -> int:
    parser = argparse.ArgumentParser(prog="rag-agent")
    parser.add_argument("question", nargs="+", help="Question documentaire")
    parser.add_argument("--k", type=int, default=4)
    args = parser.parse_args()

    result = repondre(" ".join(args.question), k=args.k)
    print(result["reponse"])
    return 0
