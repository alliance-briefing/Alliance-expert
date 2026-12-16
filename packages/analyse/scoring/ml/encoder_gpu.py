"""Encoder des textes sur le serveur GPU de l'école (09/12), sans le reste du dépôt.

Autonome : numpy, torch et sentence-transformers seulement, pour tourner dans un simple
`python3 -m venv` sur le serveur. Lit `textes.jsonl` (une ligne {"t": texte} par texte, produit
en local par `tete_multi_domaine --exporter-textes`), écrit un `.npz` par modèle (textes,
vecteurs normés en float32) et `temps.json`. Aucune étiquette ni aucun identifiant ne part sur
le serveur : seulement des textes du simulateur, du jeu de développement (synthétiques) et de
Parakweet (public).

    python3 encoder_gpu.py textes.jsonl sortie                 # les trois modèles, sur GPU
    python3 encoder_gpu.py textes.jsonl sortie --essai 50      # 50 textes, sur processeur
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np

# nom court → (modèle Hugging Face, préfixe attendu par le modèle, longueur max en jetons)
MODELS = {
    "minilm": ("sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2", "", 128),
    "e5": ("intfloat/multilingual-e5-large", "query: ", 512),
    "bge": ("BAAI/bge-m3", "", 512),
}


def read_texts(path: Path) -> list[str]:
    with path.open(encoding="utf-8") as f:
        return [json.loads(line)["t"] for line in f if line.strip()]


def encode(name: str, texts: list[str], device: str, batch: int) -> np.ndarray:
    from sentence_transformers import SentenceTransformer

    model_id, prefix, max_tokens = MODELS[name]
    model = SentenceTransformer(model_id, device=device)
    model.max_seq_length = max_tokens
    if device == "cuda":
        model.half()
    vectors = model.encode(
        [prefix + t for t in texts],
        batch_size=batch,
        normalize_embeddings=True,
        convert_to_numpy=True,
        show_progress_bar=True,
    )
    return np.asarray(vectors, dtype=np.float32)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("textes", type=Path)
    parser.add_argument("sortie", type=Path)
    parser.add_argument("--modeles", default=",".join(MODELS))
    parser.add_argument("--essai", type=int, default=0, help="n premiers textes, sur processeur")
    parser.add_argument("--lot", type=int, default=64)
    args = parser.parse_args()

    import torch

    device = "cpu" if args.essai else "cuda"
    if device == "cuda" and not torch.cuda.is_available():
        raise SystemExit("pas de GPU visible : vérifier nvidia-smi et la version de torch")
    texts = read_texts(args.textes)
    if args.essai:
        texts = texts[: args.essai]
    args.sortie.mkdir(parents=True, exist_ok=True)
    times = {"textes": len(texts), "appareil": device, "torch": torch.__version__}
    for name in args.modeles.split(","):
        start = time.time()
        vectors = encode(name, texts, device, args.lot)
        times[name] = {"secondes": round(time.time() - start, 1), "dimension": vectors.shape[1]}
        np.savez(args.sortie / f"{name}.npz", texts=np.array(texts), vectors=vectors)
        print(f"{name} : {vectors.shape} en {times[name]['secondes']} s", flush=True)
        (args.sortie / "temps.json").write_text(json.dumps(times, indent=1), encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
