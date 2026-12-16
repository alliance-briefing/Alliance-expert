#!/usr/bin/env python3
"""Qwen4 comme classifieur de la compréhension (bras B du protocole A/B du 16/12).

Autonome (bibliothèque standard seulement). Pour chaque carte d'une série JSONL
(lignes {"task_id", "card", "context"?}, format de packages/analyse/scoring/annotations/series),
demande à Qwen4 l'action, l'urgence et l'alerte, avec le guide d'annotation en consigne,
et écrit une ligne de prédiction par carte, avec les probabilités de chaque action
(lues sur les logprobs du premier jeton : comparables à P(action) de N).

    python3 qwen_classer.py SERIE.jsonl --sortie preds.jsonl --etiquettes 7
    python3 qwen_classer.py SERIE.jsonl --sortie preds.jsonl --etiquettes 3 --limite 5

Le serveur se joint par le tunnel ssh (voir le mail) : http://127.0.0.1:8092/v1.

Reçu de David le 16/12 (sha256 5008986806…, `qwen4_ab.QWEN_CLASSER_SHA256`) ; seulement mis
en forme pour ruff dans le dépôt, logique et consigne inchangées (`qwen4_ab.CONSIGNE_SHA256`).
"""

from __future__ import annotations

import argparse
import json
import math
import os
import sys
import time
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

ACTIONS = ("repondre", "faire", "decider", "preparer", "relire", "informer", "rien")
URGENCES = {"U": "urgent", "N": "normal", "S": "sans_urgence"}
SOURCES = {"mail": "mail", "calendar": "réunion", "task": "tâche", "file": "fichier"}
DEMANDES = ACTIONS[:5]  # tout sauf informer et rien

# Jeu d'étiquettes de l'action : symbole répondu → libellé. 7 = la grille du guide.
JEUX = {
    "7": {str(i + 1): a for i, a in enumerate(ACTIONS)},
    "3": {"D": "demande", "I": "informer", "R": "rien"},
    "2": {"O": "demande", "N": "pas_demande"},
}
CONSIGNE = {
    "7": "le chiffre de l'action principale (1 Répondre, 2 Faire, 3 Décider, 4 Préparer, 5 Relire, "
    "6 S'informer, 7 Rien)",
    "3": "D si une action est attendue du manager (Répondre, Faire, Décider, Préparer ou Relire), "
    "I s'il doit seulement s'informer, R s'il n'y a rien à faire",
    "2": "O si une action est attendue du manager (Répondre, Faire, Décider, Préparer ou Relire), "
    "N sinon (S'informer ou Rien)",
}


def card_text(c: dict) -> str:
    """La carte telle que l'annotateur la lit (même ordre que comprendre.card_text)."""
    lines = [f"{SOURCES.get(c['source'], c['source'])} : {c['title']}", c.get("when", "")]
    lines += [f"{label} : {value}" for label, value in c.get("fields", [])]
    return "\n".join([*lines, c.get("text", "")]).strip()


def guide_text(path: Path) -> str:
    """Le guide d'annotation jusqu'aux paires (sections 1 à 3, règles, exemples limites)."""
    text = path.read_text(encoding="utf-8")
    cut = text.find("## 4. Paires")
    return text[:cut].strip() if cut > 0 else text.strip()


def system_prompt(guide: str, jeu: str) -> str:
    return (
        "Tu annotes des éléments du brief quotidien d'un manager, en suivant EXACTEMENT ce guide.\n\n"
        f"{guide}\n\n"
        "## Format de réponse\n"
        f"Réponds par trois symboles séparés par une espace, rien d'autre : {CONSIGNE[jeu]} ; "
        "puis U, N ou S pour l'urgence ; puis A si c'est une alerte, sinon -."
    )


def grammar(jeu: str) -> str:
    symbols = "".join(JEUX[jeu])
    return f'root ::= [{symbols}] " " [UNS] " " [A-]'


def probs_first_token(choice: dict, jeu: str) -> dict[str, float] | None:
    """P(symbole) renormalisée sur les symboles du jeu, au premier jeton répondu."""
    content = ((choice.get("logprobs") or {}).get("content")) or []
    if not content:
        return None
    top = {t["token"].strip(): t["logprob"] for t in content[0].get("top_logprobs", [])}
    raw = {s: math.exp(top[s]) if s in top else 1e-6 for s in JEUX[jeu]}
    total = sum(raw.values())
    return {JEUX[jeu][s]: round(p / total, 6) for s, p in raw.items()}


def classify(row: dict, args: argparse.Namespace, system: str) -> dict:
    user = (row.get("context", "") + "\n\n" + card_text(row["card"])).strip()
    body = {
        "model": "qwen4",
        "messages": [{"role": "system", "content": system}, {"role": "user", "content": user}],
        "temperature": 0,
        "max_tokens": 8,
        "logprobs": True,
        "top_logprobs": 20,
        "grammar": grammar(args.etiquettes),
        "chat_template_kwargs": {"enable_thinking": False},
    }
    req = urllib.request.Request(
        args.url.rstrip("/") + "/chat/completions",
        data=json.dumps(body).encode(),
        headers={"Content-Type": "application/json", "Authorization": f"Bearer {args.cle}"},
    )
    start = time.time()
    for attempt in range(3):
        try:
            with urllib.request.urlopen(req, timeout=300) as r:
                out = json.load(r)
            break
        except Exception as e:  # noqa: BLE001 serveur occupé ou tunnel coupé : on réessaie deux fois
            if attempt == 2:
                return {"task_id": row["task_id"], "erreur": str(e)}
            time.sleep(5)
    choice = out["choices"][0]
    answer = choice["message"]["content"].strip().split()
    symbol, urg, alert = (answer + ["?", "?", "?"])[:3]
    return {
        "task_id": row["task_id"],
        "bras": f"B{args.etiquettes}",
        "action": JEUX[args.etiquettes].get(symbol, "?"),
        "p_action": probs_first_token(choice, args.etiquettes),
        "urgence": URGENCES.get(urg, "?"),
        "alerte": "oui" if alert == "A" else "non",
        "brut": choice["message"]["content"],
        "latence_s": round(time.time() - start, 3),
        "jetons_prompt": out.get("usage", {}).get("prompt_tokens"),
    }


def main() -> int:
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("serie", type=Path, help="JSONL de cartes : {task_id, card, context?}")
    p.add_argument("--sortie", type=Path, required=True)
    p.add_argument("--etiquettes", choices=sorted(JEUX), default="7")
    p.add_argument(
        "--guide",
        type=Path,
        default=Path("packages/analyse/scoring/annotations/guide-annotation.md"),
    )
    p.add_argument("--url", default=os.environ.get("QWEN_URL", "http://127.0.0.1:8092/v1"))
    p.add_argument("--cle", default=os.environ.get("QWEN_CLE", ""))
    p.add_argument("--parallele", type=int, default=8, help="requêtes simultanées (8 places)")
    p.add_argument("--limite", type=int, default=0, help="n premières cartes seulement (essai)")
    args = p.parse_args()
    if not args.cle:
        sys.exit("clé absente : --cle ou QWEN_CLE")
    rows = [json.loads(l) for l in args.serie.read_text(encoding="utf-8").splitlines() if l.strip()]
    rows = [r for r in rows if "card" in r][: args.limite or None]
    system = system_prompt(guide_text(args.guide), args.etiquettes)
    start = time.time()
    with ThreadPoolExecutor(args.parallele) as pool:
        preds = list(pool.map(lambda r: classify(r, args, system), rows))
    with args.sortie.open("w", encoding="utf-8") as f:
        for pr in preds:
            f.write(json.dumps(pr, ensure_ascii=False) + "\n")
    errs = sum("erreur" in pr for pr in preds)
    lat = sorted(pr["latence_s"] for pr in preds if "latence_s" in pr)
    p50 = lat[len(lat) // 2] if lat else None
    print(
        f"{len(preds)} cartes, {errs} erreurs, {time.time() - start:.1f} s, latence médiane {p50} s → {args.sortie}"
    )
    return 1 if errs else 0


if __name__ == "__main__":
    raise SystemExit(main())
