"""La compréhension de Qwen4 pour le brief, lue dans un cache de réponses calculées à l'avance.

Le serveur de Qwen n'est jamais appelé ici : une passe (`ml/qwen4_consignes.py`,
`ml/qwen4_ab.py`) a écrit une réponse par carte, et le brief relit la sienne. La clé est
l'empreinte de la carte (`qwen4_ab.card_key`) : une carte modifiée, même d'un mot, n'a plus de
réponse et retombe sur N (`learned.py`), jamais sur la réponse d'une autre carte.

Fichier du cache : `ALLIANCE_QWEN_CACHE`, sinon `DEFAULT_CACHE`. Une ligne JSON par réponse :
`task_id` (`int-` et 20 caractères de la clé), `action`, `p_action`, `urgence`, `alerte`. Les
lignes en erreur ou sans action connue sont ignorées ; la dernière réponse valide compte.

Le système retenu le 17/12 est la consigne V4 avec ses règles par source (`qwen4_final.regle`) :
un fichier, ou un mail écrit par le manager, a une action connue sans lire le texte. Elles
s'appliquent à la lecture, donc pareil à l'apprentissage de M8 et au brief.
"""

from __future__ import annotations

import json
import math
import os
from collections.abc import Sequence
from pathlib import Path

import numpy as np

CACHE_FILE_ENV = "ALLIANCE_QWEN_CACHE"
# Poids et échelle de la fiche de priorité réappris sur les réponses de Qwen, au format de
# ceux de N (`prioriser_modele.json`, `prioriser_echelle.json`).
MODEL_PATH = Path(__file__).parent / "ml" / "prioriser_qwen_modele.json"
SCALE_PATH = Path(__file__).parent / "ml" / "prioriser_qwen_echelle.json"
DEFAULT_CACHE = Path.home() / ".cache/alliance-briefing/qwen4/consigne_v4_integration_b7.jsonl"
NAME = "Qwen4-35B-A3B"


def cache_file() -> Path:
    """Le fichier de réponses choisi (réglable : une meilleure consigne, au même format)."""
    return Path(os.environ.get(CACHE_FILE_ENV) or DEFAULT_CACHE).expanduser()


class QwenAnswers:
    """Les réponses de Qwen par carte. Lève une erreur si le fichier manque ou n'a aucune
    réponse valide : l'appelant se replie alors sur N."""

    def __init__(self, path: Path | None = None) -> None:
        from packages.analyse.scoring.ml.comprendre import TARGETS

        self.path = path or cache_file()
        self.by_task: dict[str, dict] = {}
        # errors="replace" : une ligne coupée au milieu d'un caractère ne perd pas le fichier.
        with self.path.open(encoding="utf-8", errors="replace") as file:
            for line in file:
                try:
                    answer = json.loads(line)
                except ValueError:  # ligne coupée : la passe est peut-être en cours
                    continue
                if (
                    isinstance(answer, dict)
                    and "task_id" in answer
                    and "erreur" not in answer
                    and answer.get("action") in TARGETS["action"]
                    and answer.get("urgence") in TARGETS["urgence"]
                    and answer.get("alerte") in TARGETS["alerte"]
                    and _usable(answer.get("p_action"))
                ):
                    self.by_task[answer["task_id"]] = answer
        if not self.by_task:
            raise ValueError(f"aucune réponse valide dans {self.path.name}")

    def get(self, cards: Sequence[dict]) -> list[dict | None]:
        """La réponse de chaque carte, None si elle n'a pas été calculée."""
        from packages.analyse.scoring.ml.qwen4_ab import card_key
        from packages.analyse.scoring.ml.qwen4_final import regle

        out = []
        for c in cards:
            answer = self.by_task.get(f"int-{card_key('', c)[:20]}")
            action = regle(c)
            if answer is not None and action is not None:
                answer = answer | {"action": action, "p_action": {action: 1.0}}
            out.append(answer)
        return out


def _usable(p_action: object) -> bool:
    """Des probabilités absentes (l'action compte alors pour 1) ou toutes finies : un NaN, que
    JSON laisse passer, fausserait tout le classement de la journée."""
    if not p_action:
        return True
    return isinstance(p_action, dict) and all(
        isinstance(v, int | float) and math.isfinite(v) for v in p_action.values()
    )


def qwen_columns(answers: Sequence[dict]) -> np.ndarray:
    """Les colonnes « N: » de la fiche de priorité, même ordre que `prioriser.n_columns` (six
    actions, urgent, sans urgence, alerte), remplies par Qwen : ses probabilités d'action ;
    0 ou 1 pour l'urgence et l'alerte, que le serveur ne rend qu'en oui ou non."""
    from packages.analyse.scoring.ml.prioriser import _N_ACTIONS

    rows = []
    for a in answers:
        p = a.get("p_action") or {a["action"]: 1.0}
        rows.append(
            [float(p.get(name, 0.0)) for name in _N_ACTIONS]
            + [
                float(a["urgence"] == "urgent"),
                float(a["urgence"] == "sans_urgence"),
                float(a["alerte"] == "oui"),
            ]
        )
    return np.array(rows, dtype=float).reshape(len(rows), len(_N_ACTIONS) + 3)
