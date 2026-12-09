"""Une tête « demande » apprise sur plusieurs domaines (direction du 09/12, expérience).

Constat du 09/12 au matin : avec le même MiniLM gelé et la même régression, la tête livrée (N,
apprise sur le simulateur) donne 0,60 d'AUC « demande » sur des phrases de mails réels (Enron,
corpus Parakweet) et 0,87 sur le jeu de développement ; une tête apprise sur Parakweet donne
l'inverse (0,87 et 0,66). Le signal est dans l'encodeur, chaque tête apprend la surface de sa
distribution. Question : une tête apprise sur l'union des deux garde-t-elle le dev et gagne-t-elle
Parakweet ?

Cible binaire « demande » : action hors de {informer, rien}. Entrée des têtes binaires : les 384
colonnes du vecteur MiniLM du texte normalisé, sans la fiche (constante sur Parakweet, sauf 24
phrases à « unsubscribe » : une tête qui l'apprend sur un domaine où elle ne varie presque pas la
lit mal ailleurs). Réglage fixe
`Config(1e-3, True)` pour toutes les têtes : rien ne se règle sur le dev, il ne sert qu'à mesurer.

Parakweet (Apache 2.0, github.com/ParakweetLabs/EmailIntentDataSet, `src/resources/`) reste hors
du dépôt, dans `~/.cache/alliance-briefing/parakweet/` : règle « aucune donnée réelle ». Seuls
des chiffres sont commités.

    uv run python -m packages.analyse.scoring.ml.tete_multi_domaine --croisement

La règle de décision (`REGLE`, `verdict`) est écrite et commitée avant toute mesure de l'union,
validée par Théo le 09/12.
"""

from __future__ import annotations

import json
import sys
from collections.abc import Sequence
from pathlib import Path

import numpy as np

from packages.analyse.rag.embeddings import DEFAULT_MODEL, Embedder, FastEmbedder
from packages.analyse.scoring.ml import comprendre as C
from packages.analyse.scoring.ml.intents import CACHE_DIR, VectorCache, cache_path

PARAKWEET_DIR = CACHE_DIR / "parakweet"
PARAKWEET_FILES = ("Ask0729-fixed.txt", "testSet-qualifiedBatch-fixed.txt")
DIMENSION = 384  # MiniLM : les premières colonnes de `C.design(..., "hybride", ...)`
HEAD_CONFIG = C.Config(1e-3, True)
NOT_DEMAND = ("informer", "rien")
SEED = 0
CV_FOLDS = 5
REPORT_PATH = Path(__file__).with_name("tete_multi_domaine.json")

# --- règle de décision, fixée avant la mesure ----------------------------------------------------

REGLE = {
    "base": "tête simulateur binaire, mêmes 384 colonnes, même réglage (N affichée pour référence)",
    "perte_dev_max": 0.03,
    "gain_parakweet_min": 0.15,
    "parakweet_tenu": "20 % stratifié, graine 0 ; les têtes n'apprennent que sur les 80 %",
    "ordre": "union simple d'abord ; union pondérée seulement si l'union simple est rejetée",
    "bruit": "valeurs ponctuelles pour le verdict ; « dev non concluant » si la borne basse de "
    "l'intervalle apparié de l'écart sur le dev est sous −0,03",
}


def verdict(dev_gap: float, dev_gap_low: float, parakweet_gain: float) -> str:
    """Le verdict d'une union face à la tête simulateur : écarts d'AUC union − simulateur."""
    if dev_gap < -REGLE["perte_dev_max"] or parakweet_gain < REGLE["gain_parakweet_min"]:
        return "rejetée"
    if dev_gap_low < -REGLE["perte_dev_max"]:
        return "retenue, dev non concluant"
    return "retenue"


def choose(verdicts: dict[str, str]) -> str | None:
    """L'union retenue : la simple si elle passe, sinon la pondérée si elle passe."""
    for name in ("union", "union_ponderee"):
        if verdicts[name].startswith("retenue"):
            return name
    return None


# --- Parakweet ---------------------------------------------------------------------------------


def load_parakweet(directory: Path = PARAKWEET_DIR) -> tuple[list[str], np.ndarray]:
    """Les phrases et leur étiquette (1 : demande), lignes `Yes|No<TAB>phrase`."""
    sentences, labels = [], []
    for name in PARAKWEET_FILES:
        text = (directory / name).read_text(encoding="utf-8", errors="replace")
        for n, line in enumerate(text.splitlines(), 1):
            if not line.strip():
                continue
            label, _, sentence = line.partition("\t")
            if label not in ("Yes", "No") or not sentence:
                raise ValueError(f"{name}:{n} : ligne inattendue")
            sentences.append(sentence)
            labels.append(int(label == "Yes"))
    return sentences, np.array(labels, dtype=int)


def parakweet_card(sentence: str, n: int) -> dict:
    """Une phrase mise en carte mail : d'un collègue, à vous en direct, sans objet."""
    return {
        "item_id": f"parakweet:{n:05d}",
        "source": "mail",
        "title": "",
        "when": "",
        "fields": [["De", "collègue"], ["À", "vous (destinataire direct)"]],
        "text": sentence,
    }


# --- mesures -----------------------------------------------------------------------------------


def auc(scores: np.ndarray, y: np.ndarray) -> float:
    """Aire sous la courbe ROC (Mann-Whitney, rangs moyens pour les ex aequo)."""
    scores, y = np.asarray(scores, dtype=float), np.asarray(y, dtype=bool)
    n_pos, n_neg = int(y.sum()), int((~y).sum())
    if not n_pos or not n_neg:
        raise ValueError("AUC : il faut les deux classes")
    _, inverse, counts = np.unique(scores, return_inverse=True, return_counts=True)
    ranks = (np.cumsum(counts) - (counts - 1) / 2)[inverse]
    return float((ranks[y].sum() - n_pos * (n_pos + 1) / 2) / (n_pos * n_neg))


def stratified_folds(y: np.ndarray, k: int, seed: int = SEED) -> np.ndarray:
    """Le numéro de pli de chaque exemple, classes réparties à parts égales."""
    rng = np.random.default_rng(seed)
    fold = np.empty(len(y), dtype=int)
    for c in np.unique(y):
        idx = rng.permutation(np.flatnonzero(y == c))
        fold[idx] = np.arange(len(idx)) % k
    return fold


def demand_codes() -> list[int]:
    return [n for n, a in enumerate(C.TARGETS["action"]) if a not in NOT_DEMAND]


def demand_of_codes(codes: np.ndarray) -> np.ndarray:
    return np.isin(codes, demand_codes()).astype(int)


def n_demand_score(reference: C.Reference, X: np.ndarray) -> np.ndarray:
    """P(demande) selon N : la somme des probabilités des actions qui sont des demandes."""
    return reference.models["action"].proba(X)[:, demand_codes()].sum(axis=1)


def fit_head(X: np.ndarray, y: np.ndarray) -> C.Softmax:
    return C.fit_softmax(X, y, 2, HEAD_CONFIG)


def head_score(head: C.Softmax, X: np.ndarray) -> np.ndarray:
    return head.proba(X)[:, 1]


def cross_validated_auc(X: np.ndarray, y: np.ndarray, k: int = CV_FOLDS) -> float:
    """AUC des scores hors pli (chaque phrase notée par la tête qui ne l'a pas vue)."""
    fold, scores = stratified_folds(y, k), np.empty(len(y))
    for f in range(k):
        test = fold == f
        scores[test] = head_score(fit_head(X[~test], y[~test]), X[test])
    return auc(scores, y)


def _design(cards: Sequence[dict], embedder: Embedder, cache: VectorCache) -> np.ndarray:
    return C.design(cards, embedder, "hybride", cache, "normalise")


def croisement(
    embedder: Embedder | None = None,
    cache: VectorCache | None = None,
    model_path: Path = C.CANDIDATE_PATH,
    directory: Path = PARAKWEET_DIR,
    series: Path = C.SERIES,
) -> dict:
    """Étape 2 : N et une tête Parakweet, chacune mesurée sur Parakweet et sur le dev."""
    embedder = embedder or FastEmbedder(DEFAULT_MODEL)
    cache = cache or VectorCache(cache_path(embedder))
    reference = C.Reference.load(model_path)
    if (reference.fiche, reference.texte) != ("hybride", "normalise"):
        raise ValueError(f"N attendu hybride/normalisé : {reference.fiche}/{reference.texte}")
    sentences, y_pk = load_parakweet(directory)
    X_pk = _design([parakweet_card(s, n) for n, s in enumerate(sentences)], embedder, cache)
    fiche = X_pk[:, DIMENSION:]
    varying = {  # quasi constante : « unsubscribe » allume la case désabonnement
        C.FEATURE_NAMES[j]: int(fiche[:, j].sum()) for j in np.flatnonzero(np.ptp(fiche, axis=0))
    }
    cards, _, truth = C._dev_set(series)
    X_dev, y_dev = _design(cards, embedder, cache), demand_of_codes(truth["action"])
    head = fit_head(X_pk[:, :DIMENSION], y_pk)
    return {
        "parakweet": {
            "phrases": len(y_pk),
            "demandes": int(y_pk.sum()),
            "fiche_variable": varying,
        },
        "dev": {"cartes": len(y_dev), "demandes": int(y_dev.sum())},
        "N": {
            "parakweet": round(auc(n_demand_score(reference, X_pk), y_pk), 4),
            "dev": round(auc(n_demand_score(reference, X_dev), y_dev), 4),
        },
        "tete_parakweet": {
            "parakweet_cv5": round(cross_validated_auc(X_pk[:, :DIMENSION], y_pk), 4),
            "dev": round(auc(head_score(head, X_dev[:, :DIMENSION]), y_dev), 4),
        },
        "reglage": HEAD_CONFIG.as_dict(),
    }


def main(argv: list[str]) -> int:
    sys.stdout.reconfigure(encoding="utf-8")  # type: ignore[attr-defined]
    if argv == ["--croisement"]:
        result = croisement()
        report = json.loads(REPORT_PATH.read_text(encoding="utf-8")) if REPORT_PATH.exists() else {}
        report.update({"regle": REGLE, "croisement": result})
        REPORT_PATH.write_text(json.dumps(report, ensure_ascii=False, indent=1) + "\n", "utf-8")
        print(json.dumps(result, ensure_ascii=False, indent=1))
        return 0
    print(__doc__)
    return 2


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
