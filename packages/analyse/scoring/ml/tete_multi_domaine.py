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
    uv run python -m packages.analyse.scoring.ml.tete_multi_domaine --union
    uv run python -m packages.analyse.scoring.ml.tete_multi_domaine --union-hybride

Encodeurs plus gros (serveur GPU de l'école, `encoder_gpu.py`) :

    uv run python -m packages.analyse.scoring.ml.tete_multi_domaine --exporter-textes
    (serveur) python3 encoder_gpu.py textes.jsonl sortie
    uv run python -m packages.analyse.scoring.ml.tete_multi_domaine --importer <e5.npz> e5
    uv run python -m packages.analyse.scoring.ml.tete_multi_domaine --encodeurs
    uv run python -m packages.analyse.scoring.ml.tete_multi_domaine --e5-action

La règle de décision (`REGLE`, `verdict`) est écrite et commitée avant toute mesure de l'union,
validée par Théo le 09/12.
"""

from __future__ import annotations

import json
import sys
from collections import Counter
from collections.abc import Callable, Sequence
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

# Seconde règle, validée par Théo le 09/12 après le verdict de la première : sur le dev, la tête
# simulateur texte seul ne fait que 0,60 quand N fait 0,87, la fiche porte l'essentiel. Elle
# n'est PAS aveugle : un diagnostic hors règle a déjà montré l'union pondérée hybride face à N
# (dev −0,035, Parakweet tenu +0,24). Elle fixe ce qu'on conclut, pas ce qu'on n'a pas vu.
REGLE_HYBRIDE = REGLE | {
    "base": "N, le modèle livré (P(demande) = somme des actions demandes) ; tête simulateur "
    "binaire hybride affichée pour référence",
    "entree": "384 colonnes + fiche ; la tête Parakweet seule reste sur le texte (fiche quasi "
    "constante à l'apprentissage)",
    "descriptif": "dev réduit aux mails (77 cartes) et par origine, hors verdict",
    "portee": "retenue = l'apprentissage sur le domaine visé tient avec la fiche, argument pour "
    "la demande de mails réels ; pas une livraison (tête binaire, N a 7 actions)",
    "aveugle": False,
}


# Troisième règle, validée par Théo le 09/12 avant toute mesure : un encodeur plus gros, gelé,
# encodé sur le serveur de l'école. Aveugle : aucun vecteur e5 ou bge n'avait été mesuré.
REGLE_ENCODEUR = {
    "candidats": "MiniLM (fastembed, local, celui de N), multilingual-e5-large, bge-m3 (GPU, "
    "sentence-transformers fp16, vecteurs normés)",
    "choix": "AUC en validation croisée 5 plis d'une tête texte seul, sur les 80 % appris de "
    "Parakweet seulement (ni le dev ni le tenu à part) ; MiniLM reste s'il n'est pas battu "
    "d'au moins 0,01 (G3 : le plus simple)",
    "tete": "union simple simulateur + Parakweet (80 %), texte + fiche, Config(1e-3, True)",
    "perte_dev_max": 0.03,  # face à N, sur le dev
    "gain_parakweet_min": 0.05,  # face à l'union hybride MiniLM, sur Parakweet tenu à part
    "bruit": REGLE["bruit"],
    "portee": "retenue = argument pour un encodeur plus gros ; e5/bge sont ~10 fois plus lents "
    "que MiniLM sur processeur (latence M10 déjà au-delà de 3 s) : pas une livraison",
    "parite": "MiniLM réencodé sur GPU comparé au cache local (cosinus), contrôle seulement",
}


# Essai du 16/12, validé par Théo avant toute mesure : e5 gelé avec les 7 actions de N. Aveugle
# sur l'action en 7 classes ; e5 avait déjà été mesuré sur le dev pour la question binaire.
REGLE_E5_ACTION = {
    "modele": "e5 gelé + fiche, une régression sur 7 actions, simulateur seul, réglage de N "
    "(rapport du levier 2), rien de réglé sur le dev",
    "mesure": "F1 macro de l'action sur le dev, même calcul que N, une seule mesure",
    "retenu": "borne basse de l'intervalle apparié de l'écart (e5 − N) au-dessus de 0",
    "sinon": "non concluant, ou moins bon si la borne haute est sous 0",
    "descriptif": "F1 sur les classes présentes dans la vérité, exactitude, origine, par classe",
    "portee": "une piste, pas une livraison : e5 est ~10 fois plus lent sur processeur",
}


def verdict_e5_action(low: float, high: float) -> str:
    """Le verdict de REGLE_E5_ACTION d'après l'intervalle apparié de l'écart e5 − N."""
    if low > 0:
        return "retenu"
    return "moins bon" if high < 0 else "non concluant"


# Quatrième règle, validée par Théo le 09/12 avant tout apprentissage : N′, même forme que N
# (MiniLM, texte normalisé, fiche, une régression par cible, mêmes réglages et même seuil
# d'alerte, lus dans le rapport du levier 2), appris sur le simulateur + 1 000 phrases Parakweet
# annotées en sept actions par Claude selon le guide (sans rejugement humain, décision de Théo
# et David). Aveugle : aucune mesure de N′ avant ce commit.
REGLE_N_PRIME = {
    "modele": "N re-appris sur simulateur + 1 000 phrases Parakweet annotées, union simple, "
    "réglages et seuil d'alerte de N (rapport du levier 2), rien de réglé sur le dev",
    "perte_f1_action_dev_max": 0.03,  # F1 macro de l'action, dev, face à N
    "gain_auc_parakweet_min": 0.15,  # AUC « demande », Parakweet tenu à part, face à N
    "alertes": "N′ ne rate sur le dev aucune alerte que N trouve",
    "bruit": "« dev non concluant » si la borne basse de l'écart apparié du F1 action est "
    "sous −0,03",
    "branchement": "si retenu : une lecture de T-gen et T-démo (accord de Théo à part), "
    "contrôle du prioriseur M8, ancien N gardé à côté ; mode par défaut inchangé (règles)",
}
N_PRIME_PATH = Path(__file__).with_name("comprendre_candidat_nprime.npz")


def verdict_n_prime(f1_gap: float, f1_gap_low: float, auc_gain: float, alerts_missed: int) -> str:
    """Le verdict de N′ face à N (écarts N′ − N), seuils de REGLE_N_PRIME."""
    if (
        f1_gap < -REGLE_N_PRIME["perte_f1_action_dev_max"]
        or auc_gain < REGLE_N_PRIME["gain_auc_parakweet_min"]
        or alerts_missed > 0
    ):
        return "rejeté"
    if f1_gap_low < -REGLE_N_PRIME["perte_f1_action_dev_max"]:
        return "retenu, dev non concluant"
    return "retenu"


def verdict(dev_gap: float, dev_gap_low: float, parakweet_gain: float, rule: dict = REGLE) -> str:
    """Le verdict d'une union face à sa base : écarts d'AUC union − base, seuils de `rule`."""
    if dev_gap < -rule["perte_dev_max"] or parakweet_gain < rule["gain_parakweet_min"]:
        return "rejetée"
    if dev_gap_low < -rule["perte_dev_max"]:
        return "retenue, dev non concluant"
    return "retenue"


def choose_encoder(cv: dict[str, float], reference: str = "minilm", margin: float = 0.01) -> str:
    """L'encodeur au meilleur AUC de validation croisée, s'il bat la référence d'au moins
    `margin` ; sinon la référence, plus simple et plus rapide."""
    best = max(cv, key=lambda name: (cv[name], name == reference))
    return best if cv[best] - cv[reference] >= margin else reference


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


# --- annotation des sept actions sur Parakweet (décision du 09/12) ------------------------------

ANNOTATION_DIR = PARAKWEET_DIR / "annotation"  # hors du dépôt : phrases et étiquettes
ANNOTATION_SIZE = 1000


def annotation_sample(y: np.ndarray, n: int = ANNOTATION_SIZE, seed: int = SEED) -> np.ndarray:
    """Indices des phrases à annoter : parmi les 80 % d'apprentissage seulement (le tenu à part
    reste intact pour la mesure), moitié de chaque étiquette Parakweet, ordre mélangé."""
    rng = np.random.default_rng(seed + 1)
    train = ~holdout(y)
    chosen = [rng.choice(np.flatnonzero(train & (y == c)), n // 2, replace=False) for c in (0, 1)]
    return rng.permutation(np.concatenate(chosen))


SHORT_ACTIONS = {
    "r": "repondre",
    "f": "faire",
    "d": "decider",
    "p": "preparer",
    "l": "relire",
    "i": "informer",
    "x": "rien",
}
SHORT_URGENCIES = {"u": "urgent", "n": "normal", "s": "sans_urgence"}


def load_annotations(out: Path = ANNOTATION_DIR) -> dict[int, dict[str, str]]:
    """Les étiquettes de Claude, lots `lot_*.txt` : `pk-<indice> <action> <urgence> <alerte>`
    en codes courts (SHORT_ACTIONS, SHORT_URGENCIES, 0 ou 1). Refuse un doublon ou un code
    inconnu, et un lot qui ne couvre pas exactement le tirage."""
    labels: dict[int, dict[str, str]] = {}
    for path in sorted(out.glob("lot_*.txt")):
        for line in path.read_text(encoding="utf-8").splitlines():
            if not line.strip():
                continue
            key, action, urgency, alert = line.split()
            index = int(key.removeprefix("pk-"))
            if index in labels or alert not in ("0", "1"):
                raise ValueError(f"{path.name} : ligne invalide {line!r}")
            labels[index] = {
                "action": SHORT_ACTIONS[action],
                "urgence": SHORT_URGENCIES[urgency],
                "alerte": "oui" if alert == "1" else "non",
            }
    drawn = (out / "a_annoter.tsv").read_text(encoding="utf-8").splitlines()
    expected = {int(line.split("\t", 1)[0].removeprefix("pk-")) for line in drawn if line}
    if set(labels) != expected:
        raise ValueError(f"{len(expected ^ set(labels))} phrases manquantes ou en trop")
    return labels


def agreement(labels: dict[int, dict[str, str]], y: np.ndarray) -> dict:
    """Accord entre la « demande » de Claude (action hors de informer et rien) et l'étiquette
    humaine de Parakweet, découverte après l'annotation : exactitude, kappa de Cohen, matrice."""
    idx = sorted(labels)
    ours = np.array([labels[i]["action"] not in NOT_DEMAND for i in idx], dtype=int)
    theirs = y[idx]
    observed = float((ours == theirs).mean())
    expected = float(ours.mean() * theirs.mean() + (1 - ours.mean()) * (1 - theirs.mean()))
    by_action: dict[str, list[int]] = {}
    for i in idx:
        by_action.setdefault(labels[i]["action"], []).append(int(y[i]))
    return {
        "phrases": len(idx),
        "exactitude": _r(observed),
        "kappa": _r((observed - expected) / (1 - expected)),
        "matrice": {
            "demande_claude_oui_parakweet": int(((ours == 1) & (theirs == 1)).sum()),
            "demande_claude_non_parakweet": int(((ours == 1) & (theirs == 0)).sum()),
            "pas_demande_claude_oui_parakweet": int(((ours == 0) & (theirs == 1)).sum()),
            "pas_demande_claude_non_parakweet": int(((ours == 0) & (theirs == 0)).sum()),
        },
        "par_action": {
            a: {"n": len(v), "part_oui_parakweet": _r(np.mean(v))}
            for a, v in sorted(by_action.items(), key=lambda kv: -len(kv[1]))
        },
        "urgence": dict(Counter(labels[i]["urgence"] for i in idx)),
        "alertes": sum(labels[i]["alerte"] == "oui" for i in idx),
    }


THEO_SERIES = "parakweet-theo"
THEO_SAMPLE = 100
THEO_CONTEXT = (
    "Vous êtes un manager, le matin du brief. Une seule phrase d'un mail reçu d'un collègue "
    "(corpus public Enron, en anglais), sans le reste du mail : jugez ce que montre la phrase."
)


def export_theo_sample(
    directory: Path = PARAKWEET_DIR, out: Path = ANNOTATION_DIR, n: int = THEO_SAMPLE
) -> Path:
    """La série que Théo rejuge à l'aveugle dans `annoter` (ni l'étiquette de Claude, ni celle
    de Parakweet) : `n` phrases tirées au hasard parmi les annotées, hors du dépôt."""
    from packages.analyse.scoring.ml.annoter import write_series

    sentences, _ = load_parakweet(directory)
    drawn = (out / "a_annoter.tsv").read_text(encoding="utf-8").splitlines()
    indices = sorted(int(line.split("\t", 1)[0].removeprefix("pk-")) for line in drawn if line)
    chosen = sorted(np.random.default_rng(SEED + 2).choice(indices, n, replace=False).tolist())
    tasks = [
        {
            "task_id": f"pk-{i:05d}",
            "kind": "element",
            "context": THEO_CONTEXT,
            "card": parakweet_card(" ".join(sentences[i].split()), i),
            "pour": ["theo"],
        }
        for i in chosen
    ]
    path = out / f"{THEO_SERIES}.jsonl"
    write_series(tasks, path)
    return path


def export_annotation(directory: Path = PARAKWEET_DIR, out: Path = ANNOTATION_DIR) -> int:
    """Les phrases à annoter, SANS leur étiquette Parakweet (annotation à l'aveugle) :
    `pk-<indice>` puis la phrase, une par ligne."""
    sentences, y = load_parakweet(directory)
    out.mkdir(parents=True, exist_ok=True)
    lines = [f"pk-{i:05d}\t{' '.join(sentences[i].split())}" for i in annotation_sample(y).tolist()]
    (out / "a_annoter.tsv").write_text("\n".join(lines) + "\n", encoding="utf-8")
    return len(lines)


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


HELD_OUT_SHARE = 0.2
HEADS = ("simulateur", "parakweet", "union", "union_ponderee")


def holdout(y: np.ndarray, share: float = HELD_OUT_SHARE, seed: int = SEED) -> np.ndarray:
    """Masque des exemples tenus à part : `share` de chaque classe, tirés à graine fixe."""
    rng = np.random.default_rng(seed)
    held = np.zeros(len(y), dtype=bool)
    for c in np.unique(y):
        idx = rng.permutation(np.flatnonzero(y == c))
        held[idx[: round(share * len(idx))]] = True
    return held


def domain_weights(domains: np.ndarray) -> np.ndarray:
    """Poids par exemple pour que chaque domaine pèse autant au total."""
    names, inverse, counts = np.unique(domains, return_inverse=True, return_counts=True)
    return (len(domains) / (len(names) * counts))[inverse]


def auc_ci(
    scores: np.ndarray, y: np.ndarray, draws: int = C.DIFF_DRAWS, seed: int = SEED
) -> tuple[float, float]:
    """Intervalle à 95 % de l'AUC par rééchantillonnage des exemples (graine fixe, G2)."""
    rng = np.random.default_rng(seed)
    values = []
    for _ in range(draws):
        idx = rng.integers(0, len(y), len(y))
        values.append(auc(scores[idx], y[idx]))
    low, high = np.percentile(values, [2.5, 97.5])
    return float(low), float(high)


def _r(x: float) -> float:
    return round(float(x), 4)


def measure(
    scores: dict[str, np.ndarray], y: np.ndarray, base: str = "simulateur"
) -> dict[str, dict]:
    """AUC de chaque tête avec son intervalle, et son écart apparié à la base."""
    out = {}
    for name, s in scores.items():
        low, high = auc_ci(s, y)
        entry = {"auc": _r(auc(s, y)), "ic95": [_r(low), _r(high)]}
        if name != base:
            d_low, d_high = C.paired_diff_ci(auc, s, scores[base], y)
            gap = auc(s, y) - auc(scores[base], y)
            entry["ecart_base"] = {"ecart": _r(gap), "ic95": [_r(d_low), _r(d_high)]}
        out[name] = entry
    return out


def by_origin(scores: dict[str, np.ndarray], y: np.ndarray, origins: Sequence[str]) -> dict:
    """AUC du dev par origine des cartes (descriptif, hors verdict)."""
    origins_arr = np.array(origins)
    out = {}
    for origin in sorted(set(origins)):
        mask = origins_arr == origin
        if len(set(y[mask].tolist())) < 2:
            continue
        out[origin] = {"cartes": int(mask.sum()), "demandes": int(y[mask].sum())} | {
            name: _r(auc(s[mask], y[mask])) for name, s in scores.items()
        }
    return out


def union(
    embedder: Embedder | None = None,
    cache: VectorCache | None = None,
    model_path: Path = C.CANDIDATE_PATH,
    directory: Path = PARAKWEET_DIR,
    series: Path = C.SERIES,
    corpora: dict[str, Path] = C.CORPORA,
    log: Callable[[str], None] = lambda _: None,
    fiche: bool = False,
) -> dict:
    """Étape 3 : quatre têtes binaires, mesurées sur Parakweet tenu à part et sur le dev,
    puis le verdict de la règle fixée avant la mesure. `fiche` : seconde règle (REGLE_HYBRIDE),
    têtes sur le texte et la fiche, comparées à N ; la tête Parakweet reste sur le texte."""
    embedder = embedder or FastEmbedder(DEFAULT_MODEL)
    cache = cache or VectorCache(cache_path(embedder))
    reference = C.Reference.load(model_path)
    cols = slice(None) if fiche else slice(0, DIMENSION)
    log("cartes du simulateur…")
    examples, _ = C.training_examples(corpora)
    y_sim = demand_of_codes(C._codes(examples, "action"))
    log(f"{len(examples)} cartes ; encodage (cache {cache.path})…")
    X_sim = _design([e.card for e in examples], embedder, cache)[:, cols]
    log("Parakweet et dev…")
    sentences, y_pk = load_parakweet(directory)
    X_pk_full = _design([parakweet_card(s, n) for n, s in enumerate(sentences)], embedder, cache)
    X_pk, X_pk_text = X_pk_full[:, cols], X_pk_full[:, :DIMENSION]
    held = holdout(y_pk)
    cards, origins, truth = C._dev_set(series)
    X_dev_full, y_dev = _design(cards, embedder, cache), demand_of_codes(truth["action"])
    X_dev, X_dev_text = X_dev_full[:, cols], X_dev_full[:, :DIMENSION]

    X_union = np.vstack([X_sim, X_pk[~held]])
    y_union = np.r_[y_sim, y_pk[~held]]
    domains = np.r_[np.zeros(len(y_sim), dtype=int), np.ones(int((~held).sum()), dtype=int)]
    log("quatre têtes…")
    heads = {
        "simulateur": fit_head(X_sim, y_sim),
        "union": fit_head(X_union, y_union),
        "union_ponderee": C.fit_softmax(
            X_union, y_union, 2, HEAD_CONFIG, sample_weight=domain_weights(domains)
        ),
    }
    parakweet = fit_head(X_pk_text[~held], y_pk[~held])
    on_pk = {n: head_score(h, X_pk[held]) for n, h in heads.items()}
    on_dev = {n: head_score(h, X_dev) for n, h in heads.items()}
    on_pk["parakweet"] = head_score(parakweet, X_pk_text[held])
    on_dev["parakweet"] = head_score(parakweet, X_dev_text)
    n_pk, n_dev = n_demand_score(reference, X_pk_full[held]), n_demand_score(reference, X_dev_full)
    base = "N" if fiche else "simulateur"
    if fiche:
        on_pk["N"], on_dev["N"] = n_pk, n_dev
    order = (["N"] if fiche else []) + list(HEADS)
    on_pk, on_dev = {n: on_pk[n] for n in order}, {n: on_dev[n] for n in order}
    log("mesures…")
    pk, dev = measure(on_pk, y_pk[held], base), measure(on_dev, y_dev, base)
    verdicts = {
        name: verdict(
            dev[name]["ecart_base"]["ecart"],
            dev[name]["ecart_base"]["ic95"][0],
            pk[name]["ecart_base"]["ecart"],
        )
        for name in ("union", "union_ponderee")
    }
    extra = {"dev_mails": by_origin(on_dev, y_dev, [c["source"] for c in cards]).get("mail", {})}
    if not fiche:
        extra = {
            "N_reference": {
                "parakweet_tenu": _r(auc(n_pk, y_pk[held])),
                "dev": _r(auc(n_dev, y_dev)),
            }
        }
    return {
        "base": base,
        "exemples": {
            "simulateur": len(y_sim),
            "simulateur_demandes": int(y_sim.sum()),
            "parakweet_appris": int((~held).sum()),
            "parakweet_tenu": int(held.sum()),
            "parakweet_tenu_demandes": int(y_pk[held].sum()),
            "dev": len(y_dev),
            "dev_demandes": int(y_dev.sum()),
        },
        "parakweet_tenu": pk,
        "dev": dev,
        "dev_par_origine": by_origin(on_dev, y_dev, origins),
        **extra,
        "verdicts": verdicts,
        "retenue": choose(verdicts),
        "reglage": HEAD_CONFIG.as_dict(),
    }


def union_summary(result: dict) -> str:
    lines = [f"{'tête':<16}{'Parakweet tenu':>32}{'dev':>32}"]
    for name in result["dev"]:
        cells = []
        for part in ("parakweet_tenu", "dev"):
            e = result[part][name]
            cell = f"{e['auc']:.3f} [{e['ic95'][0]:.2f};{e['ic95'][1]:.2f}]"
            if "ecart_base" in e:
                g = e["ecart_base"]
                cell += f" {g['ecart']:+.3f} [{g['ic95'][0]:+.2f};{g['ic95'][1]:+.2f}]"
            cells.append(f"{cell:>32}")
        lines.append(f"{name:<16}{''.join(cells)}")
    if "N_reference" in result:
        n = result["N_reference"]
        lines.append(f"{'N (référence)':<16}{n['parakweet_tenu']:>32.3f}{n['dev']:>32.3f}")
    if result.get("dev_mails"):
        lines.append(f"dev, mails seuls (descriptif) : {result['dev_mails']}")
    lines.append(f"verdicts : {result['verdicts']} ; retenue : {result['retenue']}")
    return "\n".join(lines)


# --- N′ : N re-appris avec les phrases Parakweet annotées ----------------------------------------


def annotated_codes(labels: dict[int, dict[str, str]], target: str) -> np.ndarray:
    """Les étiquettes de Claude d'une cible, en codes de C.TARGETS, dans l'ordre des indices."""
    return np.array([C.TARGETS[target].index(labels[i][target]) for i in sorted(labels)])


def n_prime(
    embedder: Embedder | None = None,
    cache: VectorCache | None = None,
    model_path: Path = C.CANDIDATE_PATH,
    report_path: Path = C.TEXT_REPORT_PATH,
    directory: Path = PARAKWEET_DIR,
    annotations: Path = ANNOTATION_DIR,
    series: Path = C.SERIES,
    corpora: dict[str, Path] = C.CORPORA,
    out_path: Path = N_PRIME_PATH,
    log: Callable[[str], None] = lambda _: None,
) -> dict:
    """Quatrième règle : N′ appris sur le simulateur et les phrases annotées, avec les réglages
    de N, puis mesuré face à N sur le dev (F1 de l'action, alertes) et sur Parakweet tenu à
    part (AUC « demande »). N′ est enregistré à part : `comprendre_candidat.npz` ne change pas."""
    embedder = embedder or FastEmbedder(DEFAULT_MODEL)
    cache = cache or VectorCache(cache_path(embedder))
    variant = json.loads(report_path.read_text(encoding="utf-8"))["variantes"][C.CANDIDATE]
    fiche, texte = variant["fiche"], variant["texte"]
    reference = C.Reference.load(model_path)
    if (reference.fiche, reference.texte) != (fiche, texte):
        raise ValueError("N et le rapport du levier 2 ne disent pas la même entrée")

    def design(cards: Sequence[dict]) -> np.ndarray:
        return C.design(cards, embedder, fiche, cache, texte)

    log("simulateur…")
    examples, _ = C.training_examples(corpora)
    X_sim = design([e.card for e in examples])
    sentences, y_pk = load_parakweet(directory)
    labels = load_annotations(annotations)
    held = holdout(y_pk)
    if held[sorted(labels)].any():
        raise ValueError("une phrase annotée est dans le tenu à part")
    X_ann = design([parakweet_card(sentences[i], i) for i in sorted(labels)])
    X = np.vstack([X_sim, X_ann])
    models = {}
    for target, classes in C.TARGETS.items():
        cfg = variant["metiers"][target]["configuration"]
        config = C.Config(cfg["l2"], cfg["classes_pondérées"])
        y = np.r_[C._codes(examples, target), annotated_codes(labels, target)]
        log(f"{target} : {config.as_dict()}, {len(y)} exemples")
        models[target] = C.fit_softmax(X, y, len(classes), config)
    candidate = C.Reference(
        models, variant["alerte_rappel_095"]["seuil"], embedder.name, fiche, texte
    )
    candidate.save(out_path)

    log("mesures…")
    cards, origins, truth = C._dev_set(series)
    X_dev = design(cards)
    pred = {"N": C._predictions(reference, X_dev), "N′": C._predictions(candidate, X_dev)}
    f1 = {k: C._f1_action(p["action"], truth["action"]) for k, p in pred.items()}
    low, high = C.paired_diff_ci(
        C._f1_action, pred["N′"]["action"], pred["N"]["action"], truth["action"]
    )
    alerts = np.flatnonzero(truth["alerte"] == 1)
    found = {k: {int(i) for i in alerts if p["alerte"][i] == 1} for k, p in pred.items()}
    X_held = design([parakweet_card(sentences[i], i) for i in np.flatnonzero(held)])
    scores = {"N": n_demand_score(reference, X_held), "N′": n_demand_score(candidate, X_held)}
    pk = measure(scores, y_pk[held], "N")
    k_urg = len(C.TARGETS["urgence"])
    result = {
        "exemples": {"simulateur": len(examples), "parakweet_annotees": len(labels)},
        "dev_f1_action": {
            "N": _r(f1["N"]),
            "N′": _r(f1["N′"]),
            "ecart": _r(f1["N′"] - f1["N"]),
            "ic95": [_r(low), _r(high)],
        },
        "dev_f1_urgence": {
            k: _r(C.f1_macro(p["urgence"], truth["urgence"], k_urg)) for k, p in pred.items()
        },
        "dev_f1_action_par_origine": {
            origin: {
                k: _r(C._f1_action(p["action"][m], truth["action"][m])) for k, p in pred.items()
            }
            for origin in sorted(set(origins))
            for m in [np.array(origins) == origin]
        },
        "dev_alertes": {
            "reelles": len(alerts),
            **{k: len(v) for k, v in found.items()},
            "ratees_par_N′": len(found["N"] - found["N′"]),
        },
        "parakweet_tenu_auc_demande": pk,
        "reglages": {t: variant["metiers"][t]["configuration"] for t in C.TARGETS},
        "modele": out_path.name,
        "modele_sha256": C._sha(out_path),
    }
    result["verdict"] = verdict_n_prime(
        result["dev_f1_action"]["ecart"],
        result["dev_f1_action"]["ic95"][0],
        pk["N′"]["ecart_base"]["ecart"],
        result["dev_alertes"]["ratees_par_N′"],
    )
    return result


# --- encodeurs plus gros, encodés sur le serveur GPU ---------------------------------------------

GPU_DIR = CACHE_DIR / "gpu"
GPU_MODELS = {  # nom court d'`encoder_gpu.MODELS` → nom de l'embedder (clé du cache)
    "minilm": f"gpu:{DEFAULT_MODEL}",
    "e5": "gpu:intfloat/multilingual-e5-large|query: ",
    "bge": "gpu:BAAI/bge-m3",
}


class PrecomputedEmbedder:
    """Un encodeur dont tous les vecteurs sont déjà dans le cache (calculés sur le serveur)."""

    def __init__(self, name: str) -> None:
        self.name = name

    def embed(self, texts: Sequence[str]) -> np.ndarray:
        raise KeyError(f"{len(texts)} textes absents du cache de {self.name} : réexporter")


def _all_cards(corpora: dict[str, Path], directory: Path, series: Path) -> list[dict]:
    examples, _ = C.training_examples(corpora)
    sentences, _ = load_parakweet(directory)
    dev, _, _ = C._dev_set(series)
    pk = [parakweet_card(s, n) for n, s in enumerate(sentences)]
    return [e.card for e in examples] + pk + dev


def export_texts(
    path: Path = GPU_DIR / "textes.jsonl",
    corpora: dict[str, Path] = C.CORPORA,
    directory: Path = PARAKWEET_DIR,
    series: Path = C.SERIES,
) -> int:
    """Les textes à encoder sur le serveur, sans doublon ni étiquette : ce que lit l'encodeur."""
    texts = list(
        dict.fromkeys(
            C.encoder_text(c, "normalise") for c in _all_cards(corpora, directory, series)
        )
    )
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="\n") as f:
        for text in texts:
            f.write(json.dumps({"t": text}, ensure_ascii=False) + "\n")
    return len(texts)


def import_vectors(npz: Path, short: str) -> Path:
    """Range les vecteurs rapportés du serveur dans un cache local, clés comme `VectorCache`."""
    embedder = PrecomputedEmbedder(GPU_MODELS[short])
    cache = VectorCache(cache_path(embedder))
    with np.load(npz) as data:
        for text, vector in zip(data["texts"].tolist(), data["vectors"], strict=True):
            cache.vectors[VectorCache.key(embedder, text)] = vector
    cache.save()
    return cache_path(embedder)


def parity(local: VectorCache, gpu: VectorCache, texts: Sequence[str]) -> dict:
    """Cosinus entre MiniLM local (fastembed) et MiniLM réencodé sur GPU, mêmes textes."""
    a = local.embed(FastEmbedder(DEFAULT_MODEL), texts)
    b = gpu.embed(PrecomputedEmbedder(GPU_MODELS["minilm"]), texts)
    cos = (a * b).sum(axis=1)
    return {"textes": len(texts), "cos_moyen": _r(cos.mean()), "cos_min": _r(cos.min())}


def encodeurs(
    candidates: dict[str, tuple[Embedder, VectorCache]],
    model_path: Path = C.CANDIDATE_PATH,
    directory: Path = PARAKWEET_DIR,
    series: Path = C.SERIES,
    corpora: dict[str, Path] = C.CORPORA,
    log: Callable[[str], None] = lambda _: None,
) -> dict:
    """Troisième règle : choix de l'encodeur sur Parakweet appris seul, puis l'union hybride de
    cet encodeur face à N (dev) et à l'union hybride MiniLM (Parakweet tenu à part)."""
    n_fiche = len(C.FEATURE_NAMES)
    reference = C.Reference.load(model_path)
    examples, _ = C.training_examples(corpora)
    y_sim = demand_of_codes(C._codes(examples, "action"))
    sentences, y_pk = load_parakweet(directory)
    pk_cards = [parakweet_card(s, n) for n, s in enumerate(sentences)]
    held = holdout(y_pk)
    cards, origins, truth = C._dev_set(series)
    y_dev = demand_of_codes(truth["action"])
    inputs = {}
    for name, (embedder, cache) in candidates.items():
        log(f"{name} : vecteurs…")
        inputs[name] = tuple(
            _design(c, embedder, cache) for c in ([e.card for e in examples], pk_cards, cards)
        )
    cv = {
        name: _r(cross_validated_auc(X_pk[~held, :-n_fiche], y_pk[~held]))
        for name, (_, X_pk, _) in inputs.items()
    }
    chosen = choose_encoder(cv)
    log(f"validation croisée sur Parakweet appris : {cv} → {chosen}")
    on_pk = {"N": n_demand_score(reference, inputs["minilm"][1][held])}
    on_dev = {"N": n_demand_score(reference, inputs["minilm"][2])}
    for name in dict.fromkeys(("minilm", chosen)):
        X_sim, X_pk, X_dev = inputs[name]
        log(f"{name} : union hybride…")
        head = fit_head(np.vstack([X_sim, X_pk[~held]]), np.r_[y_sim, y_pk[~held]])
        on_pk[f"union_{name}"] = head_score(head, X_pk[held])
        on_dev[f"union_{name}"] = head_score(head, X_dev)
    result = {
        "validation_croisee_parakweet": cv,
        "choisi": chosen,
        "parakweet_tenu": measure(on_pk, y_pk[held], "union_minilm"),
        "dev": measure(on_dev, y_dev, "N"),
        "dev_par_origine": by_origin(on_dev, y_dev, origins),
        "dev_mails": by_origin(on_dev, y_dev, [c["source"] for c in cards]).get("mail", {}),
        "reglage": HEAD_CONFIG.as_dict(),
    }
    if chosen != "minilm":
        dev_gap = result["dev"][f"union_{chosen}"]["ecart_base"]
        pk_gap = result["parakweet_tenu"][f"union_{chosen}"]["ecart_base"]
        result["verdict"] = verdict(
            dev_gap["ecart"], dev_gap["ic95"][0], pk_gap["ecart"], REGLE_ENCODEUR
        )
    else:
        result["verdict"] = "MiniLM non battu sur Parakweet appris : rien à juger"
    return result


def f1_present(pred: np.ndarray, truth: np.ndarray) -> float:
    """F1 macro sur les seules classes présentes dans la vérité (descriptif) : une classe
    prédite mais absente du jeu n'ajoute pas un zéro à la moyenne."""
    scores = C.per_class(pred, truth, len(C.ACTIONS))
    return float(np.mean([s[2] for s in scores if s[3]]))


def e5_action(
    embedder: Embedder,
    cache: VectorCache,
    local: tuple[Embedder, VectorCache],
    model_path: Path = C.CANDIDATE_PATH,
    report_path: Path = C.TEXT_REPORT_PATH,
    series: Path = C.SERIES,
    corpora: dict[str, Path] = C.CORPORA,
    log: Callable[[str], None] = lambda _: None,
) -> dict:
    """L'action en 7 classes apprise sur les vecteurs d'`embedder`, face à N sur le dev."""
    variant = json.loads(report_path.read_text(encoding="utf-8"))["variantes"][C.CANDIDATE]
    cfg = variant["metiers"]["action"]["configuration"]
    config = C.Config(cfg["l2"], cfg["classes_pondérées"])
    reference = C.Reference.load(model_path)
    cards, origins, truth = C._dev_set(series)
    y = truth["action"]
    examples, _ = C.training_examples(corpora)
    log(f"{len(examples)} cartes, réglage {config.as_dict()}")
    X = _design([e.card for e in examples], embedder, cache)
    model = C.fit_softmax(X, C._codes(examples, "action"), len(C.ACTIONS), config)
    pred = {
        "N": C._predictions(reference, _design(cards, *local))["action"],
        "e5": C.predict(model, _design(cards, embedder, cache)),
    }
    published = variant["reel"]["action"]["f1_macro"]
    if abs(C._f1_action(pred["N"], y) - published) > 1e-4:
        raise ValueError("N ne redonne pas son F1 publié sur le dev")

    def gap(score: Callable[[np.ndarray, np.ndarray], float]) -> dict:
        low, high = C.paired_diff_ci(score, pred["e5"], pred["N"], y)
        values = {k: _r(score(p, y)) for k, p in pred.items()}
        ecart = score(pred["e5"], y) - score(pred["N"], y)
        return values | {"ecart": _r(ecart), "ic95": [_r(low), _r(high)]}

    main_gap = gap(C._f1_action)
    origin = np.array(origins)
    return {
        "exemples": len(examples),
        "reglage": config.as_dict(),
        "dev_f1_action": main_gap,
        "dev_f1_classes_presentes": gap(f1_present),
        "dev_exactitude": gap(lambda a, b: float((a == b).mean())),
        "dev_exactitude_par_origine": {
            o: {k: _r((p[origin == o] == y[origin == o]).mean()) for k, p in pred.items()}
            for o in sorted(set(origins))
        },
        "dev_par_classe": {
            k: {
                a: {"f1": _r(s[2]), "n": s[3], "predites": int((p == c).sum())}
                for c, (a, s) in enumerate(
                    zip(C.TARGETS["action"], C.per_class(p, y, len(C.ACTIONS)), strict=True)
                )
            }
            for k, p in pred.items()
        },
        "verdict": verdict_e5_action(*main_gap["ic95"]),
    }


def _save(key: str, value: dict, rule_key: str = "regle", rule: dict = REGLE) -> None:
    report = json.loads(REPORT_PATH.read_text(encoding="utf-8")) if REPORT_PATH.exists() else {}
    report.update({rule_key: rule, key: value})
    REPORT_PATH.write_text(json.dumps(report, ensure_ascii=False, indent=1) + "\n", "utf-8")


def main(argv: list[str]) -> int:
    sys.stdout.reconfigure(encoding="utf-8")  # type: ignore[attr-defined]
    if argv == ["--croisement"]:
        result = croisement()
        _save("croisement", result)
        print(json.dumps(result, ensure_ascii=False, indent=1))
        return 0
    if argv == ["--union"]:
        result = union(log=lambda line: print(line, flush=True))
        _save("union", result)
        print(union_summary(result))
        print(f"→ {REPORT_PATH.name}")
        return 0
    if argv == ["--tirer-annotation"]:
        print(f"{export_annotation()} phrases → {ANNOTATION_DIR / 'a_annoter.tsv'}")
        return 0
    if argv == ["--n-prime"]:
        result = n_prime(log=lambda line: print(line, flush=True))
        _save("n_prime", result, "regle_n_prime", REGLE_N_PRIME)
        print(json.dumps(result, ensure_ascii=False, indent=1))
        return 0
    if argv == ["--serie-theo"]:
        print(f"→ {export_theo_sample()}")
        return 0
    if argv == ["--accord-annotation"]:
        _, y = load_parakweet()
        result = agreement(load_annotations(), y)
        _save("annotation_accord_parakweet", result)
        print(json.dumps(result, ensure_ascii=False, indent=1))
        return 0
    if argv == ["--exporter-textes"]:
        print(f"{export_texts()} textes → {GPU_DIR / 'textes.jsonl'}")
        return 0
    if len(argv) == 3 and argv[0] == "--importer":
        print(f"→ {import_vectors(Path(argv[1]), argv[2])}")
        return 0
    if argv == ["--encodeurs"]:
        local = FastEmbedder(DEFAULT_MODEL)
        candidates: dict[str, tuple[Embedder, VectorCache]] = {
            "minilm": (local, VectorCache(cache_path(local)))
        }
        for short in ("e5", "bge"):
            gpu = PrecomputedEmbedder(GPU_MODELS[short])
            candidates[short] = (gpu, VectorCache(cache_path(gpu)))
        result = encodeurs(candidates, log=lambda line: print(line, flush=True))
        gpu_minilm = VectorCache(cache_path(PrecomputedEmbedder(GPU_MODELS["minilm"])))
        if gpu_minilm.vectors:
            lines = (GPU_DIR / "textes.jsonl").read_text(encoding="utf-8").splitlines()
            texts = [json.loads(line)["t"] for line in lines if line]
            result["parite_minilm"] = parity(candidates["minilm"][1], gpu_minilm, texts[:2000])
        _save("encodeurs", result, "regle_encodeur", REGLE_ENCODEUR)
        print(json.dumps(result, ensure_ascii=False, indent=1))
        return 0
    if argv == ["--e5-action"]:
        mini, e5 = FastEmbedder(DEFAULT_MODEL), PrecomputedEmbedder(GPU_MODELS["e5"])
        result = e5_action(
            e5,
            VectorCache(cache_path(e5)),
            (mini, VectorCache(cache_path(mini))),
            log=lambda line: print(line, flush=True),
        )
        _save("e5_action", result, "regle_e5_action", REGLE_E5_ACTION)
        print(json.dumps(result, ensure_ascii=False, indent=1))
        return 0
    if argv == ["--union-hybride"]:
        result = union(log=lambda line: print(line, flush=True), fiche=True)
        _save("union_hybride", result, "regle_hybride", REGLE_HYBRIDE)
        print(union_summary(result))
        print(f"→ {REPORT_PATH.name}")
        return 0
    print(__doc__)
    return 2


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
