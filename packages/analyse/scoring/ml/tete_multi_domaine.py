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

La règle de décision (`REGLE`, `verdict`) est écrite et commitée avant toute mesure de l'union,
validée par Théo le 09/12.
"""

from __future__ import annotations

import json
import sys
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
