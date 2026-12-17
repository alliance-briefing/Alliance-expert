"""M8 réappris sur la compréhension de Qwen : même priorité (Bradley-Terry sur les paires
d'entraînement jugées par Claude, `prioriser.py`), mais les neuf colonnes « N: » de la fiche
sont remplies par les réponses de Qwen, relues dans un cache (`comprendre_qwen.py`).

Qwen n'a rien appris sur ces personas : ses réponses sur les paires d'entraînement valent
celles qu'il donnera au brief. Pas de prédictions hors pli pour sa compréhension, au contraire
de N (`prioriser.Understanding`) ; seul Bradley-Terry est validé hors pli, par métier.

Deux colonnes sont écartées (`DROPPED`) : trop peu de cartes, et un poids appris contre le bon
sens, sans perte d'accord mesurable. Leur poids vaut zéro et les noms ne changent pas : la fiche
du brief reste celle de `prioriser.PRIORITY_NAMES`.

    python -m packages.analyse.scoring.ml.prioriser_qwen --apprendre [--cache F] [--corpus D]

écrit le modèle, son échelle 0-100 et le rapport de validation. `--corpus` sert si le corpus
généré (mail-v8, non versionné) est dans une autre copie du dépôt. `--avec-n` recalcule les
prédictions hors pli de N (plusieurs minutes) ; sinon celles du rapport précédent sont
reprises : elles ne dépendent pas de Qwen.
"""

from __future__ import annotations

import argparse
import json
import sys
from collections.abc import Callable, Sequence
from pathlib import Path

import numpy as np

from packages.analyse.rag.embeddings import FastEmbedder
from packages.analyse.scoring import comprendre_qwen
from packages.analyse.scoring.ml import comprendre, jeux_m5, prioriser
from packages.analyse.scoring.ml.annoter import SERIES
from packages.analyse.scoring.ml.intents import VectorCache, cache_path

MODEL_PATH = Path(__file__).with_name("prioriser_qwen_modele.json")
SCALE_PATH = Path(__file__).with_name("prioriser_qwen_echelle.json")
REPORT_PATH = Path(__file__).with_name("prioriser_qwen_validation.json")

# « échéance aujourd'hui » : 12 cartes sur 600, opposées à d'autres tâches seulement quand
# celles-ci sont en retard ; « expéditeur = hiérarchie » : 7 cartes sur 600.
DROPPED = ("tache:echeance_aujourdhui", "mail:expediteur=hierarchie")
ACTIONS = slice(-9, -3)  # les six probabilités d'action dans la fiche
EXTRA_L2 = (1.0, 0.1, 0.01)  # l2 essayés sur chaque variante

Log = Callable[[str], None]
Transform = Callable[[np.ndarray], np.ndarray]


class MissingAnswers(ValueError):
    """Des cartes n'ont pas de réponse dans le cache."""


class QwenFeatures:
    """La fiche de priorité avec les réponses de Qwen (même appel que `Understanding`)."""

    def __init__(self, path: Path | None = None) -> None:
        self.answers = comprendre_qwen.QwenAnswers(path)

    def features(self, cards: Sequence[dict], _metiers: Sequence[str] = ()) -> np.ndarray:
        found = self.answers.get(cards)
        missing = sum(a is None for a in found)
        if missing:
            raise MissingAnswers(
                f"{missing} cartes sur {len(cards)} sans réponse dans {self.answers.path.name}"
            )
        signals = np.array([prioriser.card_signals(c) for c in cards])
        return np.hstack([signals, comprendre_qwen.qwen_columns([a for a in found if a])])


class FrozenN:
    """La fiche de priorité avec N figé, sans réapprendre N hors pli (jeux gelés seulement)."""

    def __init__(self) -> None:
        self.reference = comprendre.Reference.load(comprendre.CANDIDATE_PATH)
        self.embedder = FastEmbedder(self.reference.embedder_name)
        self.cache = VectorCache(cache_path(self.embedder))

    def features(self, cards: Sequence[dict], _metiers: Sequence[str] = ()) -> np.ndarray:
        r = self.reference
        X = comprendre.design(cards, self.embedder, r.fiche, self.cache, r.texte)
        signals = np.array([prioriser.card_signals(c) for c in cards])
        return np.hstack([signals, prioriser.n_columns(r.models, X)])


def without(prefixes: Sequence[str]) -> Transform:
    """Met à zéro les colonnes dont le nom commence par un des préfixes : poids nul."""
    off = [n.startswith(tuple(prefixes)) for n in prioriser.PRIORITY_NAMES]

    def apply(F: np.ndarray) -> np.ndarray:
        return np.where(off, 0.0, F)

    return apply


def logit_actions(F: np.ndarray, eps: float = 0.01) -> np.ndarray:
    """Le logit des probabilités d'action, borné à [eps, 1 − eps] et ramené entre 0 et 1."""
    out = F.copy()
    p = np.clip(F[:, ACTIONS], eps, 1 - eps)
    out[:, ACTIONS] = (np.log(p / (1 - p)) / np.log((1 - eps) / eps) + 1) / 2
    return out


RETAINED = "sans_colonnes_douteuses"
VARIANTS: dict[str, Transform] = {
    RETAINED: without(DROPPED),
    "toutes_les_colonnes": lambda F: F,
    "logit_des_probabilites": lambda F: logit_actions(without(DROPPED)(F)),
    "sans_expediteur": without((*DROPPED, "mail:expediteur")),
    "sans_verbe_de_tache": without((*DROPPED, "tache:verbe")),
    "sans_urgence_ni_alerte": without((*DROPPED, "N:urgent", "N:sans_urgence", "N:alerte")),
}


def cv_margins(
    pairs: Sequence[prioriser.Pair], diffs: np.ndarray, l2: float, n_folds: int
) -> np.ndarray:
    """L'écart de score A − B de chaque paire, hors pli, sur les plis de `prioriser.validate`."""
    margin = np.zeros(len(pairs))
    for held in comprendre.metier_folds({p.metier for p in pairs}, n_folds):
        train = [n for n, p in enumerate(pairs) if p.metier not in held]
        test = [n for n, p in enumerate(pairs) if p.metier in held]
        beta = prioriser.fit_priority(diffs[train], [pairs[n].label for n in train], l2)
        margin[test] = diffs[test] @ beta
    return margin


def hits(pairs: Sequence[prioriser.Pair], margin: np.ndarray) -> np.ndarray:
    """1 si le score donne l'ordre de l'annotateur, par paire départagée (une égalité du score
    compte comme B, comme dans `prioriser`)."""
    return np.array(
        [
            float((m > 0) == (p.label == "A"))
            for p, m in zip(pairs, margin, strict=True)
            if p.label != "="
        ]
    )


def gap(a: np.ndarray, b: np.ndarray) -> dict:
    """L'écart d'accord a − b sur les mêmes paires, avec son intervalle apparié à 95 %."""
    return {"ecart": round(float((a - b).mean()), 4), "ic95": prioriser._ci(a - b)}


def n_margins(
    pairs: Sequence[prioriser.Pair],
    previous: Path | None,
    understanding: prioriser.Understanding | None,
) -> dict | None:
    """Les écarts hors pli de N (l2 de son modèle figé), calculés si `understanding` est donné,
    sinon repris du rapport précédent s'il porte sur les mêmes paires et le même N."""
    sha = comprendre._sha(comprendre.CANDIDATE_PATH)
    ids = [p.task_id for p in pairs]
    if understanding is not None:
        l2 = json.loads(prioriser.MODEL_PATH.read_text(encoding="utf-8"))["l2"]
        diffs = prioriser.pair_features(pairs, understanding)
        margin = cv_margins(pairs, diffs, l2, prioriser.PRIORITY_FOLDS)
        values = {i: round(float(m), 6) for i, m in zip(ids, margin, strict=True)}
        return {"candidat_n_sha256": sha, "l2": l2, "marges": values}
    if previous is None or not previous.exists():
        return None
    kept = json.loads(previous.read_text(encoding="utf-8")).get("n_hors_pli")
    same = kept and kept["candidat_n_sha256"] == sha and list(kept["marges"]) == ids
    return kept if same else None


def try_variants(
    pairs: Sequence[prioriser.Pair], F: np.ndarray, reference: np.ndarray, n_folds: int
) -> dict:
    """Chaque variante et chaque l2, hors pli, avec l'écart apparié à ce qui est retenu."""
    out: dict = {}
    for name, transform in VARIANTS.items():
        G = transform(F)
        out[name] = {}
        for l2 in EXTRA_L2:
            h = hits(pairs, cv_margins(pairs, G[0::2] - G[1::2], l2, n_folds))
            out[name][f"l2={l2:g}"] = {"accord": round(float(h.mean()), 4)} | {
                "contre_retenu": gap(h, reference)
            }
    return out


def column_support(pairs: Sequence[prioriser.Pair], F: np.ndarray, names: Sequence[str]) -> dict:
    """Ce que les paires disent d'une colonne de 0 ou 1 : nombre de cartes, et issue des paires
    dont une seule carte la porte."""
    out = {}
    for name in names:
        col = F[:, prioriser.PRIORITY_NAMES.index(name)]
        count = {"cartes": int(col.sum()), "gagnees": 0, "perdues": 0, "equivalentes": 0}
        for p, a, b in zip(pairs, col[0::2], col[1::2], strict=True):
            if a != b:
                won = (p.label == "A") == (a > b)
                count["equivalentes" if p.label == "=" else "gagnees" if won else "perdues"] += 1
        out[name] = count
    return out


def measure_frozen(
    pairs: Sequence[prioriser.Pair], model: dict, qwen: QwenFeatures, n: FrozenN | None
) -> dict:
    """Accord sur des paires gelées jugées par Théo : Qwen, règles, N figé et son M8."""
    report = prioriser.measure_pairs(pairs, model, qwen)  # type: ignore[arg-type]
    if n is None:
        return report
    cards = [c for p in pairs for c in p.cards]

    def margins(m: dict, F: np.ndarray) -> np.ndarray:
        score = prioriser.model_score(m, F)
        return score[0::2] - score[1::2]

    n_model = json.loads(prioriser.MODEL_PATH.read_text(encoding="utf-8"))
    h_q = hits(pairs, margins(model, qwen.features(cards)))
    h_n = hits(pairs, margins(n_model, n.features(cards)))
    return report | {
        "accord_n": round(float(h_n.mean()), 4),
        "accord_n_ic95": prioriser._ci(h_n),
        "qwen_moins_n": gap(h_q, h_n),
    }


def _write(path: Path, data: dict) -> None:
    text = json.dumps(data, ensure_ascii=False, indent=1) + "\n"
    path.write_text(text, encoding="utf-8", newline="\n")


def apprendre(
    cache: Path | None = None,
    corpus: Path = jeux_m5.CORPUS,
    series: Path = SERIES,
    model_path: Path = MODEL_PATH,
    scale_path: Path = SCALE_PATH,
    report_path: Path = REPORT_PATH,
    pairs: Sequence[prioriser.Pair] | None = None,
    understanding: prioriser.Understanding | None = None,
    frozen: dict[str, str] = prioriser.FROZEN_PAIRS,
    n_folds: int = prioriser.PRIORITY_FOLDS,
    log: Log = lambda _: None,
) -> dict:
    """Apprend M8 sur les réponses de `cache`, écrit le modèle et l'échelle, puis la validation
    croisée et la mesure sur les paires gelées. Le choix (variante, l2) ne regarde que la
    validation croisée ; les jeux gelés sont lus après, pour le rapport."""
    qwen = QwenFeatures(cache)
    source = {
        "reponses": qwen.answers.path.name,
        "reponses_sha256": comprendre._sha(qwen.answers.path),
    }
    pairs = pairs if pairs is not None else prioriser.labeled_pairs(corpus, series)
    cards = [c for p in pairs for c in p.cards]
    raw = qwen.features(cards)
    F = VARIANTS[RETAINED](raw)
    diffs = F[0::2] - F[1::2]
    log(f"{len(pairs)} paires, réponses de {source['reponses']} : validation croisée…")
    cv, l2, beta = prioriser.validate(pairs, diffs, n_folds)
    model = {
        "noms": list(prioriser.PRIORITY_NAMES),
        "paires": len(pairs),
        "comprendre": comprendre_qwen.NAME,
        **source,
        "variante": RETAINED,
        "colonnes_ecartees": list(DROPPED),
        "modele": "bradley-terry",
        "l2": l2,
        "poids": [float(x) for x in beta],
    }
    _write(model_path, model)
    scale = {
        "cartes": len(cards),
        "modele_sha256": comprendre._sha(model_path),
        "centiles": [
            round(float(v), 6)
            for v in np.percentile(prioriser.model_score(model, F), np.arange(101))
        ],
    }
    _write(scale_path, scale)
    log(f"→ {model_path.name} (l2 = {l2:g}), {scale_path.name}")

    h = hits(pairs, cv_margins(pairs, diffs, l2, n_folds))
    n_cv = n_margins(pairs, report_path, understanding)
    report: dict = {
        "jeu": "paires d'entraînement jugées par Claude, hors pli par métier",
        **source,
        "modele": model_path.name,
        "modele_sha256": scale["modele_sha256"],
        "variante": RETAINED,
        "validation_croisee": cv,
    }
    if n_cv:
        h_n = hits(pairs, np.array([n_cv["marges"][p.task_id] for p in pairs]))
        report["n_contre_qwen"] = {
            "accord_n": round(float(h_n.mean()), 4),
            "accord_n_ic95": prioriser._ci(h_n),
            "qwen_moins_n": gap(h, h_n),
        }
    else:
        log("N hors pli absent du rapport précédent : relancer avec --avec-n pour l'écart")
    log("variantes et boosting…")
    report["variantes"] = try_variants(pairs, raw, h, n_folds)
    report["boosting"] = prioriser.compare(pairs, F[0::2], F[1::2], l2, n_folds)
    all_diffs = raw[0::2] - raw[1::2]
    full = prioriser.fit_priority(all_diffs, [p.label for p in pairs], l2)
    weights = dict(zip(prioriser.PRIORITY_NAMES, full, strict=True))
    support = column_support(pairs, raw, DROPPED)
    report["colonnes_ecartees"] = {
        c: {"poids_si_gardee": round(float(weights[c]), 3)} | support[c] for c in DROPPED
    }
    if frozen:
        report["jeux_geles"] = {}
        n = FrozenN()
        for label, name in frozen.items():
            log(f"{label} ({name})…")
            try:
                result = measure_frozen(
                    prioriser.frozen_pairs(name, series, corpus), model, qwen, n
                )
            except MissingAnswers as e:  # passe en cours : le modèle, lui, est déjà valide
                log(f"{label} non mesuré : {e}")
                result = {"non_mesure": str(e)}
            report["jeux_geles"][label] = {"serie": name} | result
    if n_cv:
        report["n_hors_pli"] = n_cv
    _write(report_path, report)
    log(f"→ {report_path.name}")
    return report


def main(argv: list[str]) -> int:
    sys.stdout.reconfigure(encoding="utf-8")  # type: ignore[union-attr]
    parser = argparse.ArgumentParser(prog="prioriser_qwen")
    parser.add_argument("--apprendre", action="store_true", required=True)
    parser.add_argument("--cache", type=Path, help="fichier de réponses (défaut : celui du brief)")
    parser.add_argument("--corpus", type=Path, default=jeux_m5.CORPUS, help="dossier mail-v8")
    parser.add_argument("--avec-n", action="store_true", help="recalcule N hors pli")
    args = parser.parse_args(argv)

    def log(line: str) -> None:
        print(line, flush=True)

    understanding = None
    if args.avec_n:
        # le corpus par gabarits est à côté de « llm » : <data>/llm/mail-v8
        corpora = {"gabarits": args.corpus.parents[1], "llm": args.corpus}
        understanding = prioriser.Understanding(corpora, log=log)
    report = apprendre(args.cache, args.corpus, understanding=understanding, log=log)
    hidden = ("n_hors_pli", "variantes")
    print(json.dumps({k: v for k, v in report.items() if k not in hidden}, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
