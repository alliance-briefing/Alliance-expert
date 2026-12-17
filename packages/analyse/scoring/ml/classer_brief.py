"""Le classement du brief Qwen, réajusté sur des journées entières (17/12).

M8 a appris sur 300 paires du simulateur, carte contre carte. Ici, on apprend ce qu'un
annotateur retient dans une journée : chaque affaire retenue doit passer devant les affaires non
retenues du même jour, et les retenues suivent leur rang. Le score est linéaire : le score de
M8, la compréhension de Qwen, et les signaux du guide (`signaux_brief.py`). Il est ensuite ramené
sur 0-100 par une régression logistique : la probabilité qu'une affaire soit retenue. Le seuil de
50 de M9 veut donc dire « plus de chances d'y figurer que non ».

Appris sur les 18 journées `annotations/briefs/reglage`, validé en laissant 3 journées de côté à
chaque fois. Les 12 journées de test n'entrent jamais ici.

    python -m packages.analyse.scoring.ml.classer_brief --apprendre
"""

from __future__ import annotations

import json
import sys
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path

import numpy as np

from contracts.models import Item
from packages.analyse.aggregate.cases import Case
from packages.analyse.scoring import comprendre_qwen
from packages.analyse.scoring.ml import comprendre, liste_brief, prioriser, signaux_brief

MODEL_PATH = Path(__file__).with_name("classer_brief_modele.json")
REPORT_PATH = Path(__file__).with_name("classer_brief_validation.json")
LIST_MODEL_PATH = Path(__file__).with_name("classer_brief_liste_modele.json")
LIST_VARIANT = "directe"  # la variante retenue sur les journées de réglage
TUNING = comprendre.ANNOTATIONS / "briefs" / "reglage"
KEPT = tuple(
    n
    for n in prioriser.PRIORITY_NAMES
    if n.startswith(("N:", "source=")) or n in ("tache:en_retard", "mail:non_lu")
)
NAMES = ("M8", *KEPT, *signaux_brief.SIGNALS)
LIST_NAMES = (*NAMES, "liste:retenue", "liste:rang")
_KEPT_AT = [prioriser.PRIORITY_NAMES.index(n) for n in KEPT]
M8_UNIT = 4.0  # ramène le score de M8 à l'échelle des autres colonnes (régularisation commune)
L2 = 1.0
L2_TRIED = (10.0, 3.0, 1.0, 0.3, 0.1)
HELD_OUT = 3  # journées consécutives laissées de côté à chaque pli
RANK_WEIGHT = 0.15  # une paire de deux affaires retenues, départagées par leur rang
DAY_WEIGHT = 20.0  # poids total des paires « retenue contre non retenue » d'une journée


@dataclass
class Day:
    """Une journée à classer : ses éléments, leurs colonnes, et les affaires qu'ils forment."""

    ids: list[str]
    X: np.ndarray
    cases: dict[str, list[str]]  # case_id → éléments notés


def columns(
    fiche: np.ndarray,
    m8: np.ndarray,
    elements: Sequence[Item],
    cards: Sequence[dict],
    actions: Sequence[str],
    cases: Sequence[Case],
    items: Sequence[Item],
    manager: str,
    now: datetime,
) -> np.ndarray:
    """Les colonnes de NAMES, une ligne par élément. `fiche` : celle de `PRIORITY_NAMES` ; `m8` :
    les poids de M8 sur cette fiche."""
    case_of = {i.item_id: c for c in cases for i in c.items}
    titles = signaux_brief.title_counts(items)
    extra = np.array(
        [
            signaux_brief.signals(i, c, a, case_of[i.item_id].items, titles, manager, now)
            for i, c, a in zip(elements, cards, actions, strict=True)
        ]
    )
    return np.hstack([(fiche @ m8 / M8_UNIT)[:, None], fiche[:, _KEPT_AT], extra])


def logistic(X: np.ndarray, y: np.ndarray, w: np.ndarray, l2: float, steps: int = 50) -> np.ndarray:
    """Régression logistique pondérée par la méthode de Newton, depuis zéro : déterministe."""
    beta = np.zeros(X.shape[1])
    for _ in range(steps):
        p = 1 / (1 + np.exp(-X @ beta))
        gradient = X.T @ ((p - y) * w) + l2 * beta
        hessian = (X * (w * p * (1 - p))[:, None]).T @ X + l2 * np.eye(len(beta))
        step = np.linalg.solve(hessian, gradient)
        beta -= step
        if np.abs(step).max() < 1e-8:
            break
    return beta


def _best(day: Day, score: np.ndarray) -> dict[str, int]:
    """La ligne du meilleur élément de chaque affaire."""
    row = {i: n for n, i in enumerate(day.ids)}
    return {c: max((row[i] for i in its), key=lambda n: score[n]) for c, its in day.cases.items()}


def fit(days: Sequence[Day], annotations: Sequence, l2: float = L2, rounds: int = 6) -> np.ndarray:
    """Les poids : l'élément qui représente une affaire dépend des poids, d'où les tours."""
    beta = np.zeros(days[0].X.shape[1])
    beta[0] = M8_UNIT  # départ : le classement de M8
    for _ in range(rounds):
        rows, weights = [], []
        for day, annotation in zip(days, annotations, strict=True):
            score = day.X @ beta
            best = _best(day, score)
            case_of = {i: c for c, its in day.cases.items() for i in its}
            rank: dict[str, int] = {}
            wanted = set()
            for e in annotation.must_include:
                found = {case_of[i] for i in e.item_ids if i in case_of}
                wanted |= found
                if found:
                    rank.setdefault(max(sorted(found), key=lambda c: score[best[c]]), e.rank)
            others = [c for c in best if c not in wanted]
            pairs = len(rank) * len(others) or 1
            for c, r in rank.items():
                rows += [day.X[best[c]] - day.X[best[o]] for o in others]
                weights += [DAY_WEIGHT / pairs] * len(others)
                lower = [o for o, s in rank.items() if r < s]
                rows += [day.X[best[c]] - day.X[best[o]] for o in lower]
                weights += [RANK_WEIGHT] * len(lower)
        beta = logistic(np.array(rows), np.ones(len(rows)), np.array(weights), l2)
    return beta


def calibrate(days: Sequence[Day], annotations: Sequence, beta: np.ndarray) -> tuple[float, float]:
    """(pente, constante) : du score à la probabilité que l'affaire soit retenue."""
    x, y = [], []
    for day, annotation in zip(days, annotations, strict=True):
        wanted = {i for e in annotation.must_include for i in e.item_ids}
        best = _best(day, day.X @ beta)
        for c, n in best.items():
            x.append([float(day.X[n] @ beta), 1.0])
            y.append(float(bool(wanted & set(day.cases[c]))))
    slope, constant = logistic(np.array(x), np.array(y), np.ones(len(y)), 1e-3)
    return float(slope), float(constant)


def probability(raw: np.ndarray, model: dict) -> np.ndarray:
    return 100 / (1 + np.exp(-(model["pente"] * raw + model["constante"])))


def load_model(path: Path = MODEL_PATH, names: tuple[str, ...] = NAMES) -> dict:
    """Le modèle, refusé s'il a été appris sur d'autres colonnes."""
    model = json.loads(path.read_text(encoding="utf-8"))
    if tuple(model["noms"]) != names or len(model["poids"]) != len(names):
        raise ValueError("classement du brief appris sur d'autres colonnes")
    return model


# --- apprentissage ---------------------------------------------------------------------------------


def apprendre(
    cache: Path | None = None, folder: Path = TUNING, log=print
) -> dict:  # pragma: no cover - lit le cache de réponses, hors du dépôt
    from contracts import demo_data
    from packages.analyse.brief import generate_brief
    from packages.analyse.scoring import learned
    from packages.analyse.scoring.ml.mesure_brief_qwen import METRICS, day_metrics, load_annotations

    cache = cache or comprendre_qwen.cache_file()
    annotations = load_annotations(folder)
    scorer = learned.QwenScorer(
        comprendre_qwen.QwenAnswers(cache),
        json.loads(comprendre_qwen.MODEL_PATH.read_text(encoding="utf-8")),
        json.loads(comprendre_qwen.SCALE_PATH.read_text(encoding="utf-8"))["centiles"],
        learned._default_scorer,
    )
    items = {n: demo_data.load_items(a.date.isoformat(), a.user_id) for n, a in annotations.items()}

    def days_of(chosen: learned.QwenScorer) -> dict[str, Day]:
        class Recorder:
            def score_cases(self, cases, its, user, now):
                self.day = chosen.day_columns(cases, its, user, now)
                return {}

        out = {}
        for n, a in annotations.items():
            recorder = Recorder()
            generate_brief(items[n], a.user_id, a.date, scorer=recorder)
            out[n] = recorder.day
        return out

    names = sorted(annotations)

    def learn(days: dict, chosen: Sequence[str], l2: float, columns_: tuple) -> dict:
        d, a = [days[n] for n in chosen], [annotations[n] for n in chosen]
        beta = fit(d, a, l2)
        slope, constant = calibrate(d, a, beta)
        return {
            "noms": list(columns_),
            "poids": beta.tolist(),
            "pente": slope,
            "constante": constant,
        }

    def measure(fold_scorer: Callable[[list[str]], learned.QwenScorer]) -> dict:
        rows = []
        for k in range(0, len(names), HELD_OUT):
            held = names[k : k + HELD_OUT]
            fold = fold_scorer([n for n in names if n not in held])
            for n in held:
                a = annotations[n]
                brief = generate_brief(items[n], a.user_id, a.date, scorer=fold)
                rows.append(day_metrics(brief, a))
        return {m: round(float(np.mean([r[m] for r in rows])), 4) for m in (*METRICS, "entrees")}

    days = days_of(scorer)
    tried = {
        f"sans liste, l2={l2:g}": measure(
            lambda train, l2=l2: scorer.with_ranking(learn(days, train, l2, NAMES))
        )
        for l2 in L2_TRIED
    }
    common = {
        "l2": L2,
        "journees": [n[:10] for n in names],
        "reponses": cache.name,
        "modele_m8_sha256": comprendre._sha(comprendre_qwen.MODEL_PATH),
    }
    model = learn(days, names, L2, NAMES) | common
    written = [(MODEL_PATH, model)]
    for variante in liste_brief.VARIANTES:
        answers = liste_brief.reponses(liste_brief.cache_file(variante, cache.parent))
        listed = scorer.with_ranking(model).with_list(answers, variante, None)
        list_days = days_of(listed)
        if any(d.X.shape[1] != len(LIST_NAMES) for d in list_days.values()):
            log(f"liste {variante} : des journées sans réponse, variante ignorée")
            continue
        for l2 in L2_TRIED:
            tried[f"liste {variante}, l2={l2:g}"] = measure(
                lambda train, l2=l2, v=variante, a=answers, d=list_days, s=listed: s.with_list(
                    a, v, learn(d, train, l2, LIST_NAMES)
                )
            )
        # La liste de Qwen prise telle quelle : seul son rang compte.
        alone = [0.0] * len(NAMES) + [10.0, 10.0]
        as_is = {"noms": list(LIST_NAMES), "poids": alone, "pente": 1.0, "constante": -5.0}
        tried[f"liste {variante} telle quelle"] = measure(
            lambda _, m=as_is, v=variante, a=answers, s=listed: s.with_list(a, v, m)
        )
        if variante == LIST_VARIANT:
            full = learn(list_days, names, L2, LIST_NAMES) | common | {"variante": variante}
            written.append((LIST_MODEL_PATH, full))
    report = {
        "jeu": "18 journées de réglage, annotées par Claude, hors pli (3 journées à la fois)",
        "retenu": f"liste {LIST_VARIANT}, l2={L2:g}" if len(written) > 1 else f"l2={L2:g}",
        "essais": tried,
        "poids": {
            path.name: dict(
                sorted(
                    ((n, round(w, 3)) for n, w in zip(m["noms"], m["poids"], strict=True)),
                    key=lambda x: -abs(x[1]),
                )
            )
            for path, m in written
        },
    }
    for path, data in (*written, (REPORT_PATH, report)):
        text = json.dumps(data, ensure_ascii=False, indent=1) + "\n"
        path.write_text(text, encoding="utf-8", newline="\n")
    log(json.dumps(tried, ensure_ascii=False, indent=1))
    return report


if __name__ == "__main__":  # pragma: no cover
    sys.stdout.reconfigure(encoding="utf-8")  # type: ignore[attr-defined]
    if sys.argv[1:] != ["--apprendre"]:
        sys.exit("usage : classer_brief --apprendre")
    apprendre()
