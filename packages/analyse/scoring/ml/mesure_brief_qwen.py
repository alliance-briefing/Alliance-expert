"""Le brief noté par Qwen contre le brief par règles et le brief noté par N, sur les journées
annotées par le lot 3, et la petite série de cartes qui manque au cache pour le faire.

Jeu : `eval/annotations/dev` (8 annotations, 6 journées de démo, deux annotateurs). Il est
petit et déjà lu (M9, audit du 17/12) : il sert à comparer des briefs, pas à prouver un gain.
Deux mesures : celles du lot 3 (`eval.metrics.score_day` : rappel et précision sur 7 entrées,
NDCG@5, fautes dans les 3 premières entrées) et celles de M9 (`selection.brief_metrics` :
NDCG@7, rappel sur tout le brief). L'intervalle rééchantillonne les journées, pas les
annotations : deux annotateurs d'une même journée jugent le même brief.

    python -m packages.analyse.scoring.ml.mesure_brief_qwen --mesurer [--cache F]
        [--annotations DOSSIER] [--rapport FICHIER]
    python -m packages.analyse.scoring.ml.mesure_brief_qwen --manquantes [--cache F]
    python -m packages.analyse.scoring.ml.mesure_brief_qwen --completer [--tout]  # serveur

`--completer` n'envoie que les cartes sans réponse des journées du lot 3 (avec `--tout`, de toute
la démo) et les ajoute au fichier choisi : ne pas le lancer pendant une autre passe qui écrit
dans ce fichier. Il reprend où il s'est arrêté.
"""

from __future__ import annotations

import argparse
import json
import sys
from collections.abc import Callable, Sequence
from datetime import datetime
from pathlib import Path
from types import SimpleNamespace

import numpy as np

from contracts import demo_data
from contracts.models import Brief, Item
from packages.analyse.brief import generate_brief
from packages.analyse.scoring import comprendre_qwen, learned

ANNOTATIONS = Path(__file__).resolve().parents[4] / "eval" / "annotations" / "dev"
COMPLEMENT = "brief_complement"
METRICS = ("ndcg5", "rappel7", "precision7", "ndcg7_m9", "rappel_m9")


def load_annotations(folder: Path = ANNOTATIONS) -> dict[str, object]:
    from eval.annotation import Annotation

    return {
        p.name: Annotation.model_validate_json(p.read_text(encoding="utf-8"))
        for p in sorted(folder.glob("*.json"))
    }


def day_metrics(brief: Brief, annotation) -> dict:
    """Les mesures d'un brief contre une annotation : celles du lot 3, puis celles de M9."""
    from eval.metrics import score_day
    from packages.analyse.scoring.ml.selection import brief_metrics

    lot3, m9 = score_day(brief, annotation), brief_metrics(brief, annotation)
    return {
        "ndcg5": lot3.ndcg,
        "rappel7": lot3.recall,
        "precision7": lot3.precision,
        "fautes_top3": lot3.faults_top,
        "fautes": len(lot3.faults),
        "ndcg7_m9": m9["ndcg7"],
        "rappel_m9": m9["rappel"],
        "entrees": lot3.entries,
    }


def gap_ci(gaps: Sequence[float], days: Sequence[str], draws: int = 2000) -> list[float]:
    """Intervalle à 95 % de l'écart moyen, journées entières rééchantillonnées."""
    rng = np.random.default_rng(0)
    by_day = [
        np.array([g for g, d in zip(gaps, days, strict=True) if d == x]) for x in sorted(set(days))
    ]
    means = [
        np.concatenate([by_day[k] for k in rng.integers(0, len(by_day), len(by_day))]).mean()
        for _ in range(draws)
    ]
    return [round(float(x), 4) for x in np.percentile(means, [2.5, 97.5])]


def annotator_ceiling(annotations: dict[str, object]) -> dict:
    """Ce qu'obtient un annotateur jugé contre l'autre, sur les journées annotées deux fois :
    sa liste tient lieu de brief, lue section par section comme un brief. Un modèle ne peut pas
    être beaucoup plus d'accord avec eux qu'ils ne le sont entre eux."""
    from contracts.models.brief import SECTION_ORDER
    from eval.metrics import match, ndcg

    by_day: dict[str, list] = {}
    for a in annotations.values():
        by_day.setdefault(a.date.isoformat(), []).append(a)
    rows = []
    for pair in by_day.values():
        for mine, other in ((a, b) for a in pair for b in pair if a is not b):
            order = sorted(
                mine.must_include, key=lambda e: (SECTION_ORDER.index(e.section), e.rank)
            )
            entries = [SimpleNamespace(source_item_ids=e.item_ids) for e in order]
            found = match(entries, other.must_include)
            hits = sum(f is not None for f in found)
            n = len(other.must_include)
            rows.append((ndcg(found, n), hits / n, hits / len(entries)))
    if not rows:
        return {}
    means = np.mean(rows, axis=0)
    names = ("ndcg5", "rappel7", "precision7")
    return {"comparaisons": len(rows)} | {
        k: round(float(v), 4) for k, v in zip(names, means, strict=True)
    }


def comparer(
    annotations: dict[str, object],
    scorers: dict[str, object],
    load_items: Callable[[str, str], list[Item]] = demo_data.load_items,
    reference: str = "regles",
) -> dict:
    """Chaque brief (`scorers` : nom → scoreur, None pour les règles) sur chaque annotation.
    Refuse un brief retombé sur les règles : il passerait pour un brief appris."""
    rows: dict[str, list[dict]] = {name: [] for name in scorers}
    warnings: dict[str, set[str]] = {name: set() for name in scorers}
    days = [a.date.isoformat() for a in annotations.values()]
    for name, scorer in scorers.items():
        for annotation, day in zip(annotations.values(), days, strict=True):
            items = load_items(day, annotation.user_id)
            brief = generate_brief(items, annotation.user_id, day, scorer=scorer)
            if scorer is not None and brief.generator.llm == "rules":
                raise ValueError(f"{name}, {day} : repli sur les règles ({brief.warnings})")
            rows[name].append(day_metrics(brief, annotation))
            warnings[name] |= {f"{day} : {w}" for w in brief.warnings}
    out: dict = {"annotations": len(annotations), "journees": len(set(days)), "briefs": {}}
    for name, scored in rows.items():
        entry: dict = {k: round(float(np.mean([r[k] for r in scored])), 4) for k in METRICS}
        entry["entrees"] = round(float(np.mean([r["entrees"] for r in scored])), 1)
        entry["annotations_avec_faute_top3"] = sum(r["fautes_top3"] > 0 for r in scored)
        entry["fautes"] = sum(r["fautes"] for r in scored)
        if name != reference and reference in rows:
            gaps = {
                k: [a[k] - b[k] for a, b in zip(scored, rows[reference], strict=True)]
                for k in METRICS
            }
            entry[f"ecart_{reference}_ic95"] = {
                k: [round(float(np.mean(g)), 4), gap_ci(g, days)] for k, g in gaps.items()
            }
        entry["warnings"] = sorted(warnings[name])
        entry["par_annotation"] = {
            a: {k: round(v, 3) for k, v in r.items()}
            for a, r in zip(annotations, scored, strict=True)
        }
        out["briefs"][name] = entry
    return out


# --- cartes que le brief lit et que le cache n'a pas ----------------------------------------------


class _Cards:
    """Un scoreur qui garde les cartes de la fenêtre de Qwen, sans rien noter."""

    def __init__(self) -> None:
        self.cards: list[dict] = []

    def score_cases(self, cases: Sequence, items: Sequence, user: str, now: datetime) -> dict:
        self.cards += learned.brief_cards(cases, items, user, now, shown=learned.qwen_window)[2]
        return {}


def brief_rows(days: Sequence[str]) -> list[dict]:
    """Toutes les cartes du brief Qwen pour ces journées de démo, chacune une fois."""
    from packages.analyse.scoring.ml.qwen4_ab import card_key

    recorder = _Cards()
    for day in days:
        generate_brief(demo_data.load_items(day), demo_data.DEFAULT_USER, day, scorer=recorder)
    return list(
        {
            task_id: {"task_id": task_id, "card": c}
            for c in recorder.cards
            for task_id in [f"int-{card_key('', c)[:20]}"]
        }.values()
    )


def manquantes(cache: Path, days: Sequence[str]) -> list[dict]:
    known = comprendre_qwen.QwenAnswers(cache).by_task
    return [r for r in brief_rows(days) if r["task_id"] not in known]


def lot3_days() -> list[str]:
    return sorted({a.date.isoformat() for a in load_annotations().values()})


def all_days() -> list[str]:
    """Les journées du lot 3 d'abord : une passe interrompue les a déjà servies."""
    first = lot3_days()
    return first + [d for d in demo_data.available_days() if d not in first]


def main(argv: Sequence[str] | None = None) -> int:
    sys.stdout.reconfigure(encoding="utf-8")  # type: ignore[attr-defined]
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    action = parser.add_mutually_exclusive_group(required=True)
    action.add_argument("--mesurer", action="store_true")
    action.add_argument("--manquantes", action="store_true")
    action.add_argument("--completer", action="store_true")
    parser.add_argument("--cache", type=Path, default=comprendre_qwen.cache_file())
    parser.add_argument("--tout", action="store_true", help="complète toute la démo")
    parser.add_argument("--annotations", type=Path, default=ANNOTATIONS, help="dossier du jeu")
    parser.add_argument("--rapport", type=Path, help="fichier JSON à écrire")
    args = parser.parse_args(argv)

    if args.manquantes:
        for name, days in (("journées du lot 3", lot3_days()), ("toute la démo", all_days())):
            print(f"{name} : {len(manquantes(args.cache, days))} cartes sans réponse")
        return 0
    if args.completer:
        from packages.analyse.scoring.ml import qwen4_ab as AB
        from packages.analyse.scoring.ml import qwen4_consignes, qwen4_final

        if args.cache.parent != AB.QWEN_DIR or not args.cache.name.endswith("_b7.jsonl"):
            parser.error(f"--completer écrit dans un fichier *_b7.jsonl de {AB.QWEN_DIR}")
        rows = manquantes(args.cache, all_days() if args.tout else lot3_days())
        (AB.QWEN_DIR / f"{COMPLEMENT}.jsonl").write_text(
            AB._jsonl(rows), encoding="utf-8", newline="\n"
        )
        out = args.cache.name.removesuffix("_b7.jsonl")
        variante = out.split("_")[1].upper()  # consigne_v4_integration → V4
        module = qwen4_final if variante in qwen4_final.VARIANTES else qwen4_consignes
        AB.classer(COMPLEMENT, sortie=out, system=module.systeme(variante))
        return 0

    annotations = load_annotations(args.annotations)
    scorers = {
        "regles": None,
        "N": learned.LearnedScorer(),
        "Qwen": learned.QwenScorer.load(args.cache, learned._default_scorer),
        "Qwen_sans_classement": learned.QwenScorer.load(
            args.cache, learned._default_scorer
        ).with_ranking(None),
    }
    report = {"cache": args.cache.name} | comparer(annotations, scorers)
    report |= {"jeu": args.annotations.name, "plafond_annotateurs": annotator_ceiling(annotations)}
    if args.rapport:
        args.rapport.write_text(
            json.dumps(report, ensure_ascii=False, indent=1) + "\n", encoding="utf-8", newline="\n"
        )
    print("plafond", json.dumps(report["plafond_annotateurs"]))
    for name, b in report["briefs"].items():
        print(
            name,
            json.dumps({k: v for k, v in b.items() if k != "par_annotation"}, ensure_ascii=False),
        )
    return 0


if __name__ == "__main__":
    sys.exit(main())
