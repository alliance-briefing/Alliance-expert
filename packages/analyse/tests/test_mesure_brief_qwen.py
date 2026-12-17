"""Mesure du brief Qwen : écarts par journée, repli refusé, cartes qui manquent au cache."""

from __future__ import annotations

import json
from datetime import date
from types import SimpleNamespace

import pytest

from packages.analyse.scoring.learned import CaseScore
from packages.analyse.scoring.ml import mesure_brief_qwen as M
from packages.analyse.tests.factories import USER, make_mail


def _annotation(day: int = 7):
    expected = [
        SimpleNamespace(rank=r, item_ids=[f"mail:m{4 - r}"], section="actions") for r in (1, 2, 3)
    ]
    return SimpleNamespace(
        user_id=USER, date=date(2026, 10, day), annotator="x", must_include=expected,
        must_exclude=["mail:m4"],
    )  # fmt: skip


def _items(day: str, user: str):
    return [
        make_mail(f"m{n}", f"2026-10-06T1{n}:00:00+02:00", title=f"Sujet {n}") for n in range(1, 5)
    ]


class Perfect:
    def score_cases(self, cases, items, user, now):
        notes = {"mail:m1": 70, "mail:m2": 80, "mail:m3": 90, "mail:m4": 10}
        return {
            c.case_id: CaseScore(notes[c.items[0].item_id], ["r"], c.items[0].item_id, "x")
            for c in cases
        }


class Broken:
    def score_cases(self, *args):
        raise RuntimeError("panne")


def test_a_perfect_brief_beats_the_rules() -> None:
    report = M.comparer({"a": _annotation()}, {"regles": None, "Qwen": Perfect()}, _items)
    best, rules = report["briefs"]["Qwen"], report["briefs"]["regles"]
    assert best["ndcg5"] == 1.0 and best["rappel7"] == 1.0 and best["fautes"] == 0
    assert rules["fautes"] == 1 and rules["ndcg5"] < 1.0
    assert best["ecart_regles_ic95"]["ndcg5"][0] > 0


def test_a_brief_fallen_back_to_rules_is_not_measured() -> None:
    with pytest.raises(ValueError, match="repli sur les règles"):
        M.comparer({"a": _annotation()}, {"Qwen": Broken()}, _items)


def test_two_annotators_of_one_day_count_as_one_day() -> None:
    assert M.gap_ci([0.5, 0.1], ["j1", "j1"]) == [0.3, 0.3]


def test_the_missing_cards_are_those_without_an_answer(tmp_path, monkeypatch) -> None:
    rows = [{"task_id": "int-a", "card": {}}, {"task_id": "int-b", "card": {}}]
    monkeypatch.setattr(M, "brief_rows", lambda days: rows)
    cache = tmp_path / "c.jsonl"
    cache.write_text(
        json.dumps({"task_id": "int-a", "action": "rien", "urgence": "normal", "alerte": "non"}),
        encoding="utf-8",
    )
    assert M.manquantes(cache, ["2026-10-05"]) == [rows[1]]


def test_the_ceiling_is_one_annotator_against_the_other() -> None:
    a, b = _annotation(), _annotation()
    assert M.annotator_ceiling({"a": a, "b": b}) == {
        "comparaisons": 2, "ndcg5": 1.0, "rappel7": 1.0, "precision7": 1.0,
    }  # fmt: skip
    b.must_include = b.must_include[:1]
    assert M.annotator_ceiling({"a": a, "b": b})["rappel7"] == pytest.approx(0.6667, abs=1e-4)
    assert M.annotator_ceiling({"a": a}) == {}
