"""La liste de Qwen sur la journée entière : message, réponse, cache, passe et brief."""

from __future__ import annotations

import argparse
import json
import re

import pytest

from packages.analyse.scoring import learned
from packages.analyse.scoring.ml import classer_brief as B
from packages.analyse.scoring.ml import liste_brief as L
from packages.analyse.scoring.ml import qwen4_consignes
from packages.analyse.tests.factories import make_mail
from packages.analyse.tests.test_comprendre_qwen import (
    answer,
    brief_of,
    cache,
    entries,
    n_model,
    write,
)
from packages.analyse.tests.test_learned_in_brief import NOW, mail

__all__ = ["cache", "n_model"]  # fixtures


def _demande(scores: dict[str, float], per_case: int = 1) -> L.Demande:
    to_score = {
        c: [make_mail(f"{c}-{n}", "2026-10-06T10:00:00+02:00") for n in range(per_case)]
        for c in scores
    }
    ids = {i.item_id: c for c, its in to_score.items() for i in its}
    cards = {
        i: {"source": "mail", "title": c, "when": "hier", "fields": [], "text": "x " * 400}
        for i, c in ids.items()
    }
    return L.demande(
        to_score, cards, dict.fromkeys(ids, "faire"), {i: scores[c] for i, c in ids.items()}, NOW
    )


def test_the_best_cases_are_shown_in_a_neutral_order() -> None:
    scores = {f"c{n:02}": float(n) for n in range(30)}
    asked = _demande(scores)
    assert asked.affaires == tuple(sorted(scores)[-L.CANDIDATS :])  # par case_id, pas par score
    assert "### Affaire 25" in asked.message and "### Affaire 26" not in asked.message
    assert asked.message == _demande(scores).message
    assert max(len(line) for line in asked.message.splitlines()) < L.TEXTE + 20


def test_a_large_case_says_how_much_is_left_out() -> None:
    assert "(et 2 autre(s) élément(s))" in _demande({"a": 1.0}, per_case=L.ELEMENTS + 2).message


@pytest.mark.parametrize(
    ("content", "expected"),
    [
        ("3, 1, 2", [3, 1, 2]),
        ("je réfléchis\n**2,4,6**\n", [2, 4, 6]),
        ("1, 2, 2", None),
        ("1, 2", None),
        ("1, 2, 99", None),
        ("1,2,3,4,5,6,7,8", None),
        ("les affaires 1, 2, 3", None),
        ("", None),
    ],
)
def test_only_a_valid_last_line_is_read(content: str, expected: list[int] | None) -> None:
    assert L.lire_numeros(content, 10) == expected


def test_the_grammar_allows_three_to_seven_numbers() -> None:
    root = L.grammaire().splitlines()[0]
    assert len(re.findall(r"\bn\b", root)) == L.MAXIMUM
    assert root.count(")?") == L.MAXIMUM - L.MINIMUM


def test_a_pass_writes_each_answer_and_resumes(tmp_path, monkeypatch) -> None:
    bodies = []

    def post(args, body, timeout=600):
        bodies.append(body)
        if "panne" in body["messages"][1]["content"]:
            raise OSError("tunnel")
        return {"choices": [{"message": {"content": "1, 2, 3"}}]}

    monkeypatch.setattr(qwen4_consignes, "_post", post)
    rows = [{"jour": d, "message": d, "candidats": 5} for d in ("lundi", "panne")]
    args = argparse.Namespace(url="u", cle="k")

    for variante in L.VARIANTES:
        done = L.passer(rows, variante, args, folder=tmp_path, log=lambda _: None)
        assert done["valides"] == 1
        found = L.reponses(L.cache_file(variante, tmp_path))
        assert found == {L.cle(variante, "lundi"): [1, 2, 3]}
    assert "grammar" in bodies[0] and "grammar" not in bodies[-1]

    bodies.clear()
    L.passer(rows, "directe", args, folder=tmp_path, log=lambda _: None)
    assert [b["messages"][1]["content"] for b in bodies] == ["panne"]


def _ranking(names, weights: dict[str, float], constant: float) -> dict:
    return {
        "noms": list(names),
        "poids": [weights.get(n, 0.0) for n in names],
        "pente": 1.0,
        "constante": constant,
    }


def test_the_brief_follows_the_list_and_says_when_it_is_missing(
    cache, monkeypatch, tmp_path
) -> None:
    first, second = mail("m1", "Planning"), mail("m2", "Compte rendu")
    write(cache, answer(first), answer(second))
    base = _ranking(B.NAMES, {"M8": 1.0}, 2.0)
    listed = _ranking(B.LIST_NAMES, {"liste:rang": 10.0}, -5.0) | {"variante": "directe"}
    model = tmp_path / "liste.json"
    model.write_text(json.dumps(listed), encoding="utf-8")
    monkeypatch.setattr(learned, "_load_ranking", lambda: base)
    monkeypatch.setattr(B, "LIST_MODEL_PATH", model)
    seen: list[str] = []
    real = L.cle

    def spy(variante: str, message: str) -> str:
        seen.append(message)
        return real(variante, message)

    monkeypatch.setattr(L, "cle", spy)
    learned._qwen_scorer.cache_clear()
    assert learned.LIST_MISSING in brief_of(first, second).warnings

    number = 1 + seen[-1].split("### Affaire")[1:].index(
        next(b for b in seen[-1].split("### Affaire")[1:] if "Compte rendu" in b)
    )
    line = {"cle": real("directe", seen[-1]), "numeros": [number]}
    L.cache_file("directe", cache.parent).write_text(json.dumps(line) + "\n", encoding="utf-8")
    learned._qwen_scorer.cache_clear()
    brief = brief_of(first, second)
    assert brief.warnings == []
    assert entries(brief)[0].source_item_ids == [second.item_id]
