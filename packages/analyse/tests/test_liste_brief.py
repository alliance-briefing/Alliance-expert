"""La liste de Qwen sur la journée entière : message, réponse, cache et passe."""

from __future__ import annotations

import argparse
import re

import pytest

from packages.analyse.scoring.ml import liste_brief as L
from packages.analyse.scoring.ml import qwen4_consignes
from packages.analyse.tests.factories import make_mail
from packages.analyse.tests.test_learned_in_brief import NOW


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
