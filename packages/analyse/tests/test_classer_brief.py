"""Classement du brief réajusté sur des journées : signaux du guide, apprentissage, échelle."""

from __future__ import annotations

import json
from collections import Counter
from types import SimpleNamespace

import numpy as np
import pytest

from packages.analyse.scoring import learned
from packages.analyse.scoring.ml import classer_brief as B
from packages.analyse.scoring.ml import signaux_brief as S
from packages.analyse.tests.factories import make_item, make_task
from packages.analyse.tests.test_comprendre_qwen import (
    answer,
    brief_of,
    cache,
    entries,
    n_model,
    write,
)
from packages.analyse.tests.test_learned_in_brief import CAMILLE, NOW, mail

__all__ = ["cache", "n_model"]  # fixtures


def _signals(item, action="repondre", sender="Kevin Barbier, client", case=None) -> dict:
    card = {"fields": [["De", sender], ["À", "vous (destinataire direct)"]]}
    values = S.signals(item, card, action, case or [item], Counter(), CAMILLE, NOW)
    return {n: v for n, v in zip(S.SIGNALS, values, strict=True) if v}


def test_an_open_client_request_says_why_it_matters() -> None:
    item = mail(
        "m1",
        "Mon dossier",
        created_at="2026-10-05T09:00:00+02:00",
        snippet="Je n'ai aucune nouvelle, je vais prendre un avocat. Répondez avant le 6 octobre.",
    )
    found = _signals(item)
    assert {"demande:client", "demande:menace", "demande:relance"} <= set(found)
    assert found["demande:delai_depasse"] == 1.0
    assert 0 < found["demande:anciennete"] < 1


def test_a_mail_without_a_request_has_no_request_signal() -> None:
    item = mail(
        "m1", "Pour information", snippet="La réclamation est close, aucune réponse attendue."
    )
    assert not any(n.startswith("demande:") for n in _signals(item, "informer"))


def test_a_meeting_alone_is_not_a_meeting_with_someone() -> None:
    def meeting(*people):
        return make_item(
            "calendar", "e1", title="Point", start_at="2026-10-07T15:00:00+02:00",
            end_at="2026-10-07T16:00:00+02:00",
            participants=[{"name": "x", "email": p, "role": "attendee"} for p in people],
        )  # fmt: skip

    assert "reunion:seul" in _signals(meeting(CAMILLE), "preparer")
    assert "reunion:seul" not in _signals(meeting(CAMILLE, "a@x.test"), "preparer")


def test_a_late_report_is_marked_with_its_delay() -> None:
    task = make_task("t1", "2026-10-05T12:00:00+02:00", title="Relire et signer le rapport")
    found = _signals(task, "relire")
    assert found["tache:relire_retard"] == 1.0 and 0 < found["tache:anciennete_retard"] < 1


def _day(scores: dict[str, float], column: str = "demande:client") -> B.Day:
    X = np.zeros((len(scores), len(B.NAMES)))
    X[:, B.NAMES.index(column)] = list(scores.values())
    return B.Day(list(scores), X, {f"c-{i}": [i] for i in scores})


def test_the_ranking_learns_what_the_annotator_keeps() -> None:
    day = _day({"a": 1.0, "b": 0.0, "c": 0.0, "d": 1.0, "e": 0.0})
    kept = SimpleNamespace(
        must_include=[
            SimpleNamespace(rank=1, item_ids=["a"]),
            SimpleNamespace(rank=2, item_ids=["d", "absent"]),
        ]
    )
    beta = B.fit([day], [kept])
    slope, constant = B.calibrate([day], [kept], beta)
    p = B.probability(day.X @ beta, {"pente": slope, "constante": constant})
    assert beta[B.NAMES.index("demande:client")] > 0
    assert p[0] > 50 > p[1] and p[0] == p[3]


def test_the_model_in_the_repository_matches_the_code(tmp_path) -> None:
    model = B.load_model()
    assert not set(model["journees"]) & {
        p.name[:10] for p in (B.TUNING.parent / "test").glob("*.json")
    }  # jamais une journée de test
    path = tmp_path / "m.json"
    path.write_text(json.dumps(model | {"noms": ["autre"]}), encoding="utf-8")
    with pytest.raises(ValueError, match="autres colonnes"):
        B.load_model(path)


def test_the_brief_follows_the_ranking(cache, monkeypatch) -> None:
    client = mail("m1", "Aucune nouvelle de mon dossier, je saisis un avocat")
    plain = mail("m2", "Planning")
    write(cache, answer(client, "repondre"), answer(plain, "decider"))
    assert entries(brief_of(client, plain))[0].source_item_ids == [plain.item_id]

    weights = [5.0 if n == "demande:menace" else 0.0 for n in B.NAMES]
    ranking = {"noms": B.NAMES, "poids": weights, "pente": 1.0, "constante": -1.0}
    monkeypatch.setattr(learned, "_load_ranking", lambda: ranking)
    learned._qwen_scorer.cache_clear()
    first = entries(brief_of(client, plain))[0]
    assert first.source_item_ids == [client.item_id]
    assert first.priority_reasons[0] == "réclamation ou litige"
    assert first.priority_score == 98  # 1 / (1 + e^-4)
