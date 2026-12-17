"""La compréhension de Qwen dans le brief (`ALLIANCE_COMPRENDRE=qwen`) : réponses lues dans un
cache de tmp_path, faux N, poids fabriqués. Jamais `~/.cache`, jamais le réseau."""

from __future__ import annotations

import json
from datetime import date
from pathlib import Path

import pytest

from contracts.models import Brief
from packages.analyse import generate_brief
from packages.analyse.aggregate.cases import group_into_cases
from packages.analyse.scoring import comprendre_qwen, learned
from packages.analyse.scoring.learned import (
    GENERATOR,
    QWEN_GENERATOR,
    SCORE_ENV,
    UNDERSTANDING_ENV,
    CardScore,
    best_of_cases,
    brief_cards,
)
from packages.analyse.scoring.ml.prioriser import PRIORITY_NAMES
from packages.analyse.scoring.ml.qwen4_ab import card_key
from packages.analyse.scoring.ml.selection import CachedScorer
from packages.analyse.tests.factories import OTHER_USER, USER, make_item
from packages.analyse.tests.test_learned_in_brief import (
    CAMILLE,
    NOW,
    SpyEmbedder,
    mail,
    scorer,
    scores,
)

DAY = date(2026, 10, 7)
WEIGHTS = {"N:decider": 3.0, "N:repondre": 2.0, "N:urgent": 1.0, "N:alerte": 4.0}
QWEN = comprendre_qwen.NAME


def answer(item, action: str = "decider", items=None, **fields) -> dict:
    """La réponse de Qwen à la carte de `item`, telle qu'une passe l'écrit."""
    items = items or [item]
    _, elements, cards = brief_cards(group_into_cases(items), items, item.owner_user_id, NOW)
    card = cards[[e.item_id for e in elements].index(item.item_id)]
    return {
        "task_id": f"int-{card_key('', card)[:20]}",
        "action": action,
        "p_action": {action: 1.0},
        "urgence": "normal",
        "alerte": "non",
        "brut": "BRUT-A-NE-PAS-MONTRER",
    } | fields


def write(path: Path, *answers: dict, tail: str = "") -> Path:
    path.write_text("".join(json.dumps(a) + "\n" for a in answers) + tail, encoding="utf-8")
    return path


class LoadedN:
    """Remplace `_default_scorer` : compte les chargements de N et garde les textes lus."""

    def __init__(self) -> None:
        self.loads, self.spy, self.broken = 0, SpyEmbedder(), False

    def __call__(self):
        self.loads += 1
        if self.broken:
            raise RuntimeError("MiniLM introuvable")
        return scorer(self.spy)


@pytest.fixture
def n_model(monkeypatch: pytest.MonkeyPatch) -> LoadedN:
    fake = LoadedN()
    monkeypatch.setattr(learned, "_default_scorer", fake)
    return fake


@pytest.fixture
def cache(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, n_model: LoadedN) -> Path:
    """Mode qwen, poids et échelle fabriqués ; rend le fichier de réponses (à écrire)."""
    model, scale = tmp_path / "modele.json", tmp_path / "echelle.json"
    poids = [WEIGHTS.get(name, 0.0) for name in PRIORITY_NAMES]
    model.write_text(
        json.dumps({"modele": "bradley-terry", "noms": PRIORITY_NAMES, "poids": poids}),
        encoding="utf-8",
    )
    scale.write_text(json.dumps({"centiles": [n / 20 for n in range(101)]}), encoding="utf-8")
    monkeypatch.setattr(comprendre_qwen, "MODEL_PATH", model)
    monkeypatch.setattr(comprendre_qwen, "SCALE_PATH", scale)
    monkeypatch.setenv(comprendre_qwen.CACHE_FILE_ENV, str(tmp_path / "reponses.jsonl"))
    monkeypatch.setenv(UNDERSTANDING_ENV, "qwen")
    monkeypatch.delenv(SCORE_ENV, raising=False)  # conftest le met à « regles »
    return tmp_path / "reponses.jsonl"


def brief_of(*items) -> Brief:
    """Le brief du jour, relu par le contrat."""
    brief = generate_brief(list(items), USER, DAY, now=NOW)
    return Brief.model_validate_json(brief.model_dump_json())


def entries(brief: Brief) -> list:
    return [e for s in brief.sections for e in s.entries]


# --- tout en cache, journée mixte --------------------------------------------------------------


def test_a_fully_cached_day_never_loads_n(cache: Path, n_model: LoadedN) -> None:
    ask, info = mail("m1", "Planning"), mail("m2", "Compte rendu")
    write(cache, answer(ask, urgence="urgent"), answer(info, "informer"))

    brief = brief_of(ask, info)

    assert n_model.loads == 0 and brief.warnings == []
    assert (brief.generator.llm, brief.generator.llm_version) == (QWEN_GENERATOR, QWEN)
    first = entries(brief)[0]
    assert first.source_item_ids == [ask.item_id] and first.priority_score == 80  # 3 + 1 sur 5
    assert first.priority_reasons == ["décision ou validation attendue", "ton urgent"]
    assert first.recommended_action and first.recommended_action.endswith("Planning")
    assert "BRUT" not in brief.model_dump_json()


def test_an_alert_comes_from_the_answer(cache: Path) -> None:
    alert, ask = mail("m1", "Connexion inhabituelle"), mail("m2", "Planning")
    write(cache, answer(alert, "informer", alerte="oui"), answer(ask, urgence="urgent"))

    first = entries(brief_of(alert, ask))[0]

    assert first.source_item_ids == [alert.item_id] and first.priority_score == 100


def test_a_mixed_day_scores_the_missing_cards_with_n(cache: Path, n_model: LoadedN) -> None:
    ask, other = mail("m1", "Planning"), mail("m2", "Pouvez-vous regarder ?")
    write(cache, answer(ask))
    items = [ask, other]

    scored, warning = learned.learned_case_scores(group_into_cases(items), items, USER, NOW)
    brief = brief_of(*items)

    by_item = {s.best_item_id: s for s in scored.values()}
    assert (by_item[ask.item_id].model, by_item[other.item_id].model) == (QWEN, "espion")
    assert by_item[other.item_id] == next(iter(scores([other]).values()))  # poids et échelle de N
    assert not any("Planning" in text for text in n_model.spy.texts)  # N ne lit que le manque
    assert warning == "1 carte sur 2 sans réponse de Qwen : notée par N"
    assert brief.warnings == [warning]
    assert (brief.generator.llm, brief.generator.llm_version) == (QWEN_GENERATOR, QWEN)


def test_raw_scores_are_only_compared_within_one_model() -> None:
    a, b = mail("m1", "Dossier 2026-1111 : A"), mail("m2", "Dossier 2026-1111 : B")
    (case,) = cases = group_into_cases([a, b])

    def best(model_b: str) -> str:
        scored = {
            a.item_id: CardScore(9.0, 40.0, [], QWEN, "rien", False),
            b.item_id: CardScore(1.0, 60.0, [], model_b, "rien", False),
        }
        return best_of_cases(cases, {case.case_id: [a, b]}, scored)[case.case_id].best_item_id

    assert best("espion") == b.item_id  # échelles différentes : le centile décide
    assert best(QWEN) == a.item_id


def test_a_changed_word_loses_the_answer(cache: Path) -> None:
    write(cache, answer(mail("m1", "Valider le planning")))

    brief = brief_of(mail("m1", "Valider le budget"))

    assert brief.warnings == ["1 carte sur 1 sans réponse de Qwen : notée par N"]
    assert brief.generator.llm == GENERATOR  # aucun élément noté par Qwen : repli complet


def test_a_day_without_anything_to_score_is_not_a_fallback(cache: Path, n_model) -> None:
    write(cache, answer(mail("m1", "Planning")))
    old = mail("m2", "Ancien", is_read=True, created_at="2026-09-20T10:00:00+02:00")

    brief = brief_of(old)

    assert n_model.loads == 0 and entries(brief) == []
    assert (brief.generator.llm, brief.generator.llm_version) == (QWEN_GENERATOR, None)


# --- replis ------------------------------------------------------------------------------------


@pytest.mark.parametrize("content", [None, "", "pas du JSON\n", "3\n"])
def test_an_unusable_cache_falls_back_to_n(cache: Path, content: str | None) -> None:
    if content is not None:
        cache.write_text(content, encoding="utf-8")
    ask = mail("m1", "Merci de valider")

    brief = brief_of(ask)

    (expected,) = scores([ask]).values()
    assert entries(brief)[0].priority_score == expected.score
    assert (brief.generator.llm, brief.generator.llm_version) == (GENERATOR, "espion")
    (warning,) = brief.warnings
    assert warning.startswith("réponses de Qwen indisponibles") and "repli sur N" in warning


def test_missing_or_foreign_weights_fall_back_to_n(cache: Path) -> None:
    ask = mail("m1", "Merci de valider")
    write(cache, answer(ask))
    wrong = {"modele": "bradley-terry", "noms": ["autre"], "poids": [1.0]}
    comprendre_qwen.MODEL_PATH.write_text(json.dumps(wrong), encoding="utf-8")
    foreign = brief_of(ask)
    comprendre_qwen.MODEL_PATH.unlink()
    missing = brief_of(ask)

    assert "ValueError" in foreign.warnings[0] and "FileNotFoundError" in missing.warnings[0]
    assert foreign.generator.llm == missing.generator.llm == GENERATOR


def test_without_qwen_nor_n_the_rules_score(cache: Path, n_model: LoadedN) -> None:
    n_model.broken = True

    brief = brief_of(mail("m1", "Merci de valider"))

    assert brief.generator.llm == "rules" and entries(brief)
    (warning,) = brief.warnings
    assert "réponses de Qwen indisponibles" in warning and "score par règles" in warning


def test_a_partial_cache_without_n_gives_the_rules(cache: Path, n_model: LoadedN) -> None:
    n_model.broken = True
    ask, other = mail("m1", "Planning"), mail("m2", "Budget")
    write(cache, answer(ask))

    brief = brief_of(ask, other)

    assert brief.generator.llm == "rules"
    assert {i for e in entries(brief) for i in e.source_item_ids} == {ask.item_id, other.item_id}
    (warning,) = brief.warnings
    assert "1 carte sur 2 sans réponse de Qwen" in warning and "score par règles" in warning


def test_a_failure_while_scoring_with_qwen_falls_back_to_n(cache: Path, monkeypatch) -> None:
    ask = mail("m1", "Merci de valider")
    write(cache, answer(ask))
    monkeypatch.setattr(comprendre_qwen, "qwen_columns", lambda answers: 1 / 0)

    brief = brief_of(ask)

    assert brief.generator.llm == GENERATOR
    assert brief.warnings == ["réponses de Qwen indisponibles (ZeroDivisionError) : repli sur N"]


# --- réglages ----------------------------------------------------------------------------------


def test_explicit_rules_win_over_qwen(cache: Path, monkeypatch, n_model: LoadedN) -> None:
    ask = mail("m1", "Planning")
    write(cache, answer(ask))
    monkeypatch.setenv(SCORE_ENV, "regles")

    brief = brief_of(ask)

    assert brief.generator.llm == "rules" and brief.warnings == [] and n_model.loads == 0


@pytest.mark.parametrize(("value", "warned"), [("n", False), ("", False), ("gpt", True)])
def test_other_values_behave_like_n(cache: Path, monkeypatch, value: str, warned: bool) -> None:
    ask = mail("m1", "Merci de valider")
    write(cache, answer(ask))
    monkeypatch.setenv(UNDERSTANDING_ENV, value)
    by_default = brief_of(ask)
    monkeypatch.setenv(SCORE_ENV, "appris")
    asked = brief_of(ask)

    assert (by_default.generator.llm, asked.generator.llm) == ("rules", GENERATOR)
    for brief in (by_default, asked):
        assert len(brief.warnings) == warned
        assert all("'gpt' inconnu" in w for w in brief.warnings)


def test_the_cache_file_can_be_chosen(cache: Path, tmp_path: Path, monkeypatch) -> None:
    ask = mail("m1", "Planning")
    write(cache, answer(ask))
    write(tmp_path / "autre.jsonl", answer(ask, "informer"))
    before = entries(brief_of(ask))[0].priority_score
    monkeypatch.setenv(comprendre_qwen.CACHE_FILE_ENV, str(tmp_path / "autre.jsonl"))

    assert before == 60 and entries(brief_of(ask))[0].priority_score < before


def test_a_growing_file_is_read_again(cache: Path, n_model: LoadedN) -> None:
    ask, other = mail("m1", "Planning"), mail("m2", "Budget")
    write(cache, answer(ask))
    assert brief_of(ask, other).warnings
    with cache.open("a", encoding="utf-8") as file:
        file.write(json.dumps(answer(other)) + "\n")

    assert brief_of(ask, other).warnings == []


# --- lecture du fichier, isolation -------------------------------------------------------------


def test_bad_lines_are_skipped_and_the_last_valid_answer_wins(cache: Path) -> None:
    ask = mail("m1", "Planning")
    good = answer(ask, "repondre")
    write(
        cache,
        answer(ask),
        good,
        good | {"erreur": "délai dépassé"},
        good | {"action": "danser"},
        good | {"p_action": {"repondre": float("nan")}},
        good | {"p_action": "0,9"},
        tail=json.dumps(good | {"action": "decider"})[:60],
    )

    assert comprendre_qwen.QwenAnswers(cache).by_task == {good["task_id"]: good}


def test_a_line_cut_inside_a_character_does_not_lose_the_file(cache: Path) -> None:
    good = answer(mail("m1", "Planning"))
    cache.write_bytes(json.dumps(good).encode() + b'\n{"task_id": "\xc3')

    assert comprendre_qwen.QwenAnswers(cache).by_task == {good["task_id"]: good}


def test_items_of_another_user_are_never_scored(cache: Path, n_model: LoadedN) -> None:
    mine = mail("m1", "Planning")
    other = mail("x1", "Secret", owner_user_id=OTHER_USER)
    write(cache, answer(mine), answer(other))
    items = [mine, other]

    scored, warning = learned.learned_case_scores(group_into_cases(items), items, USER, NOW)

    assert {s.best_item_id for s in scored.values()} == {mine.item_id}
    assert warning is None and n_model.loads == 0
    assert "Secret" not in brief_of(*items).model_dump_json()


def test_a_wrapped_scorer_keeps_the_warning_and_the_label(cache: Path, n_model: LoadedN) -> None:
    ask, other = mail("m1", "Planning"), mail("m2", "Budget")
    write(cache, answer(ask))
    wrapped = CachedScorer(learned._current_qwen())  # type: ignore[arg-type]

    for _ in range(2):
        brief = generate_brief([ask, other], USER, DAY, now=NOW, scorer=wrapped)  # type: ignore[arg-type]
        assert brief.generator.llm == QWEN_GENERATOR
        assert brief.warnings == ["1 carte sur 2 sans réponse de Qwen : notée par N"]


# --- fenêtre du brief Qwen ---------------------------------------------------------------------


def test_an_old_read_mail_stays_only_if_qwen_sees_a_request(cache: Path, n_model: LoadedN) -> None:
    old = {"is_read": True, "created_at": "2026-10-02T09:00:00+02:00"}
    ask, info, unknown = (
        mail("m1", "Date d'expertise", **old),
        mail("m2", "Compte rendu", **old),
        mail("m3", "Jamais passé à Qwen", **old),
    )
    write(cache, *(_window_answer(i, a) for i, a in ((ask, "repondre"), (info, "informer"))))

    brief = brief_of(ask, info, unknown)

    assert [e.source_item_ids for e in entries(brief)] == [[ask.item_id]]
    assert n_model.loads == 0  # N ne rouvre pas un mail déjà lu


def test_an_old_request_is_closed_by_the_manager_s_reply_or_by_time() -> None:
    old = {"is_read": True, "thread_id": "fil-1"}
    ask = mail("m1", "Date d'expertise", created_at="2026-10-02T09:00:00+02:00", **old)
    reply = mail(
        "m2", "RE: Date d'expertise", CAMILLE, created_at="2026-10-02T11:00:00+02:00", **old
    )
    too_old = mail("m3", "Ancien", created_at="2026-09-20T09:00:00+02:00", **old)

    assert learned.qwen_window(ask, NOW, [ask], CAMILLE)
    assert not learned.qwen_window(ask, NOW, [ask, reply], CAMILLE)
    assert not learned.qwen_window(reply, NOW, [ask, reply], CAMILLE)
    assert not learned.qwen_window(too_old, NOW, [too_old], CAMILLE)


def test_only_today_s_meetings_are_shown() -> None:
    today, tomorrow = (
        make_item(
            "calendar", f"e{d}", start_at=f"2026-10-0{d}T15:00:00+02:00",
            end_at=f"2026-10-0{d}T16:00:00+02:00",
        )
        for d in (7, 8)
    )  # fmt: skip
    assert learned.qwen_window(today, NOW, [today], CAMILLE)
    assert learned.on_brief(tomorrow, NOW)
    assert not learned.qwen_window(tomorrow, NOW, [tomorrow], CAMILLE)


def _window_answer(item, action: str) -> dict:
    cards = brief_cards(group_into_cases([item]), [item], USER, NOW, shown=learned.qwen_window)[2]
    return {
        "task_id": f"int-{card_key('', cards[0])[:20]}",
        "action": action,
        "p_action": {action: 1.0},
        "urgence": "normal",
        "alerte": "non",
    }


def test_the_source_rules_replace_the_answer(tmp_path: Path) -> None:
    card = {"source": "file", "title": "Devis.docx", "when": "", "fields": [], "text": ""}
    path = write(
        tmp_path / "r.jsonl",
        {"task_id": f"int-{card_key('', card)[:20]}", "action": "decider", "urgence": "normal",
         "p_action": {"decider": 1.0}, "alerte": "non"},
    )  # fmt: skip
    (found,) = comprendre_qwen.QwenAnswers(path).get([card])
    assert found and found["action"] == "informer" and found["p_action"] == {"informer": 1.0}
