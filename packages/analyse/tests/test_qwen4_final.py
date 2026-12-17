"""Système final Qwen4 : consigne, règles par source, jeu figé et lecture unique."""

import json

import pytest

from packages.analyse.scoring.ml import comprendre as C
from packages.analyse.scoring.ml import qwen4_ab as AB
from packages.analyse.scoring.ml import qwen4_final as F


def test_consigne_complete_sans_marque_de_lecteur() -> None:
    v5, v4 = F.systeme("V5"), F.systeme("V4")
    assert "(net" not in v5 and "**rien**" not in v5 and "**7** (Rien)" in v5
    assert v5.index("## Alerte") < v5.index("## Exemples") < v5.index("## Format de réponse")
    assert v4.index("## Exemples") < v4.index("## Précisions") < v4.index("## Format de réponse")
    with pytest.raises(ValueError, match="plus envoyée"):
        F.systeme("V3")


@pytest.mark.parametrize(
    ("source", "fields", "attendu"),
    [
        ("file", [["Modifié par", "vous"]], "rien"),
        ("file", [["Modifié par", "Hugo Petit"]], "informer"),
        ("mail", [["De", "vous"]], "rien"),
        ("mail", [["De", "Hugo Petit"]], "faire"),
        ("calendar", [["Organisateur", "vous"]], "faire"),
    ],
)
def test_regles_par_source(source: str, fields: list, attendu: str) -> None:
    assert F.action({"source": source, "fields": fields}, {"action": "faire"}) == attendu


def test_sans_reponse() -> None:
    assert F.action({"source": "task", "fields": []}, None) is None


def test_jeu_final_fige() -> None:
    rows = AB._read_jsonl(C.SERIES / f"{F.CARTES}.jsonl")
    labels = AB._read_jsonl(C.SERIES / f"{F.CARTES}_claude.jsonl")
    assert [r["task_id"] for r in rows] == [t["task_id"] for t in labels]
    assert len(rows) == 390 and {t["action"] for t in labels} == set(C.ACTIONS)
    familles = [t["famille"] for t in labels]
    assert max(familles.count(f) for f in set(familles)) <= 3


def _reponses(tmp_path, faux: int = 0) -> list[dict]:
    labels = AB._read_jsonl(C.SERIES / f"{F.CARTES}_claude.jsonl")
    for cle in (f"{F.RETENUE}_final", "V2_final"):
        text = "".join(
            json.dumps({"task_id": t["task_id"], "action": "rien" if i < faux else t["action"]})
            + "\n"
            for i, t in enumerate(labels)
        )
        (tmp_path / f"{F.SERIES[cle]}_b7.jsonl").write_text(text, encoding="utf-8")
    return labels


def test_lecture_unique(tmp_path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(F, "TIRAGES", 20)
    monkeypatch.setattr(F.ic_familles, "__defaults__", (20,))
    _reponses(tmp_path)
    path = tmp_path / "rapport.json"
    report = F.mesurer_final(tmp_path, path)
    tout = report["mesures"]["systeme"]["tout"]
    assert tout["7 classes"]["f1_macro"] == 1.0 and report["erreurs"] == []
    assert report["retenu"] == f"{F.RETENUE} et règles"
    with pytest.raises(ValueError, match="déjà lu"):
        F.mesurer_final(tmp_path, path)


def test_reponse_manquante_refusee(tmp_path) -> None:
    with pytest.raises(ValueError, match="à classer"):
        F.mesurer_final(tmp_path, tmp_path / "rapport.json")


def test_passes_et_ligne_de_commande(tmp_path, monkeypatch: pytest.MonkeyPatch) -> None:
    vus = []

    def classer(nom, out, system, **kw):
        vus.append((nom, "## Précisions" in system))
        return {"a_relancer": 0}

    monkeypatch.setattr(F.AB, "classer", classer)
    assert F.main(["--classer", "V4_final"]) == 0
    assert F.main(["--classer", "V2_final"]) == 0
    assert vus == [("consigne_v4_final", True), ("consigne_v2_final", False)]
    monkeypatch.setattr(F.K, "integrer", lambda **kw: {"g": {"a_relancer": kw["minutes"]}})
    assert F.main(["--classer", "V4_integration", "5"]) == 1
    assert F.main([]) == 2
