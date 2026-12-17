"""Les essais de consigne Qwen4 : textes figés, consignes, clients R et A (faux serveur)."""

import argparse
import math

import pytest

from packages.analyse.scoring.ml import qwen4_consignes as K

ARGS = argparse.Namespace(url="http://x/v1", cle="cle-de-test", etiquettes="7")
ROW = {
    "task_id": "t1",
    "card": {"source": "mail", "title": "a", "when": "", "fields": [], "text": "b"},
}


def test_textes_figes_et_placement(monkeypatch: pytest.MonkeyPatch) -> None:
    K.verifier()
    monkeypatch.setattr(K.AB, "consigne", lambda: "guide\n\n## Format de réponse\nfin")
    s = K.systeme("V2")
    assert s.index("## Démarche") < s.index("## Exemples de réponses") < s.index("## Format")
    assert "## Démarche" not in K.systeme("R") and K.systeme("A") == K.ALERTE


def _reponse(content: str, token: str | None = None) -> dict:
    toks = [{"token": token, "top_logprobs": [{"token": token, "logprob": math.log(0.9)}]}]
    return {
        "choices": [
            {"message": {"content": content}, "logprobs": {"content": toks if token else []}}
        ]
    }


def test_client_reflexion(monkeypatch: pytest.MonkeyPatch) -> None:
    b7 = {"t1": {"action": "rien", "p_action": {"rien": 1.0}}}
    monkeypatch.setattr(K, "_post", lambda a, b, timeout=600: _reponse("Je pense…\n3 N -", "3"))
    r = K.classer_reflexion(b7)(ROW, ARGS, "s")
    assert r["lisible"] and r["action"] == "decider" and r["p_action"]["decider"] > 0.9
    monkeypatch.setattr(K, "_post", lambda a, b, timeout=600: _reponse("pas de ligne finale"))
    r = K.classer_reflexion(b7)(ROW, ARGS, "s")
    assert not r["lisible"] and r["action"] == "rien"


def test_client_alerte(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(K, "_post", lambda a, b, timeout=600: _reponse("O", "O"))
    r = K.classer_alerte(ROW, ARGS, "s")
    assert r["alerte_qwen"] == "O" and r["p_alerte"] > 0.9 and r["action"] == "rien"


def _integration(tmp_path, monkeypatch: pytest.MonkeyPatch) -> list[str]:
    """Huit cartes, deux par groupe, écrites dans le désordre : seul l'ordre de AB.GROUPES compte."""
    import json

    monkeypatch.setattr(K.AB, "consigne", lambda: "guide\n\n## Format de réponse\nfin")
    groups = [(f"int-{g}-{i}", g) for g in reversed(K.AB.GROUPES) for i in range(2)]
    rows = "".join(json.dumps({"task_id": t, "card": {}}) + "\n" for t, _ in groups)
    (tmp_path / "integration.jsonl").write_text(rows, encoding="utf-8")
    (tmp_path / "integration_groupes.jsonl").write_text(
        "".join(json.dumps({"task_id": t, "groupe": g}) + "\n" for t, g in groups),
        encoding="utf-8",
    )
    return [f"int-{g}-{i}" for g in K.AB.GROUPES for i in range(2)]


def test_integration_par_priorite_et_reprise(tmp_path, monkeypatch: pytest.MonkeyPatch) -> None:
    ordre = _integration(tmp_path, monkeypatch)
    vus: list[str] = []

    def coupe(row: dict, args: object, system: str) -> dict:
        assert "## Démarche" in system  # consigne V2
        vus.append(row["task_id"])
        if row["task_id"] == ordre[1]:
            raise TimeoutError("tunnel coupé")
        return {"task_id": row["task_id"], "action": "faire", "latence_s": 0.1}

    kw = {"out": tmp_path, "log": lambda _: None, "parallele": 1}
    first = K.integrer(classify=coupe, **kw)
    premier = K.AB.GROUPES[0]
    assert vus == [ordre[0], ordre[1], ordre[1]]  # la passe et sa relance
    assert first[premier]["a_relancer"] == 1 and list(first) == [premier]  # rien d'autre

    def repond(row: dict, args: object, system: str) -> dict:
        vus.append(row["task_id"])
        return {"task_id": row["task_id"], "action": "rien", "latence_s": 0.1}

    vus.clear()
    second = K.passer("V2_integration", classify=repond, **kw)
    assert vus == ordre[1:]  # la carte coupée, puis les groupes dans l'ordre de priorité
    assert list(second) == list(K.AB.GROUPES)
    assert all(g["valides"] == 2 and not g["a_relancer"] for g in second.values())


def test_integration_temps_et_serie_figee(tmp_path, monkeypatch: pytest.MonkeyPatch) -> None:
    _integration(tmp_path, monkeypatch)

    def jamais(row: dict, args: object, system: str) -> dict:
        raise AssertionError("aucune carte ne doit partir")

    report = K.integrer(tmp_path, minutes=0, classify=jamais, log=lambda _: None)
    assert report[K.AB.GROUPES[0]]["a_relancer"] == 2 and len(report) == 1
    (tmp_path / "consigne_v2_integration_b7.jsonl").write_text("", encoding="utf-8")
    (tmp_path / "integration.jsonl").write_text('{"task_id": "x", "card": {}}\n', encoding="utf-8")
    with pytest.raises(ValueError, match="a changé"):
        K.exporter_integration(tmp_path)
    (tmp_path / "integration.jsonl").unlink()
    with pytest.raises(ValueError, match="absent"):
        K.exporter_integration(tmp_path)


def test_integration_en_ligne_de_commande(monkeypatch: pytest.MonkeyPatch) -> None:
    appels: list = []

    def faux(minutes=None):
        appels.append(minutes)
        return {"g": {"a_relancer": len(appels) - 1}}

    monkeypatch.setattr(K, "integrer", faux)
    assert K.main(["--classer", "V2_integration"]) == 0
    assert K.main(["--classer", "V2_integration", "30"]) == 1  # incomplet : à relancer
    assert appels == [None, 30.0]
