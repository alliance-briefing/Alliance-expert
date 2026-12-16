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
