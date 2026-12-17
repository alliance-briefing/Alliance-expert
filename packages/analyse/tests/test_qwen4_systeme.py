"""Le système final de l'A/B Qwen4, sur des données fabriquées (aucune réponse réelle)."""

import json
from pathlib import Path

import numpy as np
import pytest

from packages.analyse.scoring.ml import qwen4_ab as A
from packages.analyse.scoring.ml import qwen4_systeme as S


def _card(source: str, title: str = "x", **fields: str) -> dict:
    return {
        "source": source,
        "title": title,
        "when": "",
        "fields": list(fields.items()),
        "text": "",
    }


def test_regles_par_source() -> None:
    assert S.permises(_card("calendar", Statut="annulée")) == {"rien"}
    assert S.permises(_card("calendar", **{"Votre réponse": "provisoire"})) == {"repondre"}
    assert S.permises(_card("calendar", Organisateur="vous", Participants="Ana")) == {"preparer"}
    assert S.permises(_card("calendar", Organisateur="vous")) is None
    assert S.permises(_card("task", "Relire le contrat", Statut="à faire")) == {"relire"}
    assert S.permises(_card("task", "Relire le contrat", Statut="terminée")) == {"rien"}
    assert S.permises(_card("task", "Budget 2027", Statut="à faire")) is None
    assert S.permises(_card("mail", De="vous")) == {"rien"}
    assert S.permises(_card("mail", De="Ana", Copie="vous")) == {"informer", "rien"}
    assert S.permises(_card("file", **{"Modifié par": "vous"})) == {"rien"}
    assert S.permises(_card("file", **{"Modifié par": "Ana"})) is None


def test_s1_choisit_parmi_les_actions_permises() -> None:
    pq = S.proba_qwen([{"action": "faire", "p_action": {"faire": 0.7, "rien": 0.3}}])
    mask = S.masque([_card("mail", De="vous")])
    mail = np.array([True])
    assert S.ACTIONS[S.scores(S.Params("S0"), pq, pq, mask, mail).argmax()] == "faire"
    assert S.ACTIONS[S.scores(S.Params("S1"), pq, pq, mask, mail).argmax()] == "rien"


def test_f1_pondere_et_humains() -> None:
    y = np.array([0, 0, 1, 1])
    assert S.f1_pondere(y, y, np.ones(4)) == 1.0
    assert S.f1_pondere(np.array([0, 0, 0, 1]), y, np.array([1, 1, 100, 1])) < 0.5
    v = {"theo": "oui", "paul": None, "arbitrage": None}
    non = {"theo": "non", "paul": "non", "arbitrage": None}
    assert S._agir_humain({"action": v, "reponse": non}) is True
    contra = {"theo": "oui", "paul": "non", "arbitrage": None}
    assert S._agir_humain({"action": contra, "reponse": non}) is None
    assert S._agir_humain({"action": {**contra, "arbitrage": "non"}, "reponse": non}) is False


def _jeu(tmp_path: Path, n: int = 240) -> None:
    """Un faux réglage : Qwen juste sauf sur les fichiers, où N est juste."""
    rng = np.random.default_rng(0)
    rows, truth, answers = [], [], []
    metiers = ["agence", "commercial", "daf", "drh", "ecole", "sante"]
    for i in range(n):
        source = ("mail", "file")[i % 2]
        action = S.ACTIONS[rng.integers(0, 7)]
        metier = metiers[i % 6]
        tid = f"r{i}"
        rows.append({"task_id": tid, "card": _card(source, f"t{i}")})
        truth.append(
            {"task_id": tid, "bloc": "simulateur", "metier": metier, "source": source}
            | {"strate": f"{source}/{action}", "effectif_strate": 10, "action": action}
            | {"partie": "controle" if metier in A.METIERS_CONTROLE else "choix"}
        )
        said = action if source == "mail" else S.ACTIONS[(S.IX[action] + 1) % 7]
        answers.append({"task_id": tid, "action": said, "p_action": {said: 0.9, action: 0.05}})
    for i in range(40):
        tid = f"fr{i}"
        rows.append({"task_id": tid, "card": _card("mail", f"fr{i}", De="Ana")})
        lab = {"theo": "oui" if i % 2 else "non", "paul": None, "arbitrage": None}
        none = {"theo": "non", "paul": None, "arbitrage": None}
        truth.append(
            {"task_id": tid, "bloc": "mails_fr", "etiquettes": {"action": lab, "reponse": none}}
        )
        act = "faire" if i % 2 else "rien"
        answers.append({"task_id": tid, "action": act, "p_action": {act: 0.8}})
    for name, data in (
        (A.REGLAGE, rows),
        (f"{A.REGLAGE}_verite", truth),
        (f"{A.REGLAGE}_b7", answers),
    ):
        (tmp_path / f"{name}.jsonl").write_text(
            "".join(json.dumps(r) + "\n" for r in data), encoding="utf-8"
        )
    exact = {t["task_id"]: t.get("action") for t in truth}
    np.save(tmp_path / "ids.npy", np.array([r["task_id"] for r in rows]))
    (tmp_path / "exact.json").write_text(json.dumps(exact), encoding="utf-8")


def _n(tmp_path: Path):
    exact = json.loads((tmp_path / "exact.json").read_text(encoding="utf-8"))
    titles = {f"t{i}": f"r{i}" for i in range(1000)} | {f"fr{i}": f"fr{i}" for i in range(40)}

    def proba(cards: list[dict], metiers: list[str] | None = None) -> np.ndarray:
        out = np.full((len(cards), 7), 0.02)
        for k, c in enumerate(cards):
            action = exact[titles[c["title"]]] or "rien"
            out[k, S.IX[action]] = 0.88
        return out

    return proba


def test_choix_puis_controle_une_seule_fois(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(A, "_commit", lambda: {"commit": "abc", "code_modifie_depuis": False})
    monkeypatch.setitem(S.SERIES_BASE, "V2", S.SERIES_BASE["B7"])
    _jeu(tmp_path)
    n = _n(tmp_path)
    choix = S.choisir(tmp_path, tmp_path / "choix.json", n_proba=n, log=lambda _: None)
    assert choix["f1_hors_pli"]["S2"] > choix["f1_hors_pli"]["S0"]
    assert choix["retenu"] in ("S2", "S3", "S4") and choix["parametres"]["b_mail"] >= 0
    kw = {
        "out": tmp_path,
        "choix_path": tmp_path / "choix.json",
        "report_path": tmp_path / "c.json",
    }
    ctrl = S.controler(**kw, n_proba=n, n_full=n, log=lambda _: None)
    assert ctrl["ecart_au_S0"]["ic95"][0] > 0 and ctrl["systeme_final"] == choix["retenu"]
    assert ctrl["garde_fous"]["mails_fr"]["mails"] == 40
    with pytest.raises(ValueError, match="déjà été lu"):
        S.controler(**kw, n_proba=n, n_full=n, log=lambda _: None)


def test_seuils_et_affichage() -> None:
    P = np.zeros((200, 7))
    P[:100, S.IX["faire"]] = 0.97
    P[:100, S.IX["rien"]] = 0.03
    P[100:, S.IX["repondre"]] = 0.5
    P[100:, S.IX["faire"]] = 0.45
    P[100:, S.IX["rien"]] = 0.05
    y = np.array([S.IX["faire"]] * 100 + [S.IX["faire"]] * 100)
    t = S.seuils(P, y, np.ones(200))
    assert t["t1"] is not None and t["t1"] > 0.5 and t["t2"] is not None
    r = S.rapport_affichage(P, y, np.ones(200), t)
    assert r["part_justes"] == 1.0 and r["verbes_affiches"] == 200


def test_lecture_finale_une_seule_fois(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(A, "_commit", lambda: {"commit": "abc", "code_modifie_depuis": False})
    rows = A.geles_rows()
    truth = {}
    for label, name in A.C.FROZEN_SETS.items():
        y = A.C.series_truth(name, A.C.SERIES)[2]["action"]
        ids = [r["task_id"] for r in rows if r["task_id"].startswith(f"{label}:")]
        truth |= dict(zip(ids, (S.ACTIONS[c] for c in y.tolist()), strict=True))
    ans = [{"task_id": i, "action": a, "p_action": {a: 0.9}} for i, a in truth.items()]
    for name, data in (
        ("consigne_v2_geles", rows),
        ("consigne_v2_geles_b7", ans),
        (f"{A.GELES}_b7", ans),
    ):
        (tmp_path / f"{name}.jsonl").write_text(
            "".join(json.dumps(r) + "\n" for r in data), encoding="utf-8"
        )
    choix = {"parametres": S.Params("S2", 0.5, 0.5).as_dict(), "seuils": {"t1": 0.5, "t2": None}}
    (tmp_path / "choix.json").write_text(json.dumps(choix), encoding="utf-8")
    (tmp_path / "ctrl.json").write_text(json.dumps({"systeme_final": "S2"}), encoding="utf-8")
    kw = {
        "out": tmp_path,
        "choix_path": tmp_path / "choix.json",
        "controle_path": tmp_path / "ctrl.json",
        "report_path": tmp_path / "f.json",
        "journal": tmp_path / "j.jsonl",
        "n_full": lambda cards: np.full((len(cards), 7), 1 / 7),
        "check": lambda: None,
    }
    entry = S.lecture_finale(**kw)
    f1 = entry["resultats"]["T-gen"]["F1_7"]
    assert entry["verdict"] == "bat N" and f1["V2"] == 1.0 and f1["systeme"] > 0.9  # règles
    with pytest.raises(ValueError, match="déjà été mesuré"):
        S.lecture_finale(**kw)
