"""A/B Qwen4 contre N : règle figée avant la mesure, passe sur le serveur, mesure (sans serveur)."""

import json
from pathlib import Path

import numpy as np
import pytest

from packages.analyse.scoring.ml import qwen4_ab as Q
from packages.collect.trainset import load

ACTIONS = Q.C.ACTIONS
SANS_PERTE = {"parakweet": (0.01, 0.2), "simulateur": (-0.05, 0.1), "ancien_dev": (-0.1, 0.05)}


def test_verdict_de_la_regle_qwen4() -> None:
    assert Q.verdict_qwen4((0.01, 0.2), SANS_PERTE, (-0.02, 0.05)) == "retenu"
    assert Q.verdict_qwen4((-0.03, 0.1), SANS_PERTE, (0.0, 0.1)) == "non concluant"
    assert Q.verdict_qwen4((-0.2, -0.01), SANS_PERTE, (0.0, 0.1)) == "moins bon"


def test_une_perte_significative_bloque_le_verdict() -> None:
    perte_bloc = SANS_PERTE | {"simulateur": (-0.2, -0.05)}
    assert Q.verdict_qwen4((0.05, 0.2), perte_bloc, (0.0, 0.1)) == (
        "non concluant (perte : simulateur)"
    )
    assert Q.verdict_qwen4((0.05, 0.2), SANS_PERTE, (-0.1, -0.01)) == (
        "non concluant (perte : auc_tenue)"
    )


def test_regle_figee_avant_la_mesure() -> None:
    assert set(Q.REGLE_QWEN4["dev"]) == set(Q.BLOCS)
    assert Q.REGLE_QWEN4["aveugle"] is True
    assert all(len(h) == 64 for h in (Q.QWEN_CLASSER_SHA256, Q.CONSIGNE_SHA256))


def test_une_carte_sans_reponse_compte_comme_fausse() -> None:
    assert Q.codes(["faire", None, "inconnu"], ACTIONS).tolist() == [1, 7, 7]
    truth = np.array([0, 0, 1, 1])
    assert Q.f1_present(truth.copy(), truth, 7) == 1.0
    assert Q.f1_present(np.array([0, 7, 1, 1]), truth, 7) == pytest.approx((2 / 3 + 1) / 2)
    # une classe prédite mais absente de la vérité n'ajoute pas de zéro
    assert Q.f1_present(np.array([0, 0, 1, 4]), truth, 7) == pytest.approx((1 + 2 / 3) / 2)


def test_p_demande_de_qwen() -> None:
    probs = dict.fromkeys(ACTIONS, 0.0) | {"faire": 0.6, "informer": 0.3, "rien": 0.1}
    assert Q.p_demande({"action": "faire", "p_action": probs}) == pytest.approx(0.6)
    assert Q.p_demande({"action": "rien", "p_action": None}) == 0.0
    assert Q.p_demande({"action": "decider"}) == 1.0
    assert Q.p_demande(None) == 0.5


def test_intervalle_tire_dans_chaque_bloc() -> None:
    rng = np.random.default_rng(1)
    truth = rng.integers(0, 3, 300)
    worse = np.where(rng.random(300) < 0.5, truth, (truth + 1) % 3)
    blocs = {"x": np.arange(0, 100), "y": np.arange(100, 300)}

    def f1(pred: np.ndarray, t: np.ndarray) -> float:
        return Q.f1_present(pred, t, 7)

    result = Q.ic_stratifie(f1, truth.copy(), worse, truth, blocs, draws=200)
    assert result["B7"] == 1.0 and result["ic95"][0] > 0 and result["ic95_B7"] == [1.0, 1.0]
    assert result == Q.ic_stratifie(f1, truth.copy(), worse, truth, blocs, draws=200)


def _verite(bloc: str, action: str, alerte: str = "non", ecrivain: str = "reel") -> dict:
    source = "file" if alerte == "oui" else "mail"
    return {"bloc": bloc, "ecrivain": ecrivain, "source": source, "action": action} | {
        "urgence": "normal",
        "alerte": alerte,
    }


def test_comparer_sur_un_petit_jeu() -> None:
    truth = [
        _verite("parakweet", "repondre"),
        _verite("parakweet", "rien"),
        _verite("simulateur", "decider", "oui", "llm"),
        _verite("simulateur", "informer", ecrivain="gabarits"),
    ] * 5
    qwen: list[dict | None] = [
        {"action": v["action"], "urgence": "normal", "alerte": v["alerte"]} for v in truth
    ]
    qwen[0] = None
    n = {"action": ["rien"] * 20, "urgence": ["normal"] * 20, "alerte": ["non"] * 20}
    result = Q.comparer(truth, qwen, n)
    assert set(result["par_bloc"]) == {"parakweet", "simulateur"}
    assert result["sans_reponse"] == 1 and result["principale"]["ecart"] > 0
    assert result["par_bloc"]["parakweet"]["f1_calcul_N"]["B7"] is None
    assert result["par_bloc"]["simulateur"]["f1_calcul_N"]["B7"] == 1.0
    assert result["alertes"]["reelles"] == 5
    assert result["alertes"]["B7"]["rappel"] == 1.0 and result["alertes"]["N"]["rappel"] == 0.0
    assert result["confusion"]["B7"][0][-1] == 1  # la carte sans réponse, vraie « repondre »
    assert sum(map(sum, result["confusion"]["N"])) == 20
    assert set(result["par_ecrivain"]) == {"reel", "llm", "gabarits"}


def test_auc_tenue_a_part() -> None:
    truth = [{"demande": d} for d in (1, 1, 0, 0) * 10]
    qwen = [{"action": "faire" if v["demande"] else "rien", "p_action": None} for v in truth]
    result = Q.comparer_tenue(truth, qwen, np.full(40, 0.5))
    assert result["B7"] == 1.0 and result["N"] == 0.5 and result["ic95"][0] > 0
    assert result["sans_probabilites"] == 40


def _serie(path: Path, n: int) -> list[dict]:
    rows = [{"task_id": f"t{i}", "card": {}} for i in range(n)]
    path.write_text("".join(json.dumps(r) + "\n" for r in rows), encoding="utf-8")
    return rows


def test_la_passe_s_arrete_puis_reprend(tmp_path: Path) -> None:
    rows = _serie(tmp_path / "serie.jsonl", 12)

    def coupe(row: dict, args: object, system: str) -> dict:
        i = int(row["task_id"][1:])
        if i < 2:
            return {"task_id": row["task_id"], "action": "faire", "latence_s": 0.1}
        if i == 2:
            return {"task_id": row["task_id"], "action": "?"}
        raise TimeoutError("tunnel coupé")

    first = Q.classer("serie", 1, tmp_path, classify=coupe, system="c", log=lambda _: None)
    assert first["valides"] == 2 and first["erreurs"] == Q.ARRET and first["ecrites"] == 11

    def repond(row: dict, args: object, system: str) -> dict:
        return {"task_id": row["task_id"], "action": "rien", "latence_s": 0.2}

    second = Q.classer("serie", 2, tmp_path, classify=repond, system="c", log=lambda _: None)
    assert second["passe"] == 2 and second["ecrites"] == 10 and second["valides"] == 12
    answers = Q._answers(tmp_path / "serie_b7.jsonl", rows)
    assert [a["action"] for a in answers] == ["faire"] * 2 + ["rien"] * 10


def test_sans_reponse_definitive_apres_la_relance(tmp_path: Path) -> None:
    rows = _serie(tmp_path / "serie.jsonl", 1)
    with pytest.raises(ValueError, match="à classer ou à relancer"):
        Q._answers(tmp_path / "serie_b7.jsonl", rows)

    def muet(row: dict, args: object, system: str) -> dict:
        return {"task_id": row["task_id"], "action": "?"}

    for _ in range(3):
        last = Q.classer("serie", 1, tmp_path, classify=muet, system="c", log=lambda _: None)
    assert last["ecrites"] == 0 and last["sans_reponse_definitive"] == 1
    assert Q._answers(tmp_path / "serie_b7.jsonl", rows) == [None]


def test_latences_froid_et_chaud() -> None:
    preds = [
        {"passe": 1, "ordre": i, "latence_s": 5.0 if i < 2 else 1.0, "jetons_prompt": 3400}
        for i in range(6)
    ] + [{"passe": 2, "ordre": 0, "latence_s": 9.0}]
    result = Q.latences(preds, 2)
    assert result["froid"]["mediane_s"] == 5.0 and result["chaud"]["requetes"] == 4
    assert result["jetons_prompt_median"] == 3400
    assert Q.latences([], 8)["froid"] is None


def test_commande_inconnue() -> None:
    assert Q.main(["--inconnu"]) == 2


def test_cle_de_cache_du_message_envoye() -> None:
    card = {"source": "mail", "title": "Objet", "when": "hier", "fields": [], "text": "Bonjour"}
    key = Q.card_key("", card)
    assert len(key) == 64 and key == Q.card_key("", dict(card))
    assert key != Q.card_key("Vous êtes Claire.", card)


def test_cartes_des_series_et_d_une_journee_de_demo() -> None:
    affaires = Q.series_cards("m5-tgen-affaires")  # 50 paires d'affaires, plusieurs éléments
    assert len(affaires) > 100 and all("source" in c for c in affaires)
    cards = Q.demo_cards("2026-10-05")
    assert cards and all({"source", "title", "text"} <= set(c) for c in cards)


def _campus_files(out: Path) -> None:
    for name in (Q.DEV, Q.TENUE, Q.GELES, Q.INTEGRATION, Q.DISTILLATION):
        _serie(out / f"{name}.jsonl", 3)


def _repond(row: dict, args: object, system: str) -> dict:
    return {"task_id": row["task_id"], "action": "faire", "latence_s": 0.1}


def _mesure(verdict: str) -> object:
    def measure(out: Path) -> dict:
        main = {"B7": 0.9, "N": 0.5, "ecart": 0.4, "ic95": [0.3, 0.5]}
        return {"dev_mixte": {"principale": main}, "objectif_095": "non atteint"} | {
            "verdict": verdict
        }

    return measure


def _essai(**kwargs: object) -> list[dict]:
    return [{"action": "faire", "p_action": {"faire": 1.0}}]


def test_le_campus_n_envoie_le_reste_que_si_qwen_est_retenu(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(Q, "consigne", lambda: "consigne")
    _campus_files(tmp_path)
    quiet = {"out": tmp_path, "classify": _repond, "test": _essai, "log": lambda _: None}
    assert Q.campus(50, measure=_mesure("non concluant"), **quiet) == "verdict"
    assert (tmp_path / f"{Q.DEV}_b7.jsonl").exists()
    assert not (tmp_path / f"{Q.GELES}_b7.jsonl").exists()
    assert Q.campus(50, measure=_mesure("retenu"), **quiet) == "fini"
    for name in (Q.GELES, Q.INTEGRATION, Q.DISTILLATION):
        assert len(_lignes(tmp_path / f"{name}_b7.jsonl")) == 3


def _lignes(path: Path) -> list[str]:
    return [line for line in path.read_text(encoding="utf-8").splitlines() if line]


def test_le_campus_s_arrete_a_l_heure_et_sur_un_essai_rate(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(Q, "consigne", lambda: "consigne")
    _campus_files(tmp_path)
    quiet = {"out": tmp_path, "classify": _repond, "log": lambda _: None}
    assert Q.campus(5, test=lambda **_: [{"action": "?"}], **quiet) == "essai"
    assert Q.campus(0, test=_essai, measure=_mesure("retenu"), **quiet) == Q.DEV
    assert len(_lignes(tmp_path / "latence_b7.jsonl")) == 1  # une réponse, puis l'heure


def _geles(tmp_path: Path, verdict: str, juste: bool) -> dict:
    rows = Q.geles_rows()
    _ecrire(tmp_path / f"{Q.GELES}.jsonl", rows)
    truth = {}
    for label, name in Q.C.FROZEN_SETS.items():
        y = Q.C.series_truth(name, Q.C.SERIES)[2]["action"]
        ids = [r["task_id"] for r in rows if r["task_id"].startswith(f"{label}:")]
        truth |= {i: Q.C.TARGETS["action"][c] for i, c in zip(ids, y.tolist(), strict=True)}
    passes = (1,) if juste else (1, 2)  # sans réponse : faux seulement après la relance
    answers = [
        {"task_id": i, "action": a if juste else "?", "passe": n}
        for n in passes
        for i, a in truth.items()
    ]
    _ecrire(tmp_path / f"{Q.GELES}_b7.jsonl", answers)
    (tmp_path / "rapport.json").write_text(json.dumps({"verdict": verdict}), encoding="utf-8")
    return {
        "out": tmp_path,
        "report_path": tmp_path / "rapport.json",
        "journal": tmp_path / "journal.jsonl",
        "n_action": lambda cards: np.zeros(len(cards), int),
        "commit": lambda: {"commit": "abc", "code_modifie_depuis": False},
        "check": lambda: None,
    }


def _ecrire(path: Path, rows: list[dict]) -> None:
    path.write_text("".join(json.dumps(r) + "\n" for r in rows), encoding="utf-8")


def test_lecture_gelee_seulement_si_retenu_et_une_seule_fois(tmp_path: Path) -> None:
    with pytest.raises(ValueError, match="ne permet pas"):
        Q.lire_geles(**_geles(tmp_path, "non concluant", True))
    kw = _geles(tmp_path, "retenu", True)
    results = Q.lire_geles(**kw)
    assert set(results) == {"T-gen", "T-démo"}
    assert results["T-gen"]["elements"] == 150 and results["T-démo"]["elements"] == 60
    assert results["T-gen"]["B7"] == 1.0 and results["T-gen"]["ecart"] > 0
    entry = json.loads(kw["journal"].read_text(encoding="utf-8"))
    assert entry["tache"] == Q.TACHE_GELES and entry["modele_sha256"] == Q.QWEN_MODELE_SHA256
    with pytest.raises(ValueError, match="déjà été mesuré"):
        Q.lire_geles(**kw)


def test_lecture_gelee_sans_reponse_compte_faux(tmp_path: Path) -> None:
    results = Q.lire_geles(**_geles(tmp_path, "retenu", False))
    assert results["T-démo"]["B7"] == 0.0 and results["T-démo"]["sans_reponse"] == 60


def test_une_panne_du_serveur_n_use_pas_la_relance(tmp_path: Path) -> None:
    rows = _serie(tmp_path / "serie.jsonl", 2)

    def panne(row: dict, args: object, system: str) -> dict:
        if row["task_id"] == "t0":
            return {"task_id": "t0", "erreur": "HTTP Error 400: Bad Request"}
        return {"task_id": "t1", "erreur": "HTTP Error 503: Service Unavailable"}

    for _ in range(3):
        last = Q.classer("serie", 1, tmp_path, classify=panne, system="c", log=lambda _: None)
    assert last["ecrites"] == 1  # seule la carte en panne est encore envoyée
    with pytest.raises(ValueError, match="1 cartes à classer"):
        Q._answers(tmp_path / "serie_b7.jsonl", rows)


def test_regrouper_somme_les_probabilites() -> None:
    p = {"faire": 0.3, "repondre": 0.3, "informer": 0.4}
    assert Q.regrouper(p, "informer", Q.PARTITIONS["G3"]) == "agir"
    assert Q.regrouper(None, "rien", Q.PARTITIONS["G2"]) == "ne_pas_agir"
    assert Q.regrouper(p, "?", Q.PARTITIONS["G3"]) is None


def test_regroupements_dans_l_ordre(tmp_path: Path) -> None:
    blocs = ("parakweet", "simulateur", "ancien_dev")
    actions = ("faire", "informer", "rien", "decider") * 15
    truth = [
        {"task_id": f"t{i}", "bloc": blocs[i % 3], "source": "mail", "action": a}
        for i, a in enumerate(actions)
    ]
    _ecrire(tmp_path / f"{Q.DEV}.jsonl", [{"task_id": t["task_id"], "card": {}} for t in truth])
    _ecrire(tmp_path / f"{Q.DEV}_verite.jsonl", truth)
    _ecrire(
        tmp_path / f"{Q.DEV}_b7.jsonl",
        [{"task_id": t["task_id"], "action": t["action"], "p_action": None} for t in truth],
    )
    rien = np.zeros((len(truth), 7))
    rien[:, Q.C.ACTIONS.index("rien")] = 1.0
    out = Q.mesurer_regroupements(tmp_path, tmp_path / "r.json", n_proba=lambda c: rien)
    assert out["G3"]["verdict"] == "retenu" and out["G3"]["principale"]["B7"] == 1.0
    assert out["G2"]["kappa"]["B7"] == 1.0 and out["G2"]["part_majoritaire"] == 0.5
    assert set(out) == {"G3", "G2", "G5"}
    assert Q.verdict_regroupement((-0.2, -0.1), {}) == "moins bon"
    assert Q.verdict_regroupement((0.1, 0.2), {"a": (-0.3, -0.1)}) == "non concluant"


@pytest.mark.skipif(
    not (load.DATA / "scenario" / "agence-1.jsonl").exists(),
    reason="corpus généré absent (non versionné) : python -m packages.collect.trainset",
)
def test_jeu_de_reglage(tmp_path: Path) -> None:
    sizes = Q.exporter_reglage(tmp_path)
    assert sizes == {"simulateur": 2000, "mails_fr": 300, "total": 2300}
    truth = [json.loads(x) for x in _lignes(tmp_path / f"{Q.REGLAGE}_verite.jsonl")]
    sim = [t for t in truth if t["bloc"] == "simulateur"]
    assert len({(t["persona"], t["case_id"]) for t in sim}) == 2000
    assert not any(t["alerte"] == "oui" and t["action"] == "rien" for t in sim)
    assert {t["partie"] for t in sim if t["metier"] in Q.METIERS_CONTROLE} == {"controle"}
    rows = [json.loads(x) for x in _lignes(tmp_path / f"{Q.REGLAGE}.jsonl")]
    assert all(set(r) <= {"task_id", "context", "card"} for r in rows)
