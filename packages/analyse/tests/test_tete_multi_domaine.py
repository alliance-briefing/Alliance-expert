"""Tête « demande » multi-domaine : règle de décision, AUC, plis, Parakweet."""

from pathlib import Path

import numpy as np
import pytest

from packages.analyse.scoring.ml import comprendre as C
from packages.analyse.scoring.ml import tete_multi_domaine as T


def test_verdict_suit_la_regle() -> None:
    assert T.verdict(-0.01, 0.02, 0.20) == "retenue"
    assert T.verdict(-0.01, -0.09, 0.20) == "retenue, dev non concluant"
    assert T.verdict(-0.04, 0.0, 0.20) == "rejetée"
    assert T.verdict(0.05, 0.0, 0.14) == "rejetée"


def test_union_simple_d_abord() -> None:
    assert T.choose({"union": "retenue", "union_ponderee": "retenue"}) == "union"
    assert T.choose({"union": "rejetée", "union_ponderee": "retenue"}) == "union_ponderee"
    assert T.choose({"union": "rejetée", "union_ponderee": "rejetée"}) is None


def test_auc_ex_aequo_et_cas_limites() -> None:
    assert T.auc(np.array([0.1, 0.2, 0.8, 0.9]), np.array([0, 0, 1, 1])) == 1.0
    assert T.auc(np.array([0.5, 0.5]), np.array([0, 1])) == 0.5
    assert T.auc(np.array([0.9, 0.1]), np.array([0, 1])) == 0.0
    with pytest.raises(ValueError):
        T.auc(np.array([0.1, 0.2]), np.array([1, 1]))


def test_plis_stratifies_et_reproductibles() -> None:
    y = np.array([0] * 10 + [1] * 5)
    fold = T.stratified_folds(y, 5)
    assert np.array_equal(fold, T.stratified_folds(y, 5))
    for f in range(5):
        assert ((fold == f) & (y == 1)).sum() == 1
        assert ((fold == f) & (y == 0)).sum() == 2


def test_parakweet_lu_et_mis_en_carte(tmp_path: Path) -> None:
    (tmp_path / T.PARAKWEET_FILES[0]).write_text("Yes\tCan you send it?\nNo\tThanks.\n\n", "utf-8")
    (tmp_path / T.PARAKWEET_FILES[1]).write_text("No\tSee you.", "utf-8")
    sentences, y = T.load_parakweet(tmp_path)
    assert sentences == ["Can you send it?", "Thanks.", "See you."]
    assert y.tolist() == [1, 0, 0]
    card = T.parakweet_card("Can you send it?", 3)
    features = dict(zip(C.FEATURE_NAMES, C.card_features(card), strict=True))
    assert features["mail:destinataire_direct"] == 1.0
    (tmp_path / T.PARAKWEET_FILES[1]).write_text("Maybe\tSee you.", "utf-8")
    with pytest.raises(ValueError):
        T.load_parakweet(tmp_path)


def test_demande_exclut_informer_et_rien() -> None:
    actions = C.TARGETS["action"]
    codes = np.array([actions.index(a) for a in ("repondre", "informer", "rien", "relire")])
    assert T.demand_of_codes(codes).tolist() == [1, 0, 0, 1]


def test_tenu_a_part_stratifie() -> None:
    y = np.array([0] * 10 + [1] * 5)
    held = T.holdout(y)
    assert held.sum() == 3 and (held & (y == 1)).sum() == 1
    assert np.array_equal(held, T.holdout(y))


def test_chaque_domaine_pese_autant() -> None:
    w = T.domain_weights(np.array([0, 0, 0, 1]))
    assert w[:3].sum() == pytest.approx(w[3:].sum())


def test_poids_par_exemple_vaut_un_doublon() -> None:
    rng = np.random.default_rng(1)
    X, y = rng.normal(size=(30, 2)), np.array([0, 1, 1] * 10)
    weighted = C.fit_softmax(X, y, 2, T.HEAD_CONFIG, sample_weight=np.r_[2.0, np.ones(29)])
    doubled = C.fit_softmax(np.vstack([X[:1], X]), np.r_[y[:1], y], 2, T.HEAD_CONFIG)
    # même perte à la standardisation près : les probabilités restent très proches
    assert np.allclose(weighted.proba(X), doubled.proba(X), atol=0.05)
    plain = C.fit_softmax(X, y, 2, T.HEAD_CONFIG)
    same = C.fit_softmax(X, y, 2, T.HEAD_CONFIG, sample_weight=np.ones(30))
    assert np.allclose(plain.W, same.W)


def test_mesure_et_origines() -> None:
    y = np.array([0, 1] * 10)
    scores = {"simulateur": y + 0.1 * np.arange(20), "union": y * 1.0}
    result = T.measure(scores, y)
    assert result["union"]["auc"] == 1.0
    assert "ecart_base" in result["union"] and "ecart_base" not in result["simulateur"]
    origins = ["a"] * 10 + ["b"] * 9 + ["c"]
    assert set(T.by_origin(scores, y, origins)) == {"a", "b"}
    summary = T.union_summary(
        {
            "parakweet_tenu": {h: result["union"] for h in T.HEADS},
            "dev": {h: result["simulateur"] for h in T.HEADS},
            "N_reference": {"parakweet_tenu": 0.6, "dev": 0.87},
            "verdicts": {},
            "retenue": None,
        }
    )
    assert "N (référence)" in summary
    hybrid = T.union_summary(
        {
            "parakweet_tenu": {"N": result["simulateur"], "union": result["union"]},
            "dev": {"N": result["simulateur"], "union": result["union"]},
            "dev_mails": {"cartes": 77},
            "verdicts": {},
            "retenue": None,
        }
    )
    assert "mails seuls" in hybrid and "N (référence)" not in hybrid


def test_regle_hybride_garde_les_seuils() -> None:
    assert T.REGLE_HYBRIDE["perte_dev_max"] == T.REGLE["perte_dev_max"]
    assert T.REGLE_HYBRIDE["gain_parakweet_min"] == T.REGLE["gain_parakweet_min"]
    assert T.REGLE_HYBRIDE["aveugle"] is False and T.REGLE_HYBRIDE["base"].startswith("N")


def test_choix_de_l_encodeur() -> None:
    assert T.choose_encoder({"minilm": 0.87, "e5": 0.875, "bge": 0.86}) == "minilm"
    assert T.choose_encoder({"minilm": 0.87, "e5": 0.90, "bge": 0.91}) == "bge"
    assert T.choose_encoder({"minilm": 0.87, "e5": 0.88}) == "e5"


def test_verdict_avec_la_regle_encodeur() -> None:
    assert T.verdict(-0.01, 0.0, 0.06, T.REGLE_ENCODEUR) == "retenue"
    assert T.verdict(-0.01, 0.0, 0.04, T.REGLE_ENCODEUR) == "rejetée"
    assert T.verdict(-0.01, 0.0, 0.04) == "rejetée"  # règle 1 : gain de 0,15 exigé


def test_vecteurs_du_serveur_importes(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(T, "cache_path", lambda e: tmp_path / "cache.npz")
    npz = tmp_path / "e5.npz"
    vectors = np.eye(2, dtype=np.float32)
    np.savez(npz, texts=np.array(["un", "deux"]), vectors=vectors)
    path = T.import_vectors(npz, "e5")
    embedder = T.PrecomputedEmbedder(T.GPU_MODELS["e5"])
    cache = T.VectorCache(path)
    assert np.array_equal(cache.embed(embedder, ["deux", "un"]), vectors[::-1])
    with pytest.raises(KeyError):
        cache.embed(embedder, ["trois"])


def test_script_du_serveur_lit_les_textes(tmp_path: Path) -> None:
    from packages.analyse.scoring.ml import encoder_gpu

    path = tmp_path / "textes.jsonl"
    path.write_text('{"t": "Mail : bonjour"}\n\n{"t": "é"}\n', encoding="utf-8")
    assert encoder_gpu.read_texts(path) == ["Mail : bonjour", "é"]
    assert set(encoder_gpu.MODELS) == set(T.GPU_MODELS)


def test_tirage_a_annoter_hors_du_tenu_a_part() -> None:
    y = np.array([0, 1] * 50)
    idx = T.annotation_sample(y, n=20)
    assert len(set(idx.tolist())) == 20 and y[idx].sum() == 10
    assert not T.holdout(y)[idx].any()
    assert np.array_equal(idx, T.annotation_sample(y, n=20))


def test_annotations_lues_et_accord(tmp_path: Path) -> None:
    (tmp_path / "a_annoter.tsv").write_text("pk-00000\tA\npk-00002\tB\npk-00003\tC\n", "utf-8")
    (tmp_path / "lot_01.txt").write_text("pk-00000 f u 0\npk-00002 x n 1\n", "utf-8")
    with pytest.raises(ValueError):  # pk-00003 manque
        T.load_annotations(tmp_path)
    (tmp_path / "lot_02.txt").write_text("pk-00003 i s 0\n", "utf-8")
    labels = T.load_annotations(tmp_path)
    assert labels[0] == {"action": "faire", "urgence": "urgent", "alerte": "non"}
    assert labels[2]["alerte"] == "oui"
    result = T.agreement(labels, np.array([1, 0, 0, 0]))
    assert result["exactitude"] == 1.0 and result["kappa"] == 1.0
    assert result["matrice"]["demande_claude_oui_parakweet"] == 1
    (tmp_path / "lot_03.txt").write_text("pk-00003 i s 0\n", "utf-8")
    with pytest.raises(ValueError):  # doublon
        T.load_annotations(tmp_path)


def test_serie_de_theo_a_l_aveugle(tmp_path: Path) -> None:
    from packages.analyse.scoring.ml import annoter as A

    (tmp_path / T.PARAKWEET_FILES[0]).write_text(
        "\n".join(f"{'Yes' if n % 2 else 'No'}\tPhrase {n}." for n in range(20)), "utf-8"
    )
    (tmp_path / T.PARAKWEET_FILES[1]).write_text("No\tFin.", "utf-8")
    out = tmp_path / "annotation"
    out.mkdir()
    (out / "a_annoter.tsv").write_text(
        "".join(f"pk-{i:05d}\tPhrase {i}.\n" for i in range(10)), "utf-8"
    )
    path = T.export_theo_sample(tmp_path, out, n=5)
    tasks = A.load_series(path)
    assert len(tasks) == 5 and all(t["pour"] == ["theo"] for t in tasks)
    session, _ = A.open_session(path.stem, "theo", folder=out)
    assert {t["task_id"] for t in tasks} <= {task_id for task_id, _ in session.plan}


def test_verdict_de_n_prime() -> None:
    assert T.verdict_n_prime(-0.01, 0.0, 0.2, 0) == "retenu"
    assert T.verdict_n_prime(-0.01, -0.08, 0.2, 0) == "retenu, dev non concluant"
    assert T.verdict_n_prime(-0.04, 0.0, 0.2, 0) == "rejeté"
    assert T.verdict_n_prime(0.02, 0.0, 0.1, 0) == "rejeté"
    assert T.verdict_n_prime(0.02, 0.0, 0.2, 1) == "rejeté"


def test_codes_des_annotations() -> None:
    labels = {
        5: {"action": "rien", "urgence": "normal", "alerte": "oui"},
        2: {"action": "repondre", "urgence": "urgent", "alerte": "non"},
    }
    assert T.annotated_codes(labels, "action").tolist() == [0, 6]
    assert T.annotated_codes(labels, "alerte").tolist() == [0, 1]


def test_tete_binaire_et_validation_croisee() -> None:
    rng = np.random.default_rng(0)
    y = np.array([0, 1] * 20)
    X = rng.normal(size=(40, 3)) + y[:, None] * 3.0
    assert T.cross_validated_auc(X, y) > 0.95


def test_verdict_et_f1_de_l_essai_e5() -> None:
    assert T.verdict_e5_action(0.01, 0.2) == "retenu"
    assert T.verdict_e5_action(-0.05, 0.1) == "non concluant"
    assert T.verdict_e5_action(-0.2, -0.01) == "moins bon"
    truth, pred = np.array([0, 0, 1, 1]), np.array([0, 4, 1, 1])  # 4 : absente de la vérité
    assert T.f1_present(pred, truth) == pytest.approx((2 / 3 + 1) / 2)
    assert T.f1_present(pred, truth) > T.C._f1_action(pred, truth)
