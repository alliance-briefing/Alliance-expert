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


def test_tete_binaire_et_validation_croisee() -> None:
    rng = np.random.default_rng(0)
    y = np.array([0, 1] * 20)
    X = rng.normal(size=(40, 3)) + y[:, None] * 3.0
    assert T.cross_validated_auc(X, y) > 0.95
