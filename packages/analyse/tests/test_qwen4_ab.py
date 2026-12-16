"""Règle de l'A/B Qwen4 contre N, figée avant la mesure."""

from packages.analyse.scoring.ml import qwen4_ab as Q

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
