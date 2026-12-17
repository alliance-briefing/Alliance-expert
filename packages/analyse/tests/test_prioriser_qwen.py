"""M8 réappris sur les réponses de Qwen : réponses fabriquées, sans ~/.cache ni réseau."""

from __future__ import annotations

import hashlib
import json

import numpy as np
import pytest

from packages.analyse.scoring.ml import comprendre, jeux_m5, prioriser, prioriser_qwen
from packages.analyse.scoring.ml.qwen4_ab import card_key
from packages.collect.trainset import build
from packages.collect.trainset.world import all_personas


@pytest.fixture(scope="module")
def pairs(tmp_path_factory):
    """Trente paires de trois métiers, par gabarits ; la carte au titre le plus long gagne."""
    root = tmp_path_factory.mktemp("corpus")
    by_metier = {}
    for p in all_personas():
        if p.split == "train":
            by_metier.setdefault(comprendre.metier(p.key), p)
    personas = {}
    for p in list(by_metier.values())[:3]:
        items, scenario = build.build_persona(p)
        for sub, rows in (
            ("items", [i.model_dump(mode="json") for i in items]),
            ("scenario", scenario),
        ):
            (root / sub).mkdir(exist_ok=True)
            (root / sub / f"{p.key}.jsonl").write_text(build._jsonl(rows), encoding="utf-8")
        personas[p.key] = {"split": p.split}
    (root / "manifest.json").write_text(json.dumps({"personas": personas}), encoding="utf-8")
    tirage = {"tgen": {"elements": {}, "paires": {}, "affaires": {}}, "tdemo": {"paires": {}}}
    (root / jeux_m5.TIRAGE.name).write_text(json.dumps(tirage), encoding="utf-8")
    prioriser.draw_round(1, root, root, size=30)
    choices = {}
    for k, (task_id, repeat, task) in enumerate(prioriser.presentations(1, root)):
        longer = len(task["a"]["title"]) > len(task["b"]["title"])
        choices[task_id, repeat] = "=" if k % 7 == 0 else "A" if longer else "B"
    prioriser.record(1, choices, root)
    return prioriser.labeled_pairs(root, root)


@pytest.fixture(scope="module", autouse=True)
def fast():
    """Un seul l2 par variante, et le boosting (testé dans test_prioriser) remplacé."""
    with pytest.MonkeyPatch.context() as patch:
        patch.setattr(prioriser_qwen, "EXTRA_L2", (1.0,))
        patch.setattr(prioriser, "compare", lambda *_: {"retenu": "bradley-terry"})
        yield


def answer(card, action="faire", **more):
    row = {"task_id": f"int-{card_key('', card)[:20]}", "action": action}
    return row | {"p_action": {action: 1.0}, "urgence": "normal", "alerte": "non"} | more


def write_cache(path, pairs, drop=0):
    """« Décider » pour la carte qui gagne, « rien » pour l'autre."""
    rows = {}
    for p in pairs:
        for side, card in zip("AB", p.cards, strict=True):
            row = answer(card, "decider" if p.label == side else "rien")
            rows[row["task_id"]] = row
    kept = list(rows.values())[drop:]
    path.write_text("".join(json.dumps(r) + "\n" for r in kept), encoding="utf-8")
    return path


def learn(pairs, folder, cache, **more):
    return prioriser_qwen.apprendre(
        cache,
        pairs=pairs,
        model_path=folder / "modele.json",
        scale_path=folder / "echelle.json",
        report_path=folder / "validation.json",
        frozen={},
        n_folds=3,
        **more,
    )


@pytest.fixture(scope="module")
def learned(pairs, tmp_path_factory):
    folder = tmp_path_factory.mktemp("appris")
    cache = write_cache(folder / "reponses.jsonl", pairs)
    return folder, cache, learn(pairs, folder, cache)


def test_le_modele_a_le_format_du_brief_et_sa_provenance(learned, pairs):
    folder, cache, _ = learned
    model = json.loads((folder / "modele.json").read_text("utf-8"))
    assert model["modele"] == "bradley-terry" and model["paires"] == len(pairs)
    assert model["noms"] == list(prioriser.PRIORITY_NAMES)
    assert len(model["poids"]) == len(model["noms"]) and model["l2"] in prioriser.L2_GRID
    assert model["reponses"] == cache.name
    assert model["reponses_sha256"] == hashlib.sha256(cache.read_bytes()).hexdigest()
    weights = dict(zip(model["noms"], model["poids"], strict=True))
    assert all(weights[c] == 0 for c in prioriser_qwen.DROPPED)
    assert weights["N:decider"] > 0  # les réponses fabriquées désignent la gagnante


def test_l_echelle_suit_le_modele(learned, pairs):
    folder, _, _ = learned
    scale = json.loads((folder / "echelle.json").read_text("utf-8"))
    sha = hashlib.sha256((folder / "modele.json").read_bytes()).hexdigest()
    assert scale["modele_sha256"] == sha and scale["cartes"] == 2 * len(pairs)
    assert len(scale["centiles"]) == 101 and scale["centiles"] == sorted(scale["centiles"])


def test_le_rapport_compare_aux_regles_et_aux_variantes(learned):
    _, _, report = learned
    cv = report["validation_croisee"]
    retained = report["variantes"][prioriser_qwen.RETAINED]
    assert cv["accord_appris"] > cv["accord_regles"]
    assert set(report["variantes"]) == set(prioriser_qwen.VARIANTS) and "l2=1" in retained
    assert "n_contre_qwen" not in report  # aucun N hors pli connu


def test_memes_entrees_meme_modele(learned, pairs, tmp_path):
    folder, cache, _ = learned
    learn(pairs, tmp_path, cache)
    for name in ("modele.json", "echelle.json", "validation.json"):
        assert (tmp_path / name).read_bytes() == (folder / name).read_bytes()


def test_les_marges_de_n_sont_reprises_sur_les_memes_paires_seulement(pairs, tmp_path):
    previous = tmp_path / "validation.json"
    assert prioriser_qwen.n_margins(pairs, previous, None) is None
    sha = comprendre._sha(comprendre.CANDIDATE_PATH)
    kept = {"candidat_n_sha256": sha, "l2": 0.1, "marges": {p.task_id: 1.0 for p in pairs}}
    previous.write_text(json.dumps({"n_hors_pli": kept}), encoding="utf-8")
    assert prioriser_qwen.n_margins(pairs, previous, None) == kept
    assert prioriser_qwen.n_margins(pairs[1:], previous, None) is None


def test_une_carte_sans_reponse_arrete_avant_d_ecrire(pairs, tmp_path):
    cache = write_cache(tmp_path / "reponses.jsonl", pairs, drop=2)
    with pytest.raises(prioriser_qwen.MissingAnswers, match=r"^\d+ cartes sur 60 sans réponse"):
        learn(pairs, tmp_path, cache)
    assert not (tmp_path / "modele.json").exists()


def test_logit_borne_et_colonnes_ecartees():
    F = np.zeros((3, len(prioriser.PRIORITY_NAMES)))
    F[:, prioriser_qwen.ACTIONS] = np.array([[0.0], [0.5], [1.0]])
    out = prioriser_qwen.logit_actions(F)[:, prioriser_qwen.ACTIONS]
    assert out[:, 0] == pytest.approx([0.0, 0.5, 1.0])
    names = np.array(prioriser.PRIORITY_NAMES)
    kept = prioriser_qwen.without(("tache:verbe",))(np.ones((1, len(names))))[0]
    assert set(names[kept == 0]) == {n for n in names if n.startswith("tache:verbe")}


def test_l_ecart_apparie_est_nul_entre_deux_scores_egaux(pairs):
    h = prioriser_qwen.hits(pairs, np.ones(len(pairs)))
    assert len(h) == sum(p.label != "=" for p in pairs)
    assert prioriser_qwen.gap(h, h) == {"ecart": 0.0, "ic95": [0.0, 0.0]}
