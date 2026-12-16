"""Le système final de l'A/B Qwen4 (REGLE_SYSTEME_FINAL, qwen4_ab.py) : B7, règles par source,
N hors pli et seuils d'affichage, choisis sur la partie « choix » du jeu de réglage, contrôlés
une seule fois sur la partie « contrôle », garde-fous sur des étiquettes humaines.

Tout se calcule sur processeur, à partir des réponses de Qwen déjà reçues :

    uv run python -m packages.analyse.scoring.ml.qwen4_systeme --choisir     # choix seulement
    uv run python -m packages.analyse.scoring.ml.qwen4_systeme --controler   # une seule fois

Le contrôle refuse une seconde lecture (journal du rapport) : « relire le contrôle après un
changement » est interdit par la règle.
"""

from __future__ import annotations

import json
import sys
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from packages.analyse.rag.embeddings import FastEmbedder
from packages.analyse.scoring.ml import comprendre as C
from packages.analyse.scoring.ml import qwen4_ab as A
from packages.analyse.scoring.ml import tete_multi_domaine as T
from packages.analyse.scoring.ml.intents import VectorCache, cache_path

ACTIONS = C.ACTIONS
K = len(ACTIONS)
IX = {a: i for i, a in enumerate(ACTIONS)}
AGIR = A.AGIR
CANDIDATS = ("S0", "S1", "S2", "S3", "S4")  # du plus simple au plus riche
POIDS_N = tuple(round(x, 2) for x in np.arange(0.0, 3.01, 0.1))
BIAIS = tuple(round(x, 2) for x in np.arange(-2.0, 2.01, 0.25))
SEUILS = tuple(round(x, 2) for x in np.arange(0.0, 1.0001, 0.01))
CIBLE = 0.95
MIN_AFFICHEES = 50
TIRAGES, GRAINE = 1000, 0
CHOIX_PATH = Path(__file__).with_name("qwen4_systeme_choix.json")
CONTROLE_PATH = Path(__file__).with_name("qwen4_systeme_controle.json")
EPS = 1e-6


# --- règles par source ------------------------------------------------------------------------


def _field(card: dict, label: str) -> str | None:
    return next((v for k, v in card.get("fields", []) if k == label), None)


def permises(card: dict) -> frozenset[str] | None:
    """Les actions que la règle de la source permet ; None : aucune règle, Qwen décide."""
    source = card["source"]
    if source == "calendar":
        if _field(card, "Statut") == "annulée":
            return frozenset({"rien"})
        if _field(card, "Votre réponse") in ("pas encore répondu", "provisoire"):
            return frozenset({"repondre"})
        if _field(card, "Organisateur") == "vous" and _field(card, "Participants"):
            return frozenset({"preparer"})
    elif source == "task":
        if _field(card, "Statut") == "terminée":
            return frozenset({"rien"})
        verb = C.task_verb(card["title"])
        if verb is not None:
            return frozenset({verb})
    elif source == "mail":
        if _field(card, "De") == "vous":
            return frozenset({"rien"})
        if _field(card, "Copie") == "vous":
            return frozenset({"informer", "rien"})
    elif source == "file" and _field(card, "Modifié par") == "vous":
        return frozenset({"rien"})
    return None


def masque(cards: Sequence[dict]) -> np.ndarray:
    """0 pour une action permise, -inf sinon ; une ligne par carte."""
    m = np.zeros((len(cards), K))
    for i, c in enumerate(cards):
        allowed = permises(c)
        if allowed is not None:
            m[i] = [0.0 if a in allowed else -np.inf for a in ACTIONS]
    return m


# --- probabilités ---------------------------------------------------------------------------


def proba_qwen(answers: Sequence[dict | None]) -> np.ndarray:
    """P(action) de B7 ; sans probabilités, 1 sur l'action répondue ; sans réponse, uniforme
    (la règle compte une carte sans réponse comme fausse : traité à la mesure)."""
    out = np.full((len(answers), K), 1.0 / K)
    for i, a in enumerate(answers):
        if a is None:
            continue
        p = a.get("p_action")
        if p:
            out[i] = [p.get(x, 0.0) for x in ACTIONS]
        else:
            out[i] = [1.0 if x == a["action"] else 0.0 for x in ACTIONS]
    out = np.clip(out, EPS, None)
    return out / out.sum(axis=1, keepdims=True)


def _variant() -> dict:
    return json.loads(C.TEXT_REPORT_PATH.read_text(encoding="utf-8"))["variantes"][C.CANDIDATE]


def _first_word(title: str) -> str:
    words = C._ascii(title).split()
    return words[0] if words else ""


def n_hors_pli(cards: Sequence[dict], metiers: Sequence[str], log: Callable = print) -> np.ndarray:
    """P(action) de N appris sans le métier de la carte ; pour un fichier, sans le métier ni
    les fichiers d'entraînement de même premier mot d'intitulé. Mêmes réglages que N."""
    variant = _variant()
    cfg = variant["metiers"]["action"]["configuration"]
    config = C.Config(cfg["l2"], cfg["classes_pondérées"])
    embedder = FastEmbedder(C.DEFAULT_MODEL)
    cache = VectorCache(cache_path(embedder))
    examples, _ = C.training_examples()
    X = C.design([e.card for e in examples], embedder, variant["fiche"], cache, variant["texte"])
    y = C._codes(examples, "action")
    ex_metier = np.array([e.metier for e in examples])
    ex_word = np.array(
        [_first_word(e.card["title"]) if e.source == "file" else "" for e in examples]
    )
    Xc = C.design(list(cards), embedder, variant["fiche"], cache, variant["texte"])
    out = np.zeros((len(cards), K))
    # Un apprentissage par métier, et un pour ses fichiers sans aucun des premiers mots de ses
    # fichiers (plus strict que la règle, qui ne retire que le mot de chaque carte : même
    # garantie, 24 apprentissages au lieu d'environ 250, pour tenir le temps du 16/12).
    groups: dict[tuple[str, bool], list[int]] = {}
    for i, (c, m) in enumerate(zip(cards, metiers, strict=True)):
        groups.setdefault((m, c["source"] == "file"), []).append(i)
    for (m, is_file), idx in sorted(groups.items()):
        keep = ex_metier != m
        if is_file:
            words = {_first_word(cards[i]["title"]) for i in idx}
            keep &= ~np.isin(ex_word, sorted(words))
        log(f"N hors pli : {m}{' (fichiers)' if is_file else ''} ({len(idx)} cartes)")
        model = C.fit_softmax(X[keep], y[keep], K, config)
        out[idx] = model.proba(Xc[idx])
    return np.clip(out, EPS, None)


def n_complet(cards: Sequence[dict]) -> np.ndarray:
    """P(action) de N livré (cartes jamais vues à l'entraînement : garde-fous)."""
    reference = C.Reference.load(C.CANDIDATE_PATH)
    embedder = FastEmbedder(reference.embedder_name)
    X = C.design(
        list(cards), embedder, reference.fiche, VectorCache(cache_path(embedder)), reference.texte
    )
    return np.clip(reference.models["action"].proba(X), EPS, None)


# --- candidats ------------------------------------------------------------------------------


@dataclass(frozen=True)
class Params:
    candidat: str
    b: float = 0.0  # poids de log p(N), a = 1 (seul le rapport compte pour l'argmax)
    b_autres: float = 0.0  # S3 : poids pour les sources autres que le mail
    biais: tuple[float, ...] = (0.0,) * K

    def as_dict(self) -> dict:
        return {"candidat": self.candidat, "b_mail": self.b, "b_autres": self.b_autres} | {
            "biais": dict(zip(ACTIONS, self.biais, strict=True))
        }


def scores(
    p: Params, pq: np.ndarray, pn: np.ndarray, mask: np.ndarray, mail: np.ndarray
) -> np.ndarray:
    """Logits du candidat : log p(Qwen) [+ b·log p(N)] [+ biais] [+ masque des règles]."""
    z = np.log(pq)
    if p.candidat in ("S2", "S3", "S4"):
        b = np.where(mail, p.b, p.b_autres if p.candidat in ("S3", "S4") else p.b)
        z = z + b[:, None] * np.log(pn)
    if p.candidat == "S4":
        z = z + np.array(p.biais)
    if p.candidat != "S0":
        z = z + mask
    return z


def probas(z: np.ndarray) -> np.ndarray:
    z = z - z.max(axis=1, keepdims=True)
    e = np.exp(z)
    return e / e.sum(axis=1, keepdims=True)


def f1_pondere(pred: np.ndarray, y: np.ndarray, w: np.ndarray, k: int = K) -> float:
    """F1 macro sur les classes présentes dans la vérité, cartes pondérées."""
    scores_ = []
    for c in np.unique(y):
        tp = w[(pred == c) & (y == c)].sum()
        fp = w[(pred == c) & (y != c)].sum()
        fn = w[(pred != c) & (y == c)].sum()
        scores_.append(2 * tp / (2 * tp + fp + fn) if tp else 0.0)
    return float(np.mean(scores_)) if scores_ else 0.0


def ajuster(candidat: str, pq, pn, mask, mail, y, w) -> Params:
    """Les paramètres du candidat qui maximisent le F1 pondéré (grilles fixes)."""

    def f1(p: Params) -> float:
        return f1_pondere(scores(p, pq, pn, mask, mail).argmax(axis=1), y, w)

    if candidat in ("S0", "S1"):
        return Params(candidat)
    best = max((Params("S2", b, b) for b in POIDS_N), key=f1)
    if candidat == "S2":
        return best
    best = max(
        (Params("S3", bm, bo) for bm in POIDS_N for bo in POIDS_N), key=lambda p: (f1(p), -p.b)
    )
    if candidat == "S3":
        return best
    current = Params("S4", best.b, best.b_autres)
    for _ in range(3):  # montée par coordonnée, classe par classe
        for c in range(K):
            options = [
                Params(
                    "S4",
                    current.b,
                    current.b_autres,
                    current.biais[:c] + (v,) + current.biais[c + 1 :],
                )
                for v in BIAIS
            ]
            current = max(options, key=lambda p: (f1(p), -abs(p.biais[c])))
    return current


def oof(candidat: str, d: dict, folds: np.ndarray) -> np.ndarray:
    """Prédictions du candidat par validation croisée par métier sur le jeu de choix."""
    pred = np.zeros(len(d["y"]), int)
    for m in np.unique(folds):
        tr, te = folds != m, folds == m
        p = ajuster(candidat, *(d[k][tr] for k in ("pq", "pn", "mask", "mail", "y", "w")))
        pred[te] = scores(p, d["pq"][te], d["pn"][te], d["mask"][te], d["mail"][te]).argmax(axis=1)
    return pred


def ic_ecart(a: np.ndarray, b: np.ndarray, y: np.ndarray, w: np.ndarray, metric=f1_pondere) -> dict:
    """metric(a) − metric(b), intervalle apparié à 95 % (TIRAGES, GRAINE)."""
    rng = np.random.default_rng(GRAINE)
    n, diffs = len(y), []
    for _ in range(TIRAGES):
        ix = rng.integers(0, n, n)
        diffs.append(metric(a[ix], y[ix], w[ix]) - metric(b[ix], y[ix], w[ix]))
    va, vb = metric(a, y, w), metric(b, y, w)
    low, high = np.percentile(diffs, [2.5, 97.5])
    return {
        "a": round(va, 4),
        "b": round(vb, 4),
        "ecart": round(va - vb, 4),
        "ic95": [round(float(low), 4), round(float(high), 4)],
    }


# --- affichage ------------------------------------------------------------------------------


def groupes(P: np.ndarray, partition: dict[str, tuple[str, ...]]) -> np.ndarray:
    return np.stack(
        [P[:, [IX[a] for a in acts]].sum(axis=1) for acts in partition.values()], axis=1
    )


def affichage(P: np.ndarray, t1: float | None, t2: float | None) -> tuple[np.ndarray, np.ndarray]:
    """(place G3, verbe) : place 0 agir, 1 informer, 2 rien ; verbe : code d'action précise,
    K pour « Traiter », -1 pour « À traiter par vous » ou hors agir."""
    place = groupes(P, A.PARTITIONS["G3"]).argmax(axis=1)
    agir_ix = [IX[a] for a in AGIR]
    best = np.array(agir_ix)[P[:, agir_ix].argmax(axis=1)]
    verbe = np.full(len(P), -1)
    agir = place == 0
    if t1 is not None:
        precise = agir & (P[np.arange(len(P)), best] >= t1)
        verbe[precise] = best[precise]
    if t2 is not None:
        traiter = agir & (verbe == -1) & (P[:, IX["faire"]] + P[:, IX["repondre"]] >= t2)
        verbe[traiter] = K
    return place, verbe


def justes(verbe: np.ndarray, y: np.ndarray) -> np.ndarray:
    """Un verbe affiché est juste si l'action réelle est la sienne (faire ou repondre pour
    « Traiter ») ; -1 : pas de verbe."""
    traiter = np.isin(y, [IX["faire"], IX["repondre"]])
    return np.where(verbe == K, traiter, verbe == y)


def _part(mask: np.ndarray, ok: np.ndarray, w: np.ndarray) -> float | None:
    return float(w[mask & ok].sum() / w[mask].sum()) if mask.any() else None


def seuils(P: np.ndarray, y: np.ndarray, w: np.ndarray) -> dict:
    """t1 puis t2 : les plus bas qui donnent CIBLE de verbes justes (pondéré), au moins
    MIN_AFFICHEES cartes affichées ; None si aucun."""
    out: dict = {"t1": None, "t2": None}
    for t in SEUILS:
        _, v = affichage(P, t, None)
        shown = v >= 0
        if shown.sum() >= MIN_AFFICHEES and _part(shown, justes(v, y), w) >= CIBLE:
            out["t1"] = t
            break
    for t in SEUILS:
        _, v = affichage(P, out["t1"], t)
        shown = v == K
        if shown.sum() >= MIN_AFFICHEES and _part(shown, justes(v, y), w) >= CIBLE:
            out["t2"] = t
            break
    if out["t1"] is None:  # « echec » : la meilleure part obtenue, sans promettre de verbe
        parts = [
            (_part(v >= 0, justes(v, y), w), t)
            for t in SEUILS
            for v in [affichage(P, t, None)[1]]
            if (v >= 0).sum() >= MIN_AFFICHEES
        ]
        out["meilleure_part"] = round(max(parts)[0], 4) if parts else None
    return out


def rapport_affichage(P: np.ndarray, y: np.ndarray, w: np.ndarray, t: dict) -> dict:
    place, v = affichage(P, t["t1"], t["t2"])
    shown, ok = v >= 0, justes(v, y)
    agir = place == 0
    part = _part(shown, ok, w)
    rng = np.random.default_rng(GRAINE)
    boot = []
    for _ in range(TIRAGES):
        ix = rng.integers(0, len(y), len(y))
        value = _part(shown[ix], ok[ix], w[ix])
        if value is not None:
            boot.append(value)
    low = float(np.percentile(boot, 2.5)) if boot else None
    return {
        "verbes_affiches": int(shown.sum()),
        "part_justes": round(part, 4) if part is not None else None,
        "part_justes_ic95_bas": round(low, 4) if low is not None else None,
        "part_agir_avec_verbe_precis": round(_part(agir, (v >= 0) & (v < K), w) or 0.0, 4),
        "objectif_95": (
            "démontré"
            if low is not None and low >= CIBLE
            else "atteint"
            if part is not None and part >= CIBLE
            else "non atteint"
        ),
    }


# --- données --------------------------------------------------------------------------------


def _agir_humain(labels: dict) -> bool | None:
    """Arbitrage s'il existe, sinon l'avis commun, sinon le seul avis ; None si Théo et Paul
    se contredisent sans arbitrage, ou si personne n'a jugé."""
    final = {}
    for f, v in labels.items():
        if v["arbitrage"]:
            final[f] = v["arbitrage"]
        elif v["theo"] and v["paul"]:
            final[f] = v["theo"] if v["theo"] == v["paul"] else None
        else:
            final[f] = v["theo"] or v["paul"]
    if any(x == "oui" for x in final.values()):
        return True
    return None if None in final.values() else False


# REGLE_CONSIGNE, « ensuite » : V2 retenue remplace S0 ; ses réponses viennent de ses séries.
BASE = "V2"
SERIES_BASE = {
    "B7": {"reglage": (A.REGLAGE,), "parakweet": A.DISTILLATION},
    "V2": {
        "reglage": ("consigne_v2", "consigne_v2_choix", "consigne_v2_controle", "consigne_v2_fr"),
        "parakweet": "consigne_v2_pk",
    },
}


def reponses(names: Sequence[str], out: Path) -> dict[str, dict]:
    """Les réponses valides réunies de plusieurs séries."""
    valid: dict[str, dict] = {}
    for name in names:
        path = out / f"{name}_b7.jsonl"
        if path.exists():
            valid |= A._etat(path)[0]
    return valid


def charger(out: Path = A.QWEN_DIR, base: str = BASE, parties: Sequence[str] = ()) -> dict:
    """Le réglage et les réponses de la base ; refuse s'il manque une réponse pour les parties
    demandées (« choix », « controle », « mails_fr »)."""
    rows = A._read_jsonl(out / f"{A.REGLAGE}.jsonl")
    truth = {t["task_id"]: t for t in A._read_jsonl(out / f"{A.REGLAGE}_verite.jsonl")}
    valid = reponses(SERIES_BASE[base]["reglage"], out)
    b7 = reponses(SERIES_BASE["B7"]["reglage"], out)

    def part(r: dict) -> str:
        return truth[r["task_id"]].get("partie") or truth[r["task_id"]]["bloc"]

    missing = [r for r in rows if part(r) in parties and r["task_id"] not in valid]
    if missing:
        raise ValueError(f"{base} : {len(missing)} cartes sans réponse ({parties})")
    return {
        "rows": rows,
        "truth": truth,
        "answers": {r["task_id"]: valid.get(r["task_id"]) for r in rows},
        "b7": {r["task_id"]: b7.get(r["task_id"]) for r in rows},
        "base": base,
        "out": out,
    }


def bloc_simulateur(
    data: dict, partie: str, n_proba: Callable | None = None, log: Callable = print
) -> dict:
    rows = [r for r in data["rows"] if data["truth"][r["task_id"]].get("partie") == partie]
    truth = [data["truth"][r["task_id"]] for r in rows]
    cards = [r["card"] for r in rows]
    counts: dict[str, int] = {}
    for t in truth:
        counts[t["strate"]] = counts.get(t["strate"], 0) + 1
    metiers = np.array([t["metier"] for t in truth])
    pn = n_proba(cards, list(metiers)) if n_proba else n_hors_pli(cards, list(metiers), log)
    return {
        "pq": proba_qwen([data["answers"][r["task_id"]] for r in rows]),
        "pn": pn,
        "mask": masque(cards),
        "mail": np.array([c["source"] == "mail" for c in cards]),
        "y": np.array([IX[t["action"]] for t in truth]),
        # repondération aux fréquences du simulateur : effectif de la strate / cartes tirées
        "w": np.array([t["effectif_strate"] / counts[t["strate"]] for t in truth], float),
        "metier": metiers,
        "source": np.array([c["source"] for c in cards]),
        "sans_reponse": np.array([data["answers"][r["task_id"]] is None for r in rows]),
    }


def _pred(p: Params, d: dict) -> np.ndarray:
    pred = scores(p, d["pq"], d["pn"], d["mask"], d["mail"]).argmax(axis=1)
    return np.where(
        d.get("sans_reponse", np.zeros(len(pred), bool)), K, pred
    )  # sans réponse : faux


def mesures(pred: np.ndarray, d: dict) -> dict:
    out = {"F1_7": round(f1_pondere(pred, d["y"], d["w"]), 4)}
    for g in ("G3", "G2"):
        part = A.PARTITIONS[g]
        to = np.array([list(part).index(A.groupe_de(a, part)) for a in ACTIONS] + [len(part)])
        out[f"F1_{g}"] = round(f1_pondere(to[pred], to[d["y"]], d["w"]), 4)
    out["par_source"] = {
        s: round(f1_pondere(pred[m], d["y"][m], d["w"][m]), 4)
        for s in sorted(set(d["source"]))
        for m in [d["source"] == s]
    }
    return out


# --- choix ----------------------------------------------------------------------------------


def choisir(
    out: Path = A.QWEN_DIR,
    report_path: Path = CHOIX_PATH,
    n_proba: Callable | None = None,
    log: Callable = print,
) -> dict:
    """Validation croisée par métier sur le jeu de choix ; le candidat le plus simple dont
    l'écart au meilleur n'est pas significatif ; paramètres et seuils finals appris sur tout le
    jeu de choix. Le contrôle n'est pas lu."""
    data = charger(out, parties=("choix",))
    d = bloc_simulateur(data, "choix", n_proba, log)
    preds = {c: oof(c, d, d["metier"]) for c in CANDIDATS}
    f1 = {c: f1_pondere(p, d["y"], d["w"]) for c, p in preds.items()}
    best = max(CANDIDATS, key=lambda c: f1[c])
    gaps = {c: ic_ecart(preds[best], preds[c], d["y"], d["w"]) for c in CANDIDATS}
    chosen = next(c for c in CANDIDATS if c == best or gaps[c]["ic95"][0] <= 0)
    params = ajuster(chosen, d["pq"], d["pn"], d["mask"], d["mail"], d["y"], d["w"])
    # Seuils sur les probabilités hors pli du candidat retenu (comme sur des métiers nouveaux).
    P = np.zeros((len(d["y"]), K))
    for m in np.unique(d["metier"]):
        tr, te = d["metier"] != m, d["metier"] == m
        p = ajuster(chosen, *(d[k][tr] for k in ("pq", "pn", "mask", "mail", "y", "w")))
        P[te] = probas(scores(p, d["pq"][te], d["pn"][te], d["mask"][te], d["mail"][te]))
    t = seuils(P, d["y"], d["w"])
    report = {
        "regle": "REGLE_SYSTEME_FINAL",
        **A._commit(),
        "base": data["base"],
        "cartes_choix": len(d["y"]),
        "f1_hors_pli": {c: round(v, 4) for c, v in f1.items()},
        "meilleur": best,
        "ecarts_au_meilleur": gaps,
        "retenu": chosen,
        "parametres": params.as_dict(),
        "seuils": t,
        "mesures_hors_pli": {c: mesures(preds[c], d) for c in CANDIDATS},
    }
    _write(report_path, report)
    return report


# --- contrôle et garde-fous -----------------------------------------------------------------


def _auc(score: np.ndarray, y: np.ndarray) -> float:
    return T.auc(score, y)


def ic_auc(a: np.ndarray, b: np.ndarray, y: np.ndarray) -> dict:
    rng = np.random.default_rng(GRAINE)
    n, diffs = len(y), []
    for _ in range(TIRAGES):
        ix = rng.integers(0, n, n)
        if 0 < y[ix].sum() < n:
            diffs.append(_auc(a[ix], y[ix]) - _auc(b[ix], y[ix]))
    low, high = np.percentile(diffs, [2.5, 97.5])
    return {
        "systeme": round(_auc(a, y), 4),
        "S0": round(_auc(b, y), 4),
        "ic95": [round(float(low), 4), round(float(high), 4)],
    }


def _p_agir(p: Params, pq, pn, cards) -> np.ndarray:
    mail = np.array([c["source"] == "mail" for c in cards])
    P = probas(scores(p, pq, pn, masque(cards), mail))
    return P[:, [IX[a] for a in AGIR]].sum(axis=1)


def garde_fous(
    data: dict, params: Params, n_full: Callable = n_complet, out: Path = A.QWEN_DIR
) -> dict:
    """AUC « agir » du système face à S0 sur les mails français (avis humains) et sur les phrases
    Parakweet hors dev et hors tenu (étiquette humaine « demande »)."""
    result = {}
    fr = [r for r in data["rows"] if data["truth"][r["task_id"]]["bloc"] == "mails_fr"]
    agir = [_agir_humain(data["truth"][r["task_id"]]["etiquettes"]) for r in fr]
    keep = [i for i, a in enumerate(agir) if a is not None]
    cards = [fr[i]["card"] for i in keep]
    pq = proba_qwen([data["answers"][fr[i]["task_id"]] for i in keep])
    pn = n_full(cards)
    y = np.array([agir[i] for i in keep], int)
    double = np.array(
        [
            all(
                v["theo"] and v["paul"]
                for v in data["truth"][fr[i]["task_id"]]["etiquettes"].values()
            )
            for i in keep
        ],
        bool,
    )
    a, b = _p_agir(params, pq, pn, cards), _p_agir(Params("S0"), pq, pn, cards)
    result["mails_fr"] = {"mails": len(keep)} | ic_auc(a, b, y)
    if double.sum() and 0 < y[double].sum() < double.sum():
        result["mails_fr_doublement_juges"] = {"mails": int(double.sum())} | ic_auc(
            a[double], b[double], y[double]
        )
    valid = reponses((SERIES_BASE[data.get("base", "B7")]["parakweet"],), out)
    if valid:
        rows = [r for r in A._read_jsonl(out / f"{A.DISTILLATION}.jsonl") if r["task_id"] in valid]
        _, labels = T.load_parakweet()
        y = np.array([int(labels[int(r["task_id"][3:])]) for r in rows], int)
        if len(rows) and 0 < y.sum() < len(y):
            cards = [r["card"] for r in rows]
            pq = proba_qwen([valid[r["task_id"]] for r in rows])
            pn = n_full(cards)
            a, b = _p_agir(params, pq, pn, cards), _p_agir(Params("S0"), pq, pn, cards)
            result["parakweet"] = {"phrases": len(rows)} | ic_auc(a, b, y)
    return result


def controler(
    out: Path = A.QWEN_DIR,
    choix_path: Path = CHOIX_PATH,
    report_path: Path = CONTROLE_PATH,
    n_proba: Callable | None = None,
    n_full: Callable = n_complet,
    log: Callable = print,
) -> dict:
    """La lecture unique du contrôle : S0, S1 et le candidat retenu, garde-fous, affichage."""
    if report_path.exists():
        raise ValueError("le contrôle a déjà été lu : la règle interdit de le relire")
    choix = json.loads(choix_path.read_text(encoding="utf-8"))
    pr = choix["parametres"]
    params = Params(
        pr["candidat"], pr["b_mail"], pr["b_autres"], tuple(pr["biais"][a] for a in ACTIONS)
    )
    data = charger(out, parties=("controle", "mails_fr"))
    d = bloc_simulateur(data, "controle", n_proba, log)
    pred = {"S0": _pred(Params("S0"), d), "S1": _pred(Params("S1"), d), "retenu": _pred(params, d)}
    rows_c = [r for r in data["rows"] if data["truth"][r["task_id"]].get("partie") == "controle"]
    b7 = proba_qwen([data["b7"][r["task_id"]] for r in rows_c]).argmax(axis=1)
    gap = ic_ecart(pred["retenu"], pred["S0"], d["y"], d["w"])
    gap_s1 = ic_ecart(pred["S1"], pred["S0"], d["y"], d["w"])
    guards = garde_fous(data, params, n_full, out)
    guards_s1 = garde_fous(data, Params("S1"), n_full, out)

    def no_loss(g: dict) -> bool:
        return all(v["ic95"][1] >= 0 for k, v in g.items() if k in ("mails_fr", "parakweet"))

    if gap["ic95"][0] > 0 and no_loss(guards):
        final = params.candidat
    elif gap_s1["ic95"][1] >= 0 and no_loss(guards_s1):
        final = "S1"
    else:
        final = "S0"
    final_params = params if final == params.candidat else Params(final)
    P = probas(scores(final_params, d["pq"], d["pn"], d["mask"], d["mail"]))
    report = {
        "regle": "REGLE_SYSTEME_FINAL",
        **A._commit(),
        "cartes_controle": len(d["y"]),
        "candidat_du_choix": params.candidat,
        "ecart_au_S0": gap,
        "ecart_S1_au_S0": gap_s1,
        "base": data["base"],
        "ecart_au_B7": ic_ecart(pred["retenu"], b7, d["y"], d["w"]),
        "garde_fous": guards,
        "garde_fous_S1": guards_s1,
        "systeme_final": final,
        "mesures": {k: mesures(v, d) for k, v in pred.items()},
        "affichage": {"seuils": choix["seuils"]}
        | rapport_affichage(P, d["y"], d["w"], choix["seuils"]),
    }
    _write(report_path, report)
    return report


TACHE_FINALE = "M6, Qwen4 système final"
FINALE_PATH = Path(__file__).with_name("qwen4_lecture_finale.json")


def _params_final(choix: dict, controle: dict) -> Params:
    pr = choix["parametres"]
    params = Params(
        pr["candidat"], pr["b_mail"], pr["b_autres"], tuple(pr["biais"][a] for a in ACTIONS)
    )
    return (
        params
        if controle["systeme_final"] == params.candidat
        else Params(controle["systeme_final"])
    )


def lecture_finale(
    out: Path = A.QWEN_DIR,
    choix_path: Path = CHOIX_PATH,
    controle_path: Path = CONTROLE_PATH,
    report_path: Path = FINALE_PATH,
    journal: Path = C.JOURNAL,
    n_full: Callable = n_complet,
    check: Callable[[], None] = lambda: C.check_frozen(C.SERIES, C.FREEZES),
) -> dict:
    """La séance unique sur T-gen et T-démo (REGLE_SYSTEME_FINAL, « lecture_finale ») : N, B7,
    V2, le système retenu et son affichage, au journal ; bat N si la borne basse de l'écart sur
    T-gen est au-dessus de 0. Le dev mixte n'est pas décrit avec V2 : l'envoyer est interdit."""
    from datetime import UTC, datetime

    from packages.analyse.scoring.ml import prioriser

    choix = json.loads(choix_path.read_text(encoding="utf-8"))
    controle = json.loads(controle_path.read_text(encoding="utf-8"))
    params = _params_final(choix, controle)
    check()
    prioriser._refuse_reading(journal, A.QWEN_MODELE_SHA256, TACHE_FINALE)
    rows = A._read_jsonl(out / "consigne_v2_geles.jsonl")
    v2 = dict(
        zip(
            [r["task_id"] for r in rows],
            A._answers(out / "consigne_v2_geles_b7.jsonl", rows),
            strict=True,
        )
    )
    b7 = dict(
        zip(
            [r["task_id"] for r in rows], A._answers(out / f"{A.GELES}_b7.jsonl", rows), strict=True
        )
    )

    def f1(pred: np.ndarray, y: np.ndarray) -> float:
        return A.f1_present(pred, y, K)

    def grouped(pred: np.ndarray, y: np.ndarray, g: str) -> float:
        part = A.PARTITIONS[g]
        to = np.array([list(part).index(A.groupe_de(a, part)) for a in ACTIONS] + [len(part)])
        return A.f1_present(to[pred], to[y], len(part))

    results = {}
    for label, name in C.FROZEN_SETS.items():
        _, sources, truth = C.series_truth(name, C.SERIES)
        mine = [r for r in rows if r["task_id"].startswith(f"{label}:")]
        y = truth["action"]
        cards = [r["card"] for r in mine]
        pq = proba_qwen([v2[r["task_id"]] for r in mine])
        pn = n_full(cards)
        mail = np.array([c["source"] == "mail" for c in cards])
        P = probas(scores(params, pq, pn, masque(cards), mail))
        pred = {
            "N": pn.argmax(axis=1),
            "B7": A.codes([(b7[r["task_id"]] or {}).get("action") for r in mine], ACTIONS),
            "V2": A.codes([(v2[r["task_id"]] or {}).get("action") for r in mine], ACTIONS),
            "systeme": P.argmax(axis=1),
        }
        low, high = C.paired_diff_ci(f1, pred["systeme"], pred["N"], y)
        lb, hb = C.paired_diff_ci(f1, pred["systeme"], pred["B7"], y)
        results[label] = {
            "serie": name,
            "elements": len(y),
            "F1_7": {k: round(f1(v, y), 4) for k, v in pred.items()},
            "F1_G3": {k: round(grouped(v, y, "G3"), 4) for k, v in pred.items()},
            "F1_G2": {k: round(grouped(v, y, "G2"), 4) for k, v in pred.items()},
            "ecart_systeme_N": {
                "ecart": round(f1(pred["systeme"], y) - f1(pred["N"], y), 4),
                "ic95": [round(low, 4), round(high, 4)],
            },
            "ecart_systeme_B7": {
                "ecart": round(f1(pred["systeme"], y) - f1(pred["B7"], y), 4),
                "ic95": [round(lb, 4), round(hb, 4)],
            },
            "par_source": {
                s: {k: round(f1(v[m], y[m]), 4) for k, v in pred.items()}
                for s in sorted(set(sources))
                for m in [np.array([x == s for x in sources])]
            },
            "affichage": rapport_affichage(P, y, np.ones(len(y)), choix["seuils"]),
        }
    verdict = "bat N" if results["T-gen"]["ecart_systeme_N"]["ic95"][0] > 0 else "ne bat pas N"
    entry = {
        "date": datetime.now(UTC).isoformat(timespec="seconds"),
        "tache": TACHE_FINALE,
        **A._commit(),
        "modele": A.QWEN_MODELE,
        "modele_sha256": A.QWEN_MODELE_SHA256,
        "consigne": "B7 + V2 (REGLE_CONSIGNE)",
        "systeme": params.as_dict(),
        "regle": "REGLE_SYSTEME_FINAL (lecture_finale)",
        "metrique": "F1 sur les classes présentes, écart apparié 95 %",
        "dev_mixte": "non décrit avec V2 : envoyer le dev au serveur est interdit (REGLE_CONSIGNE)",
        "verdict": verdict,
        "resultats": results,
    }
    with journal.open("a", encoding="utf-8", newline="\n") as f:
        f.write(json.dumps(entry, ensure_ascii=False) + "\n")
    _write(report_path, entry)
    return entry


def _write(path: Path, data: dict) -> None:
    path.write_text(
        json.dumps(data, ensure_ascii=False, indent=1) + "\n", encoding="utf-8", newline="\n"
    )


def main(argv: Sequence[str] | None = None) -> int:
    argv = sys.argv[1:] if argv is None else list(argv)
    if argv == ["--choisir"]:
        r = choisir()
        print(
            json.dumps(
                {k: r[k] for k in ("f1_hors_pli", "meilleur", "retenu", "parametres", "seuils")},
                ensure_ascii=False,
                indent=1,
            )
        )
        return 0
    if argv == ["--controler"]:
        r = controler()
        print(
            json.dumps(
                {k: r[k] for k in ("ecart_au_S0", "garde_fous", "systeme_final", "affichage")},
                ensure_ascii=False,
                indent=1,
            )
        )
        return 0
    if argv == ["--lecture-finale"]:
        r = lecture_finale()
        print(r["verdict"])
        for k, v in r["resultats"].items():
            print(k, "F1_7", v["F1_7"], "G3", v["F1_G3"], "écart à N", v["ecart_systeme_N"])
        return 0
    print("usage : --choisir | --controler | --lecture-finale")
    return 2


if __name__ == "__main__":
    raise SystemExit(main())
