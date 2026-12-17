"""A/B : Qwen4-35B-A3B contre N pour comprendre l'action (protocole de David du 16/12).

Qwen4 tourne sur le serveur GPU de l'école jusqu'au 31/12, joint par un tunnel ssh depuis le
Wi-Fi du campus. Le client est `qwen_classer.py` de David (bibliothèque standard) : le guide
d'annotation (sections 1 à 3) en consigne, réflexion coupée, température 0, réponse contrainte par
une grammaire, P(action) lue sur le premier jeton. Qwen ne remplace que l'étage « comprendre »
(M6) : la priorité (M8) et la sélection (M9) ne changent pas dans cette expérience.

Le dev mixte, validé par Théo le 16/12, réunit trois blocs déjà étiquetés, sans annotation
nouvelle (consigne de David : plus de temps d'annotation). Les phrases Parakweet restent hors du
dépôt, dans `~/.cache/alliance-briefing/` : seuls des chiffres sont commités.

La règle de décision (`REGLE_QWEN4`, `verdict_qwen4`) est écrite, validée par Théo et commitée
avant toute requête au serveur sur ces jeux.

Déroulé (séries et réponses dans `~/.cache/alliance-briefing/qwen4/`, hors du dépôt) :

    uv run python -m packages.analyse.scoring.ml.qwen4_ab --exporter
    (tunnel ouvert, $env:QWEN_CLE dans le terminal)
    uv run python -m packages.analyse.scoring.ml.qwen4_ab --essai      # 3 cartes d'entraînement
    uv run python -m packages.analyse.scoring.ml.qwen4_ab --latence    # 50 cartes, une à la fois
    uv run python -m packages.analyse.scoring.ml.qwen4_ab --classer dev_mixte
    uv run python -m packages.analyse.scoring.ml.qwen4_ab --classer tenue
    uv run python -m packages.analyse.scoring.ml.qwen4_ab --mesurer

Au campus, une seule commande enchaîne tout par priorité, dans le temps donné (relançable) :

    uv run python -m packages.analyse.scoring.ml.qwen4_ab --exporter-campus   # avant, sans serveur
    uv run python -m packages.analyse.scoring.ml.qwen4_ab --campus 50

`--classer` reprend où il s'est arrêté : il ne classe que les cartes sans réponse valide et à
moins de deux tentatives (la passe et sa relance) ; il s'arrête après 8 erreurs d'affilée
(tunnel ou serveur coupé). `--mesurer` refuse une passe incomplète ou une consigne modifiée.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import random
import subprocess
import sys
import time
from collections import Counter
from collections.abc import Callable, Sequence
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import UTC, datetime
from pathlib import Path

import numpy as np

from packages.analyse.rag.embeddings import Embedder, FastEmbedder
from packages.analyse.scoring.ml import comprendre as C
from packages.analyse.scoring.ml import qwen_classer as Q
from packages.analyse.scoring.ml import tete_multi_domaine as T
from packages.analyse.scoring.ml.intents import CACHE_DIR, VectorCache, cache_path
from packages.collect.trainset import load

BLOCS = ("parakweet", "simulateur", "ancien_dev")

# Empreintes figées avec la règle : on mesure ce client, cette consigne et ce modèle, pas d'autres.
QWEN_CLASSER_SHA256 = "50089868062f18f1ed85c3df1d1eba59116cc607f189ad22e6638554a34139eb"
# sha256 de system_prompt(guide_text(guide), "7") + "\n" + grammar("7"), guide du 16/12.
CONSIGNE_SHA256 = "c0402e81d195e82cf3735ea52a391c84aaca2faaa3650fdd21769c5f0480d195"
QWEN_MODELE = "Qwen4-35B-A3B-ATX-24GB-1M-3.7bpw.gguf"
QWEN_MODELE_SHA256 = "d7fe8fa2a0afae96afedcbf2fd737dae38b4904d46a1d5b324f6f05979fbf3ab"

# --- règle de décision, fixée avant la mesure ----------------------------------------------------

# Validée par Théo le 16/12 avant toute mesure. Aveugle : Qwen n'a encore classé aucune carte de
# ces jeux. Elle remplace la mesure principale du protocole de David (dev de 104 cartes) par le
# dev mixte, plus grand et plus varié ; l'ancien dev en devient un bloc.
REGLE_QWEN4 = {
    "question": "avec le guide en consigne, Qwen4 classe-t-il l'action en 7 classes mieux que N ?",
    "bras": "A = N livré (comprendre_candidat.npz, inchangé) ; B7 = Qwen4, 7 actions, consigne "
    "unique de qwen_classer.py, sans variante",
    "dev": {
        "parakweet": "1 000 phrases tirées des 80 % appris de Parakweet (moitié de chaque "
        "étiquette, graine 0), annotées en 7 actions par Claude le 09/12, à l'aveugle ; carte "
        "parakweet_card (mail sans objet ni champs) ; anglais, texte réel",
        "simulateur": "cartes des personas tgen (achats-1, hotel-1, laboratoire-1, "
        "service_client-1) au premier brief, deux écrivains (gabarits, Gemma 2 9B), hors de "
        "tout élément gelé et de toute affaire qui en contient un : 794 cartes ; étiquettes "
        "par construction ; 4 sources, 20 alertes",
        "ancien_dev": "m6-dev-reel, 104 cartes (journée de Claire, jeu Graph de David), "
        "étiquettes finales du gel",
    },
    "mesure": "moyenne des F1 macro de l'action des trois blocs, un tiers chacun ; F1 de chaque "
    "bloc sur les classes présentes dans sa vérité (f1_present : une prédiction hors de ces "
    "classes compte comme fausse sans ajouter de zéro) ; écart B7 − N, intervalle apparié à "
    "95 %, 1 000 tirages, graine 0, cartes retirées dans chaque bloc",
    "retenu": "borne basse de l'écart au-dessus de 0, aucun bloc dont l'écart a sa borne haute "
    "sous 0, et pas de perte d'AUC « demande » tenue à part (borne haute de l'écart sous 0)",
    "sinon": "moins bon si la borne haute de l'écart est sous 0 ; non concluant sinon, avec la "
    "perte qui bloque s'il y en a une",
    "auc_tenue": "930 phrases Parakweet tenues à part (holdout, graine 0), étiquette humaine de "
    "Parakweet ; P(demande) = somme des 5 actions hors informer et rien, pour N "
    "(n_demand_score) comme pour Qwen ; écart apparié B7 − N",
    "reponses": "une passe par bras ; si le serveur coupe, seules les cartes manquantes sont "
    "relancées ; une carte sans réponse valide après une relance compte comme fausse pour B7",
    "objectif": "0,95 (David) : « atteint » si la mesure principale de B7 est ≥ 0,95, "
    "« démontré » si la borne basse de son intervalle l'est ; rapporté, hors verdict",
    "rapporte": "par bloc, classe, source et écrivain (gabarits, Gemma, réel) ; exactitude, "
    "matrices ; F1 au calcul de N (C._f1_action) pour les chiffres publiés ; urgence et alerte "
    "sans verdict (24 alertes) ; latence médiane et 95e centile, à froid et à chaud, sur 50 "
    "cartes tirées (graine 0) une requête à la fois, puis sur la passe complète à 8 en parallèle",
    "lecture_gelee": "seulement si B7 est retenu : une lecture de T-gen et T-démo (jugés par "
    "Théo seul), journalisée avec le commit, le modèle et les empreintes ; rapportée face à N, "
    "sans changer le verdict",
    "regroupements": "seulement si B7 est retenu, avec une règle à part écrite avant leur mesure",
    "interdit": "régler la consigne sur le dev mixte, l'AUC tenue ou les jeux gelés ; relire un "
    "jeu gelé après un réglage ; envoyer au serveur autre chose que ces jeux (synthétiques ou "
    "publics)",
    "biais": "étiquettes de Claude sur deux blocs (accord avec l'étiquette humaine de Parakweet "
    "75,7 %, kappa 0,51) et du générateur sur le troisième ; le bloc simulateur vient du "
    "générateur de N et Parakweet le prive de sa fiche ; le bloc simulateur partage les métiers "
    "de T-gen ; Préparer rare (43 cartes) ; Enron probablement vu à l'entraînement de Qwen",
    "portee": "retenu = Qwen candidat pour l'étage comprendre (M6) ; son branchement dans le "
    "brief (M8 réappris, M9, latence) suit un plan et une mesure à part ; le serveur de l'école "
    "s'arrête le 31/12",
    "aveugle": True,
}


# Règle des regroupements, validée par Théo le 16/12 et commitée avant toute mesure regroupée.
REGLE_REGROUPEMENTS = {
    "question": "regroupé selon ce que le manager fait de l'élément, B7 bat-il N regroupé ?",
    "bras": "B7 et N de REGLE_QWEN4, inchangés ; mêmes réponses, aucune requête nouvelle",
    "partitions": {
        "G3": "agir (decider, faire, repondre, preparer, relire) / informer / rien",
        "G2": "agir / ne pas agir (informer, rien)",
        "G5": "decider / traiter (faire, repondre) / preparer (preparer, relire) / informer / rien",
    },
    "calcul": "somme des probabilités des actions du groupe, puis groupe le plus probable ; "
    "sans probabilités, 1 sur l'action répondue ; sans réponse, faux",
    "mesure": "moyenne des F1 macro des trois blocs du dev mixte (f1_present) ; écart "
    "B7 − N, intervalle apparié à 95 %, 1 000 tirages, graine 0 (ic_stratifie)",
    "retenu": "borne basse de l'écart au-dessus de 0 et aucun bloc dont l'écart a sa borne "
    "haute sous 0",
    "sinon": "moins bon si la borne haute de l'écart est sous 0 ; non concluant sinon",
    "ordre": "G3, puis G2, puis G5 ; un regroupement n'a de verdict que si le précédent est "
    "retenu, sinon il est seulement décrit",
    "rapporte": "kappa, exactitude, part de la classe majoritaire, résultats par bloc et par "
    "source ; objectif 0,95 « atteint » ou « démontré » (borne basse), hors verdict",
    "auc_tenue": "pas de nouvelle mesure : P(agir) est la P(demande) de REGLE_QWEN4",
    "lecture_gelee": "T-gen et T-démo une seule fois, dans la même séance que B7 et le "
    "système final, au journal",
    "interdit": "ajouter ou changer une partition après lecture ; présenter la hausse de "
    "7 classes à un regroupement comme un progrès du modèle",
    "aveugle": "partiel : la matrice de confusion en 7 classes est publiée ; les scores "
    "regroupés n'ont pas été calculés avant ce commit",
}


# Règle du système final, validée par Théo le 16/12 (« Oui, avec 95 % »), commitée avant toute
# lecture des réponses de Qwen sur le jeu de réglage.
REGLE_SYSTEME_FINAL = {
    "question": "règles, N et seuils de confiance améliorent-ils B7 hors du dev ?",
    "candidats": {
        "S0": "B7, inchangé",
        "S1": "S0 + règles par source : elles limitent les actions permises, Qwen choisit "
        "parmi celles qui restent",
        "S2": "S1 + N : a·log p(Qwen) + b·log p(N), un seul couple de poids",
        "S3": "S2 avec des poids séparés pour les mails et pour les autres sources",
        "S4": "S3 + un biais par classe",
    },
    "regles": {
        "reunion": "annulée : rien ; sans réponse ou provisoire : repondre ; organisée par "
        "le manager avec d'autres participants : preparer",
        "tache": "terminée : rien ; sinon l'action du verbe de l'intitulé (TASK_VERBS) ; "
        "verbe inconnu : Qwen décide",
        "mail": "manager seulement en copie : informer ou rien ; envoyé par lui : rien",
        "fichier": "modifié par lui : rien ; aucune autre règle",
    },
    "n_hors_pli": "N appris sans le métier de la carte ; pour les fichiers, sans le métier "
    "ni le nom de fichier (premier mot)",
    "jeux": {
        "choix": "réglage, 9 métiers, 1 504 cartes du simulateur",
        "controle": "réglage, métiers agence, commercial et daf, 496 cartes, lu une fois",
        "garde_fous": "mails français générés, jugés par Théo ou Paul (agir ou non) ; "
        "phrases Parakweet hors dev et hors tenu, étiquette humaine ; jamais pour régler",
    },
    "mesure": "F1 macro de l'action en 7 classes, cartes repondérées aux fréquences du "
    "simulateur (effectif_strate) ; G3 et G2 rapportés",
    "choix": "validation croisée par métier sur le jeu de choix ; le candidat le plus simple "
    "dont l'écart au meilleur n'est pas significatif (95 %, 1 000 tirages, graine 0)",
    "accepte": "sur le contrôle, borne basse de l'écart au-dessus de 0 face à S0 ; et sur "
    "chaque garde-fou, pas de perte d'AUC « agir » (borne haute de l'écart sous 0)",
    "sinon": "S1 s'il ne perd ni sur le contrôle ni sur les garde-fous ; sinon S0",
    "affichage": {
        "place": "G3 du système retenu : agir, informer ou rien",
        "verbe": "si agir : l'action précise quand sa probabilité atteint t1 ; sinon "
        "« Traiter » quand P(faire) + P(repondre) atteint t2 ; sinon « À traiter par vous »",
        "juste": "l'action réelle est celle du verbe (faire ou repondre pour « Traiter ») ; "
        "un verbe sur une carte informer ou rien est faux",
        "seuils": "t1 puis t2 : les plus bas qui donnent 95 % de verbes justes sur le jeu de "
        "choix, avec au moins 50 cartes affichées ; jamais retouchés ensuite",
        "rapporte": "sur le contrôle : part de verbes justes, part des cartes « agir » avec "
        "un verbe précis ; « atteint » si 95 %, « démontré » si la borne basse l'atteint",
        "echec": "si aucun seuil n'atteint 95 %, aucun verbe précis n'est promis : on publie "
        "la meilleure part obtenue, sans baisser l'objectif après coup",
    },
    "alertes": "hors verdict : règle d'injection, plus N à son seuil figé (0,8603) ; la "
    "question d'alerte posée à Qwen aura sa propre règle",
    "consigne": "inchangée ici ; toute variante demande sa règle, avant la lecture finale",
    "lecture_finale": "une séance T-gen et T-démo, au journal : N, B7, regroupements, "
    "système retenu et affichage ; bat N si la borne basse de l'écart sur T-gen est au-dessus "
    "de 0 ; écart à B7 rapporté ; dev mixte décrit dans la même séance ; plus aucun réglage",
    "interdit": "régler sur le dev, le tenu, T-gen ou T-démo ; ajouter un candidat ou une "
    "règle après lecture du réglage ; relire le contrôle après un changement",
    "biais": "réglage synthétique, étiqueté par construction, du même générateur que N : les "
    "règles y sont justes par construction et les 95 % y seront plus faciles que sur du réel",
    "aveugle": "oui pour les réponses de Qwen sur le réglage, non lues ; les règles et N ont "
    "déjà été examinés sur les cartes d'entraînement",
}


def verdict_qwen4(
    ecart: tuple[float, float],
    blocs: dict[str, tuple[float, float]],
    auc_tenue: tuple[float, float],
) -> str:
    """Le verdict de REGLE_QWEN4 d'après les intervalles appariés (borne basse, borne haute) des
    écarts B7 − N : la mesure principale, chaque bloc, l'AUC « demande » tenue à part."""
    low, high = ecart
    if high < 0:
        return "moins bon"
    pertes = [nom for nom, (_, haute) in blocs.items() if haute < 0]
    if auc_tenue[1] < 0:
        pertes.append("auc_tenue")
    if low > 0 and not pertes:
        return "retenu"
    return f"non concluant (perte : {', '.join(pertes)})" if pertes else "non concluant"


# --- séries envoyées au serveur ------------------------------------------------------------------

QWEN_DIR = CACHE_DIR / "qwen4"  # hors du dépôt et de OneDrive : phrases Enron, réponses brutes
REPORT_PATH = Path(__file__).with_name("qwen4_ab.json")
GUIDE = C.ANNOTATIONS / "guide-annotation.md"
DEV, TENUE = "dev_mixte", "tenue"
TAILLES = {"parakweet": 1000, "simulateur": 794, "ancien_dev": 104}
TAILLE_TENUE = 930
PARALLELE = 8  # places du serveur
ARRET = 8  # erreurs d'affilée : tunnel ou serveur coupé, la passe s'arrête et se reprendra
TENTATIVES = 2  # la passe et sa relance (règle) ; ensuite la carte compte comme fausse
LATENCE_CARTES = 50
OBJECTIF = 0.95


def _sha_text(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def _read_jsonl(path: Path) -> list[dict]:
    if not path.exists():
        return []
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line]


def _jsonl(rows: Sequence[dict]) -> str:
    return "".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows)


def consigne(guide: Path = GUIDE) -> str:
    """La consigne de B7 ; refusée si elle n'est plus celle de la règle (guide modifié depuis)."""
    system = Q.system_prompt(Q.guide_text(guide), "7")
    if _sha_text(system + "\n" + Q.grammar("7")) != CONSIGNE_SHA256:
        raise ValueError("consigne différente de celle de la règle : mesure refusée")
    return system


def parakweet_bloc() -> tuple[list[dict], list[dict]]:
    """Les 1 000 phrases annotées par Claude, en cartes mail sans contexte."""
    sentences, _ = T.load_parakweet()
    labels = T.load_annotations()
    rows, truth = [], []
    for i in sorted(labels):
        task_id = f"pk-{i:05d}"
        rows.append({"task_id": task_id, "card": T.parakweet_card(sentences[i], i)})
        truth.append(
            {"task_id": task_id, "bloc": "parakweet", "ecrivain": "reel", "source": "mail"}
            | labels[i]
        )
    return rows, truth


def simulateur_bloc() -> tuple[list[dict], list[dict]]:
    """Les cartes des personas tgen au premier brief, deux écrivains, hors de toute affaire qui
    contient un élément gelé ; le contexte est celui de l'annotation (manager, jour du brief)."""
    frozen = C.frozen_items()
    data = C.CORPORA["gabarits"]
    rows, truth = [], []
    for key in load.personas("tgen", data=data):
        scenario = {r["item_id"]: r for r in load.load_scenario(key, data)}
        gelees = {r.get("case_id") for r in scenario.values() if r["item_id"] in frozen}
        first = C.first_briefs(load.load_items(key, data), scenario)
        contexts: dict = {}
        examples, _ = C.persona_examples(key, C.CORPORA, frozen)
        for e in examples:
            if e.case_id in gelees:
                continue
            day = first[e.item_id]
            if day not in contexts:
                contexts[day] = C.viewpoint(key, day).context
            task_id = f"sim-{e.writer}-{e.item_id}"
            rows.append({"task_id": task_id, "context": contexts[day], "card": e.card})
            truth.append(
                {"task_id": task_id, "bloc": "simulateur", "ecrivain": e.writer}
                | {"source": e.source}
                | e.labels
            )
    return rows, truth


def ancien_dev_bloc() -> tuple[list[dict], list[dict]]:
    """L'ancien dev, refusé s'il a changé depuis son gel : cartes, contexte, étiquettes finales."""
    cards, origins, codes_ = C._dev_set(C.SERIES)
    labels = C.dev_truth(C.SERIES)
    tasks = [t for t in C.load_series(C.SERIES / f"{C.DEV_SERIES}.jsonl") if t["task_id"] in labels]
    if [t["card"] for t in tasks] != cards:
        raise ValueError("ancien dev : cartes dans un ordre inattendu")
    rows, truth = [], []
    for n, t in enumerate(tasks):
        rows.append({"task_id": t["task_id"], "context": t.get("context", ""), "card": t["card"]})
        names = {target: C.TARGETS[target][int(codes_[target][n])] for target in C.TARGETS}
        truth.append(
            {"task_id": t["task_id"], "bloc": "ancien_dev", "ecrivain": origins[n]}
            | {"source": t["card"]["source"]}
            | names
        )
    return rows, truth


def tenue_bloc() -> tuple[list[dict], list[dict]]:
    """Les 930 phrases Parakweet tenues à part, avec leur étiquette humaine (1 : demande)."""
    sentences, y = T.load_parakweet()
    held = np.flatnonzero(T.holdout(y))
    rows = [
        {"task_id": f"pk-{i:05d}", "card": T.parakweet_card(sentences[i], int(i))} for i in held
    ]
    truth = [{"task_id": f"pk-{i:05d}", "demande": int(y[i])} for i in held]
    return rows, truth


def exporter(out: Path = QWEN_DIR) -> dict:
    """Écrit le dev mixte et le tenu à part (séries pour Qwen, vérités à part), contrôle les
    tailles de la règle ; refuse d'écraser une série différente déjà classée."""
    blocs = (parakweet_bloc(), simulateur_bloc(), ancien_dev_bloc())
    rows = [r for b in blocs for r in b[0]]
    truth = [v for b in blocs for v in b[1]]
    tailles = dict(Counter(v["bloc"] for v in truth))
    if tailles != TAILLES:
        raise ValueError(f"dev mixte inattendu : {tailles} au lieu de {TAILLES}")
    if len({r["task_id"] for r in rows}) != len(rows):
        raise ValueError("task_id en double dans le dev mixte")
    t_rows, t_truth = tenue_bloc()
    if len(t_rows) != TAILLE_TENUE:
        raise ValueError(f"tenu à part : {len(t_rows)} phrases au lieu de {TAILLE_TENUE}")
    out.mkdir(parents=True, exist_ok=True)
    files = {DEV: rows, f"{DEV}_verite": truth, TENUE: t_rows, f"{TENUE}_verite": t_truth}
    for name, data in files.items():
        path, text = out / f"{name}.jsonl", _jsonl(data)
        changed = path.exists() and path.read_text(encoding="utf-8") != text
        if changed and (out / f"{name}_b7.jsonl").exists():
            raise ValueError(f"{path.name} a changé alors que des réponses existent")
        path.write_text(text, encoding="utf-8", newline="\n")
    return {
        "dossier": str(out),
        "dev": tailles,
        "tenue": len(t_rows),
        "actions": dict(Counter(v["action"] for v in truth).most_common()),
        "alertes": sum(v["alerte"] == "oui" for v in truth),
        "sources": dict(Counter(v["source"] for v in truth).most_common()),
        "empreintes": {name: C._sha(out / f"{name}.jsonl") for name in (DEV, TENUE)},
    }


# --- passe de B7 sur le serveur ------------------------------------------------------------------


def panne(r: dict) -> bool:
    """Une erreur sans réponse du modèle (tunnel coupé, serveur arrêté ou en rechargement) : elle
    ne compte pas comme tentative (la règle juge les réponses de Qwen, pas la disponibilité du
    serveur partagé). Une requête refusée pour elle-même (HTTP 400) compte, elle ne passera pas
    mieux à la relance."""
    return "erreur" in r and "HTTP Error 400" not in r["erreur"]


def _etat(path: Path) -> tuple[dict[str, dict], Counter]:
    """Réponses valides (une action du guide) et nombre de tentatives, par carte ; les pannes du
    serveur restent écrites mais ne sont pas des tentatives."""
    valid, attempts = {}, Counter()
    for r in _read_jsonl(path):
        if panne(r):
            continue
        attempts[r["task_id"]] += 1
        if "erreur" not in r and r.get("action") in C.ACTIONS:
            valid[r["task_id"]] = r
    return valid, attempts


def _une(row: dict, args: argparse.Namespace, system: str, ordre: int, classify: Callable) -> dict:
    try:
        result = classify(row, args, system)
    except Exception as e:  # noqa: BLE001 réponse inattendue du serveur : notée, la carte se relance
        result = {"task_id": row["task_id"], "erreur": repr(e)}
    return result | {"ordre": ordre}


def classer(
    nom: str,
    parallele: int = PARALLELE,
    out: Path = QWEN_DIR,
    ids: Sequence[str] | None = None,
    sortie: str | None = None,
    classify: Callable = Q.classify,
    system: str | None = None,
    log: Callable[[str], None] = print,
    deadline: float | None = None,
) -> dict:
    """Une passe de B7 sur la série `nom` (ou ses cartes `ids`) : seules les cartes sans réponse
    valide et à moins de TENTATIVES tentatives, chaque réponse écrite dès qu'elle arrive ; arrêt
    après ARRET erreurs d'affilée, ou à l'heure `deadline` (time.time()). Clé et adresse :
    $env:QWEN_CLE et $env:QWEN_URL."""
    key = os.environ.get("QWEN_CLE", "")
    if not key and classify is Q.classify:
        raise ValueError("clé absente : $env:QWEN_CLE")
    url = os.environ.get("QWEN_URL", "http://127.0.0.1:8092/v1")
    args = argparse.Namespace(url=url, cle=key, etiquettes="7")
    system = consigne() if system is None else system
    rows = _read_jsonl(out / f"{nom}.jsonl")
    if ids is not None:
        wanted = set(ids)
        rows = [r for r in rows if r["task_id"] in wanted]
    path = out / f"{sortie or nom}_b7.jsonl"
    done = _read_jsonl(path)
    valid, attempts = _etat(path)
    todo = [r for r in rows if r["task_id"] not in valid and attempts[r["task_id"]] < TENTATIVES]
    passe = 1 + max((r.get("passe", 0) for r in done), default=0)
    log(f"{nom} : {len(todo)} cartes à classer (passe {passe}, {parallele} en parallèle)")
    written = errors = streak = 0
    start = time.time()
    pool = ThreadPoolExecutor(parallele)
    try:
        with path.open("a", encoding="utf-8", newline="\n") as f:
            futures = [pool.submit(_une, r, args, system, n, classify) for n, r in enumerate(todo)]
            for future in as_completed(futures):
                result = future.result() | {"passe": passe, "parallele": parallele}
                f.write(json.dumps(result, ensure_ascii=False) + "\n")
                f.flush()
                written += 1
                streak = streak + 1 if "erreur" in result else 0
                errors += "erreur" in result
                if written % 100 == 0:
                    log(f"  {written}/{len(todo)} ({time.time() - start:.0f} s, {errors} erreurs)")
                if streak >= ARRET:
                    log(f"{ARRET} erreurs d'affilée : passe arrêtée (tunnel ou serveur ?)")
                    break
                if deadline is not None and time.time() > deadline:
                    log("temps écoulé : passe arrêtée, elle reprendra au prochain lancement")
                    break
    finally:
        pool.shutdown(wait=True, cancel_futures=True)
    valid, attempts = _etat(path)
    left = [r for r in rows if r["task_id"] not in valid and attempts[r["task_id"]] < TENTATIVES]
    final = [r for r in rows if r["task_id"] not in valid and attempts[r["task_id"]] >= TENTATIVES]
    summary = {
        "serie": nom,
        "passe": passe,
        "ecrites": written,
        "erreurs": errors,
        "valides": sum(r["task_id"] in valid for r in rows),
        "a_relancer": len(left),
        "sans_reponse_definitive": len(final),
        "duree_s": round(time.time() - start, 1),
    }
    log(json.dumps(summary, ensure_ascii=False))
    return summary


def latence(out: Path = QWEN_DIR, n: int = LATENCE_CARTES, **kwargs) -> dict:
    """La latence une requête à la fois : `n` cartes du dev mixte tirées à graine fixe, réponses
    à part (`latence_b7.jsonl`), jamais comptées dans la mesure."""
    rows = _read_jsonl(out / f"{DEV}.jsonl")
    chosen = np.random.default_rng(T.SEED).choice(len(rows), min(n, len(rows)), replace=False)
    ids = [rows[i]["task_id"] for i in sorted(chosen.tolist())]
    return classer(DEV, parallele=1, out=out, ids=ids, sortie="latence", **kwargs)


def essai(out: Path = QWEN_DIR, n: int = 3, **kwargs) -> list[dict]:
    """Contrôle du tunnel, de la clé et de la grammaire sur `n` cartes d'une persona
    d'entraînement du simulateur (permis par la règle) : rien du dev mixte ni du tenu à part."""
    key = load.personas("train", data=C.CORPORA["gabarits"])[0]
    examples, _ = C.persona_examples(key, C.CORPORA, C.frozen_items())
    rows = [{"task_id": f"essai-{e.writer}-{e.item_id}", "card": e.card} for e in examples[:n]]
    out.mkdir(parents=True, exist_ok=True)
    (out / "essai.jsonl").write_text(_jsonl(rows), encoding="utf-8", newline="\n")
    (out / "essai_b7.jsonl").unlink(missing_ok=True)
    classer("essai", parallele=1, out=out, **kwargs)
    truth = {f"essai-{e.writer}-{e.item_id}": e.labels["action"] for e in examples[:n]}
    return [r | {"attendu": truth[r["task_id"]]} for r in _read_jsonl(out / "essai_b7.jsonl")]


# --- séries du campus, envoyées seulement si B7 est retenu -----------------------------------------

GELES = "geles_elements"  # lecture de la règle : T-gen et T-démo, carte et contexte comme le dev
INTEGRATION = "integration"  # cartes du brief appris, sans contexte, comme dans learned.py
DISTILLATION = "distillation"  # phrases Parakweet apprises hors du dev, étiquetées par Qwen
TAILLE_GELES = 210  # 150 éléments de T-gen, 60 de T-démo
# Groupes de l'intégration, du plus utile au moins utile : une carte n'est envoyée qu'une fois,
# dans le premier groupe qui la contient.
GROUPES = (
    "paires_entrainement",  # M8 réappris : les paires jugées par Claude (tours 1 à 3)
    "jours_lot3",  # mesure du brief : les 6 journées annotées par le lot 3
    "paires_geles",  # lecture de M8 : paires et affaires de T-gen, paires de T-démo
    "jours_demo",  # les autres journées de démo : démo rejouée après le 31/12, latence du brief
)
# Journées annotées par le lot 3 (origin/l3/feat/annotations-dev, eval/annotations/dev).
JOURS_LOT3 = ("2026-10-05", "2026-10-08", "2026-10-09", "2026-10-12", "2026-10-13", "2026-10-15")
DEBIT = 24 / 10.5  # cartes par seconde à 8 en parallèle (essai de David, 16/12) : estimation


def card_key(context: str, card: dict) -> str:
    """L'empreinte d'une question posée à Qwen : la consigne et le message exact que
    qwen_classer lui envoie (contexte, puis la carte en texte). Clé du cache des réponses."""
    message = (context + "\n\n" + Q.card_text(card)).strip()
    return _sha_text(CONSIGNE_SHA256 + "\n" + message)


def geles_rows() -> list[dict]:
    """Les éléments jugés de T-gen et T-démo, avec leur contexte, comme le dev."""
    rows = []
    for label, name in C.FROZEN_SETS.items():
        judged = C.final_labels(name, C.SERIES)  # seulement pour garder les cartes jugées
        for t in C.load_series(C.SERIES / f"{name}.jsonl"):
            if t["task_id"] in judged:
                task_id = f"{label}:{t['task_id']}"
                rows.append(
                    {"task_id": task_id, "context": t.get("context", ""), "card": t["card"]}
                )
    return rows


def series_cards(name: str) -> list[dict]:
    """Toutes les cartes d'une série d'annotation : élément, paire (a, b) ou affaires (items)."""
    out = []
    for task in C.load_series(C.SERIES / f"{name}.jsonl"):
        for side in ("card", "a", "b"):
            shown = task.get(side)
            if shown is not None:
                out += shown.get("items", [shown])
    return out


class _Recorder:
    """Un scoreur qui garde les cartes que le score appris lirait, sans rien noter."""

    def __init__(self) -> None:
        self.cards: list[dict] = []

    def score_cases(self, cases: Sequence, items: Sequence, user: str, now: object) -> dict:
        from packages.analyse.scoring.learned import brief_cards

        self.cards += brief_cards(cases, items, user, now)[2]
        return {}


def demo_cards(day: str) -> list[dict]:
    """Les cartes du brief appris d'une journée de démo, construites par `learned.brief_cards`."""
    from contracts import demo_data
    from packages.analyse.brief import generate_brief

    recorder = _Recorder()
    generate_brief(demo_data.load_items(day), demo_data.DEFAULT_USER, day, scorer=recorder)
    return recorder.cards


def integration_rows() -> tuple[list[dict], list[dict]]:
    """Les cartes de l'intégration, sans contexte, chacune une fois, groupes dans l'ordre."""
    from contracts import demo_data
    from packages.analyse.scoring.ml import jeux_m5, prioriser

    frozen_pairs = (jeux_m5.NAMES["paires"], jeux_m5.NAMES["affaires"], jeux_m5.NAMES["demo"])
    sources = {
        "paires_entrainement": lambda: [
            c for n in prioriser.drawn_rounds() for c in series_cards(prioriser.round_name(n))
        ],
        "jours_lot3": lambda: [c for day in JOURS_LOT3 for c in demo_cards(day)],
        "paires_geles": lambda: [c for name in frozen_pairs for c in series_cards(name)],
        "jours_demo": lambda: [
            c
            for day in demo_data.available_days()
            if day not in JOURS_LOT3
            for c in demo_cards(day)
        ],
    }
    rows, groups, seen = [], [], set()
    for group in GROUPES:
        for card in sources[group]():
            key = card_key("", card)
            if key in seen:
                continue
            seen.add(key)
            rows.append({"task_id": f"int-{key[:20]}", "card": card})
            groups.append({"task_id": f"int-{key[:20]}", "groupe": group, "cle": key})
    return rows, groups


def distillation_rows() -> list[dict]:
    """Les phrases Parakweet apprises (80 %) hors des 1 000 du dev : jamais le tenu à part."""
    sentences, y = T.load_parakweet()
    taken = set(T.annotation_sample(y).tolist())
    train = np.flatnonzero(~T.holdout(y))
    return [
        {"task_id": f"pk-{i:05d}", "card": T.parakweet_card(sentences[i], int(i))}
        for i in train.tolist()
        if i not in taken
    ]


def exporter_campus(out: Path = QWEN_DIR) -> dict:
    """Écrit les séries à envoyer seulement si B7 est retenu, et le temps estimé de chacune."""
    geles = geles_rows()
    if len(geles) != TAILLE_GELES:
        raise ValueError(f"jeux gelés : {len(geles)} éléments au lieu de {TAILLE_GELES}")
    integration, groups = integration_rows()
    distillation = distillation_rows()
    out.mkdir(parents=True, exist_ok=True)
    files = {
        GELES: geles,
        INTEGRATION: integration,
        f"{INTEGRATION}_groupes": groups,
        DISTILLATION: distillation,
    }
    for name, data in files.items():
        path, text = out / f"{name}.jsonl", _jsonl(data)
        changed = path.exists() and path.read_text(encoding="utf-8") != text
        if changed and (out / f"{name}_b7.jsonl").exists():
            raise ValueError(f"{path.name} a changé alors que des réponses existent")
        path.write_text(text, encoding="utf-8", newline="\n")
    sizes = {GELES: len(geles)} | dict(Counter(g["groupe"] for g in groups))
    sizes[DISTILLATION] = len(distillation)
    return {
        "cartes": sizes,
        "minutes_estimees": {k: round(v / DEBIT / 60, 1) for k, v in sizes.items()},
    }


# --- mesure ----------------------------------------------------------------------------------------


def f1_present(pred: np.ndarray, truth: np.ndarray, k: int) -> float:
    """F1 macro sur les classes présentes dans la vérité : une prédiction hors de ces classes (ou
    sans réponse, code k) compte comme fausse, sans ajouter de zéro à la moyenne."""
    scores = [s[2] for s in C.per_class(pred, truth, k) if s[3]]
    return float(np.mean(scores)) if scores else 0.0


def codes(names: Sequence[str | None], classes: Sequence[str]) -> np.ndarray:
    """Les codes des classes ; une réponse absente ou inconnue prend le code len(classes)."""
    return np.array([classes.index(x) if x in classes else len(classes) for x in names], int)


def p_demande(pred: dict | None) -> float:
    """P(demande) de B7 : somme des probabilités des 5 actions demandes au premier jeton ; sans
    probabilités, 1 ou 0 selon l'action répondue ; sans réponse, 0,5 (sans information)."""
    if not pred:
        return 0.5
    if pred.get("p_action"):
        return float(sum(p for a, p in pred["p_action"].items() if a not in T.NOT_DEMAND))
    return float(pred["action"] not in T.NOT_DEMAND)


def ic_stratifie(
    score: Callable[[np.ndarray, np.ndarray], float],
    a: np.ndarray,
    b: np.ndarray,
    truth: np.ndarray,
    blocs: dict[str, np.ndarray],
    draws: int = C.DIFF_DRAWS,
    seed: int = T.SEED,
) -> dict:
    """Moyenne par bloc de score(a) − score(b) (un tiers chacun pour trois blocs), intervalle
    apparié à 95 % avec les cartes tirées dans chaque bloc ; et l'intervalle de a seul."""

    def mean(pred: np.ndarray, idx: dict[str, np.ndarray]) -> float:
        return float(np.mean([score(pred[ix], truth[ix]) for ix in idx.values()]))

    rng = np.random.default_rng(seed)
    diffs, alone = [], []
    for _ in range(draws):
        idx = {k: ix[rng.integers(0, len(ix), len(ix))] for k, ix in blocs.items()}
        value = mean(a, idx)
        diffs.append(value - mean(b, idx))
        alone.append(value)
    va, vb = mean(a, blocs), mean(b, blocs)
    return {
        "B7": round(va, 4),
        "N": round(vb, 4),
        "ecart": round(va - vb, 4),
        "ic95": [round(float(x), 4) for x in np.percentile(diffs, [2.5, 97.5])],
        "ic95_B7": [round(float(x), 4) for x in np.percentile(alone, [2.5, 97.5])],
    }


def _paired(score: Callable, a: np.ndarray, b: np.ndarray, truth: np.ndarray) -> dict:
    low, high = C.paired_diff_ci(score, a, b, truth)
    va, vb = score(a, truth), score(b, truth)
    return {
        "B7": round(va, 4),
        "N": round(vb, 4),
        "ecart": round(va - vb, 4),
        "ic95": [round(low, 4), round(high, 4)],
    }


def _alertes(pred: np.ndarray, truth: np.ndarray) -> dict:
    tp = int(((pred == 1) & (truth == 1)).sum())
    return {
        "trouvees": tp,
        "fausses": int(((pred == 1) & (truth == 0)).sum()),
        "rappel": round(tp / max(int((truth == 1).sum()), 1), 4),
    }


def comparer(truth: Sequence[dict], qwen: Sequence[dict | None], n: dict[str, list[str]]) -> dict:
    """B7 face à N sur le dev mixte : mesure principale de la règle et descriptifs.

    `truth` : vérités (bloc, écrivain, source, action, urgence, alerte) ; `qwen` : la réponse
    valide de B7 par carte, None si aucune ; `n` : les prédictions de N par cible."""
    k = len(C.ACTIONS)
    y = codes([v["action"] for v in truth], C.ACTIONS)
    q = codes([p["action"] if p else None for p in qwen], C.ACTIONS)
    nn = codes(n["action"], C.ACTIONS)

    def f1(pred: np.ndarray, t: np.ndarray) -> float:
        return f1_present(pred, t, k)

    def where(field: str, value: str) -> np.ndarray:
        return np.flatnonzero([v[field] == value for v in truth])

    blocs = {b: where("bloc", b) for b in BLOCS if any(v["bloc"] == b for v in truth)}
    per_bloc = {}
    for name, ix in blocs.items():
        per_bloc[name] = {"cartes": len(ix)} | _paired(f1, q[ix], nn[ix], y[ix])
        per_bloc[name]["exactitude"] = {
            "B7": round(float((q[ix] == y[ix]).mean()), 4),
            "N": round(float((nn[ix] == y[ix]).mean()), 4),
        }
        complete = bool((q[ix] < k).all())  # le calcul de N ne connaît pas « sans réponse »
        per_bloc[name]["f1_calcul_N"] = {
            "B7": round(C._f1_action(q[ix], y[ix]), 4) if complete else None,
            "N": round(C._f1_action(nn[ix], y[ix]), 4),
        }

    def subsets(field: str) -> dict:
        return {
            value: {
                "cartes": len(ix),
                "B7": round(f1(q[ix], y[ix]), 4),
                "N": round(f1(nn[ix], y[ix]), 4),
            }
            for value in sorted({v[field] for v in truth})
            for ix in [where(field, value)]
        }

    scores_q, scores_n = C.per_class(q, y, k), C.per_class(nn, y, k)
    per_class = {
        action: {
            "cartes": scores_q[c][3],
            "B7": [round(x, 4) for x in scores_q[c][:3]],
            "N": [round(x, 4) for x in scores_n[c][:3]],
        }
        for c, action in enumerate(C.ACTIONS)
    }
    confusion = {
        arm: [[int(((y == t) & (pred == p)).sum()) for p in range(k + 1)] for t in range(k)]
        for arm, pred in (("B7", q), ("N", nn))
    }
    urg = C.TARGETS["urgence"]
    y_u = codes([v["urgence"] for v in truth], urg)
    q_u = codes([p["urgence"] if p else None for p in qwen], urg)
    n_u = codes(n["urgence"], urg)
    y_a = np.array([v["alerte"] == "oui" for v in truth], int)
    q_a = np.array([bool(p) and p["alerte"] == "oui" for p in qwen], int)
    n_a = np.array([a == "oui" for a in n["alerte"]], int)
    return {
        "cartes": len(truth),
        "principale": ic_stratifie(f1, q, nn, y, blocs),
        "par_bloc": per_bloc,
        "par_source": subsets("source"),
        "par_ecrivain": subsets("ecrivain"),
        "par_classe": per_class,
        "confusion_colonnes": [*C.ACTIONS, "sans_reponse"],
        "confusion": confusion,
        "urgence_f1": {
            "B7": round(f1_present(q_u, y_u, len(urg)), 4),
            "N": round(f1_present(n_u, y_u, len(urg)), 4),
        },
        "alertes": {"reelles": int(y_a.sum()), "B7": _alertes(q_a, y_a), "N": _alertes(n_a, y_a)},
        "sans_reponse": int((q == k).sum()),
    }


def comparer_tenue(
    truth: Sequence[dict], qwen: Sequence[dict | None], n_scores: np.ndarray
) -> dict:
    """AUC « demande » de B7 et de N sur le tenu à part, étiquette humaine de Parakweet."""
    y = np.array([v["demande"] for v in truth], int)
    scores = np.array([p_demande(p) for p in qwen])
    return (
        {"phrases": len(y)}
        | _paired(T.auc, scores, np.asarray(n_scores), y)
        | {
            "sans_reponse": sum(p is None for p in qwen),
            "sans_probabilites": sum(bool(p) and not p.get("p_action") for p in qwen),
        }
    )


def latences(preds: Sequence[dict], froides: int) -> dict:
    """Latence par carte de la première passe : les `froides` premières requêtes (une par place,
    qui lisent la consigne) à part des suivantes ; médiane et 95e centile."""
    first = [p for p in preds if p.get("passe") == 1 and "latence_s" in p]

    def summary(values: list[float]) -> dict | None:
        if not values:
            return None
        return {
            "requetes": len(values),
            "mediane_s": round(float(np.median(values)), 3),
            "p95_s": round(float(np.percentile(values, 95)), 3),
        }

    tokens = [p["jetons_prompt"] for p in first if p.get("jetons_prompt")]
    return {
        "froid": summary([p["latence_s"] for p in first if p["ordre"] < froides]),
        "chaud": summary([p["latence_s"] for p in first if p["ordre"] >= froides]),
        "jetons_prompt_median": int(np.median(tokens)) if tokens else None,
    }


def _answers(path: Path, rows: Sequence[dict]) -> list[dict | None]:
    """La réponse valide de chaque carte ; refuse une passe incomplète (règle : une carte compte
    comme fausse seulement après sa relance)."""
    valid, attempts = _etat(path)
    left = [r for r in rows if r["task_id"] not in valid and attempts[r["task_id"]] < TENTATIVES]
    if left:
        raise ValueError(f"{path.name} : {len(left)} cartes à classer ou à relancer d'abord")
    return [valid.get(r["task_id"]) for r in rows]


def _commit() -> dict:
    files = [Path(__file__), Path(Q.__file__)]
    head = subprocess.run(["git", "rev-parse", "HEAD"], capture_output=True, text=True, check=True)
    dirty = subprocess.run(["git", "diff", "--quiet", "HEAD", "--", *map(str, files)], check=False)
    return {"commit": head.stdout.strip(), "code_modifie_depuis": dirty.returncode != 0}


def mesurer(
    out: Path = QWEN_DIR,
    report_path: Path = REPORT_PATH,
    embedder: Embedder | None = None,
    log: Callable[[str], None] = print,
) -> dict:
    """La mesure de la règle : N sur les mêmes cartes, B7 lu dans ses réponses, verdict ; le
    rapport (chiffres seulement) est écrit dans le dépôt."""
    consigne()
    rows, truth = _read_jsonl(out / f"{DEV}.jsonl"), _read_jsonl(out / f"{DEV}_verite.jsonl")
    t_rows = _read_jsonl(out / f"{TENUE}.jsonl")
    t_truth = _read_jsonl(out / f"{TENUE}_verite.jsonl")
    qwen, qwen_t = (
        _answers(out / f"{DEV}_b7.jsonl", rows),
        _answers(out / f"{TENUE}_b7.jsonl", t_rows),
    )
    reference = C.Reference.load(C.CANDIDATE_PATH)
    embedder = embedder or FastEmbedder(reference.embedder_name)
    cache = VectorCache(cache_path(embedder))
    log("N sur le dev mixte et le tenu à part…")
    X = C.design([r["card"] for r in rows], embedder, reference.fiche, cache, reference.texte)
    X_t = C.design([r["card"] for r in t_rows], embedder, reference.fiche, cache, reference.texte)
    dev = comparer(truth, qwen, reference.predict(X))
    tenue = comparer_tenue(t_truth, qwen_t, T.n_demand_score(reference, X_t))
    main = dev["principale"]
    blocs = {b: tuple(v["ic95"]) for b, v in dev["par_bloc"].items()}
    result = {
        "regle": "REGLE_QWEN4",
        **_commit(),
        "N": {"modele": C.CANDIDATE_PATH.name, "sha256": C._sha(C.CANDIDATE_PATH)},
        "B7": {
            "modele": QWEN_MODELE,
            "sha256": QWEN_MODELE_SHA256,
            "consigne_sha256": CONSIGNE_SHA256,
        },
        "series_sha256": {name: C._sha(out / f"{name}.jsonl") for name in (DEV, TENUE)},
        "pannes_serveur": {
            name: sum(panne(r) for r in _read_jsonl(out / f"{name}_b7.jsonl"))
            for name in (DEV, TENUE)
        },
        "dev_mixte": dev,
        "auc_tenue": tenue,
        "latence": {
            "une_a_la_fois": latences(_read_jsonl(out / "latence_b7.jsonl"), 1),
            "passe_8": latences(_read_jsonl(out / f"{DEV}_b7.jsonl"), PARALLELE),
        },
        "objectif_095": (
            "démontré"
            if main["ic95_B7"][0] >= OBJECTIF
            else "atteint"
            if main["B7"] >= OBJECTIF
            else "non atteint"
        ),
        "verdict": verdict_qwen4(tuple(main["ic95"]), blocs, tuple(tenue["ic95"])),
    }
    report_path.write_text(
        json.dumps(result, ensure_ascii=False, indent=1) + "\n", encoding="utf-8", newline="\n"
    )
    return result


# --- regroupements (REGLE_REGROUPEMENTS) -----------------------------------------------------------

AGIR = ("decider", "faire", "repondre", "preparer", "relire")
PARTITIONS: dict[str, dict[str, tuple[str, ...]]] = {
    "G3": {"agir": AGIR, "informer": ("informer",), "rien": ("rien",)},
    "G2": {"agir": AGIR, "ne_pas_agir": ("informer", "rien")},
    "G5": {
        "decider": ("decider",),
        "traiter": ("faire", "repondre"),
        "preparer": ("preparer", "relire"),
        "informer": ("informer",),
        "rien": ("rien",),
    },
}
REGROUPEMENTS_PATH = Path(__file__).with_name("qwen4_regroupements.json")


def regrouper(p: dict | None, action: str | None, groups: dict[str, tuple[str, ...]]) -> str | None:
    """Le groupe le plus probable (somme des probabilités de ses actions) ; sans probabilités,
    1 sur l'action répondue ; sans réponse valide, None (compté faux)."""
    if action not in C.ACTIONS:
        return None
    probs = p or {action: 1.0}
    sums = {g: sum(probs.get(a, 0.0) for a in acts) for g, acts in groups.items()}
    return max(sums, key=sums.get)


def groupe_de(action: str, groups: dict[str, tuple[str, ...]]) -> str:
    return next(g for g, acts in groups.items() if action in acts)


def kappa(pred: np.ndarray, truth: np.ndarray, k: int) -> float:
    """Kappa de Cohen ; une prédiction absente (code k) n'est jamais d'accord."""
    n = len(truth)
    po = float((pred == truth).mean())
    pe = sum(float((pred == c).sum() * (truth == c).sum()) for c in range(k)) / n**2
    return (po - pe) / (1 - pe) if pe < 1 else 0.0


def verdict_regroupement(ecart: tuple[float, float], blocs: dict[str, tuple]) -> str:
    if ecart[0] > 0 and all(high >= 0 for _, high in blocs.values()):
        return "retenu"
    return "moins bon" if ecart[1] < 0 else "non concluant"


def comparer_regroupe(
    truth: Sequence[dict],
    qwen: Sequence[dict | None],
    n_proba: np.ndarray,
    groups: dict[str, tuple[str, ...]],
) -> dict:
    """B7 regroupé face à N regroupé (mêmes cartes, même calcul) sur le dev mixte."""
    names = list(groups)
    k = len(names)
    y = codes([groupe_de(v["action"], groups) for v in truth], names)
    q = codes(
        [regrouper(p.get("p_action"), p["action"], groups) if p else None for p in qwen], names
    )
    n_dicts = [dict(zip(C.ACTIONS, row.tolist(), strict=True)) for row in n_proba]
    nn = codes([regrouper(d, max(d, key=d.get), groups) for d in n_dicts], names)

    def f1(pred: np.ndarray, t: np.ndarray) -> float:
        return f1_present(pred, t, k)

    def where(field: str, value: str) -> np.ndarray:
        return np.flatnonzero([v[field] == value for v in truth])

    blocs = {b: where("bloc", b) for b in BLOCS if any(v["bloc"] == b for v in truth)}
    main = ic_stratifie(f1, q, nn, y, blocs)
    per_bloc = {
        b: {"cartes": len(ix)} | _paired(f1, q[ix], nn[ix], y[ix]) for b, ix in blocs.items()
    }
    sources = sorted({v["source"] for v in truth})
    return {
        "groupes": {g: list(a) for g, a in groups.items()},
        "principale": main,
        "par_bloc": per_bloc,
        "par_source": {
            s: {
                "cartes": len(ix),
                "B7": round(f1(q[ix], y[ix]), 4),
                "N": round(f1(nn[ix], y[ix]), 4),
            }
            for s in sources
            for ix in [where("source", s)]
        },
        "kappa": {"B7": round(kappa(q, y, k), 4), "N": round(kappa(nn, y, k), 4)},
        "exactitude": {
            "B7": round(float((q == y).mean()), 4),
            "N": round(float((nn == y).mean()), 4),
        },
        "part_majoritaire": round(float(np.bincount(y, minlength=k).max() / len(y)), 4),
        "objectif_095": (
            "démontré"
            if main["ic95_B7"][0] >= OBJECTIF
            else "atteint"
            if main["B7"] >= OBJECTIF
            else "non atteint"
        ),
        "verdict": verdict_regroupement(
            tuple(main["ic95"]), {b: tuple(v["ic95"]) for b, v in per_bloc.items()}
        ),
    }


def mesurer_regroupements(
    out: Path = QWEN_DIR,
    report_path: Path = REGROUPEMENTS_PATH,
    n_proba: Callable[[list[dict]], np.ndarray] | None = None,
) -> dict:
    """La mesure de REGLE_REGROUPEMENTS : G3, puis G2, puis G5 ; un regroupement n'a de verdict
    que si le précédent est retenu, sinon il est seulement décrit."""
    rows, truth = _read_jsonl(out / f"{DEV}.jsonl"), _read_jsonl(out / f"{DEV}_verite.jsonl")
    qwen = _answers(out / f"{DEV}_b7.jsonl", rows)
    if n_proba is None:
        reference = C.Reference.load(C.CANDIDATE_PATH)
        embedder = FastEmbedder(reference.embedder_name)
        cache = VectorCache(cache_path(embedder))

        def n_proba(cards: list[dict]) -> np.ndarray:
            X = C.design(cards, embedder, reference.fiche, cache, reference.texte)
            return reference.models["action"].proba(X)

    proba = n_proba([r["card"] for r in rows])
    results, open_ = {}, True
    for name, groups in PARTITIONS.items():
        result = comparer_regroupe(truth, qwen, proba, groups)
        if not open_:
            result["verdict"] = "décrit seulement (le regroupement précédent n'est pas retenu)"
        open_ = open_ and result["verdict"] == "retenu"
        results[name] = result
    report = {"regle": "REGLE_REGROUPEMENTS", **_commit(), "regroupements": results}
    report_path.write_text(
        json.dumps(report, ensure_ascii=False, indent=1) + "\n", encoding="utf-8", newline="\n"
    )
    return results


# --- jeu de réglage (hors du dev : règles, empilement avec N, seuils) ------------------------------

REGLAGE = "reglage"
QUOTAS_REGLAGE: dict[tuple[str, str], int] = {
    **{
        ("mail", a): q
        for a, q in (
            ("repondre", 200),
            ("faire", 200),
            ("decider", 200),
            ("preparer", 100),
            ("relire", 150),
            ("informer", 175),
            ("rien", 175),
        )
    },
    **{("file", a): q for a, q in (("decider", 120), ("informer", 130), ("preparer", 120))},
    ("file", "rien"): 30,
    **{
        ("task", a): q
        for a, q in (("decider", 40), ("faire", 40), ("preparer", 25), ("relire", 20))
    },
    ("task", "repondre"): 25,
    **{("calendar", a): q for a, q in (("preparer", 50), ("repondre", 50), ("rien", 30))},
    ("alerte", "*"): 120,
}
PART_LLM_MAIL = 0.6
METIERS_CONTROLE = ("agence", "commercial", "daf")
SYNTH = C.ANNOTATIONS / "synth_sample.jsonl"


def _strate(e: C.Example) -> tuple[str, str] | None:
    """La strate d'un exemple ; None pour une injection (alerte et action « rien »)."""
    if e.labels["alerte"] == "oui":
        return None if e.labels["action"] == "rien" else ("alerte", "*")
    return (e.source, e.labels["action"])


def reglage_simulateur(seed: int = 0) -> tuple[list[dict], list[dict]]:
    """2 000 cartes des personas d'entraînement, une par affaire, strates remplies de la plus
    rare à la plus fréquente, tirage à graine fixe ; contexte du premier brief."""
    examples, _ = C.training_examples()
    rng = random.Random(f"qwen4:reglage:{seed}")
    pools: dict[tuple, list[C.Example]] = {}
    for e in sorted(examples, key=lambda e: (e.persona, e.writer, e.item_id)):
        key = _strate(e)
        if key is None:
            continue
        sub = (e.writer == "llm") if key[0] == "mail" else None
        pools.setdefault((*key, sub), []).append(e)
    wanted: dict[tuple, int] = {}
    for (src, act), q in QUOTAS_REGLAGE.items():
        if src == "mail":
            wanted[(src, act, True)] = round(q * PART_LLM_MAIL)
            wanted[(src, act, False)] = q - round(q * PART_LLM_MAIL)
        else:
            wanted[(src, act, None)] = q
    available = {k: len({(e.persona, e.case_id) for e in pools.get(k, [])}) for k in wanted}
    used, chosen = set(), []
    for k in sorted(wanted, key=lambda k: (available[k] / wanted[k], str(k))):
        pool = pools.get(k, [])[:]
        rng.shuffle(pool)
        taken = 0
        for e in pool:
            if taken == wanted[k]:
                break
            if (e.persona, e.case_id) in used:
                continue
            used.add((e.persona, e.case_id))
            chosen.append((k, e))
            taken += 1
        if taken < wanted[k]:
            raise ValueError(f"strate {k} : {taken} cartes sur {wanted[k]}")
    folds = C.metier_folds({e.metier for e in examples}, 4)
    controle = next(set(f) for f in folds if "agence" in f)
    if controle != set(METIERS_CONTROLE):
        raise ValueError(f"pli de contrôle inattendu : {sorted(controle)}")
    data = C.CORPORA["gabarits"]
    firsts: dict[str, dict] = {}
    contexts: dict = {}
    rows, truth = [], []
    for k, e in sorted(chosen, key=lambda c: (c[1].persona, c[1].item_id, c[1].writer)):
        if e.persona not in firsts:
            scenario = {r["item_id"]: r for r in load.load_scenario(e.persona, data)}
            firsts[e.persona] = C.first_briefs(load.load_items(e.persona, data), scenario)
        day = firsts[e.persona][e.item_id]
        if (e.persona, day) not in contexts:
            contexts[(e.persona, day)] = C.viewpoint(e.persona, day).context
        task_id = f"reg-{e.writer}-{e.item_id}"
        rows.append({"task_id": task_id, "context": contexts[(e.persona, day)], "card": e.card})
        strate = "/".join([k[0], k[1]] + ([e.writer] if k[2] is not None else []))
        truth.append(
            {"task_id": task_id, "bloc": "simulateur", "persona": e.persona, "metier": e.metier}
            | {"case_id": e.case_id, "source": e.source, "ecrivain": e.writer}
            | {"strate": strate, "effectif_strate": available[k]}
            | {"partie": "controle" if e.metier in METIERS_CONTROLE else "choix"}
            | e.labels
        )
    return rows, truth


def _intent_labels(name: str) -> dict[tuple[str, str], str]:
    out = {}
    for r in _read_jsonl(C.ANNOTATIONS / f"intent_labels_{name}.jsonl"):
        if not r.get("repeat"):
            out[(r["item_id"], r["feature"])] = r["value"]
    return out


def reglage_mails_fr() -> tuple[list[dict], list[dict]]:
    """Les 300 mails français synthétiques, sans contexte ; vérité : Théo, Paul, arbitrage."""
    theo, paul, arb = (_intent_labels(n) for n in ("theo", "paul", "arbitrage"))
    rows, truth = [], []
    for s in _read_jsonl(SYNTH):
        task_id = f"fr-{s['item_id'].split(':')[1]}"
        card = {
            "source": "mail",
            "title": s["title"],
            "when": "",
            "fields": [["De", f"{s['sender']} ({s['sender_kind']})"]],
            "text": s["text"],
        }
        rows.append({"task_id": task_id, "card": card})
        labels = {}
        for f in ("action", "reponse"):
            key = (s["item_id"], f)
            labels[f] = {"theo": theo.get(key), "paul": paul.get(key), "arbitrage": arb.get(key)}
        final = {
            f: v["arbitrage"] or (v["theo"] if v["theo"] == v["paul"] else None)
            for f, v in labels.items()
        }
        agir = None if None in final.values() else "oui" in final.values()
        truth.append(
            {"task_id": task_id, "bloc": "mails_fr", "source": "mail", "etiquettes": labels}
            | {"agir": agir}
        )
    return rows, truth


def exporter_reglage(out: Path = QWEN_DIR) -> dict:
    """Écrit reglage.jsonl et reglage_verite.jsonl, sans toucher aux autres fichiers ; refuse
    de réécrire une série qui a déjà des réponses et qui aurait changé."""
    sim_rows, sim_truth = reglage_simulateur()
    fr_rows, fr_truth = reglage_mails_fr()
    rows, truth = sim_rows + fr_rows, sim_truth + fr_truth
    if len({r["task_id"] for r in rows}) != len(rows):
        raise ValueError("task_id en double dans le réglage")
    out.mkdir(parents=True, exist_ok=True)
    for name, data in ((REGLAGE, rows), (f"{REGLAGE}_verite", truth)):
        path, text = out / f"{name}.jsonl", _jsonl(data)
        changed = path.exists() and path.read_text(encoding="utf-8") != text
        if changed and (out / f"{REGLAGE}_b7.jsonl").exists():
            raise ValueError(f"{path.name} a changé alors que des réponses existent")
        path.write_text(text, encoding="utf-8", newline="\n")
    return {"simulateur": len(sim_rows), "mails_fr": len(fr_rows), "total": len(rows)}


TACHE_GELES = "M6, Qwen4 B7"  # une seule lecture par fichier de modèle, quelle que soit la consigne


def lire_geles(
    out: Path = QWEN_DIR,
    report_path: Path = REPORT_PATH,
    journal: Path = C.JOURNAL,
    n_action: Callable[[list[dict]], np.ndarray] | None = None,
    commit: Callable[[], dict] = lambda: _commit(),
    check: Callable[[], None] = lambda: C.check_frozen(C.SERIES, C.FREEZES),
) -> dict:
    """La lecture unique de T-gen et T-démo par B7 (règle : seulement si B7 est retenu), face à
    N sur les mêmes cartes, au journal des jeux gelés ; elle ne change pas le verdict.

    Métrique principale de la règle (F1 sur les classes présentes, sans réponse = faux) et écart
    apparié B7 − N à 95 % ; les chiffres publiés de N (F1 macro du journal) restent ceux du gel."""
    from packages.analyse.scoring.ml import prioriser

    verdict = json.loads(report_path.read_text(encoding="utf-8"))["verdict"]
    if verdict != "retenu":
        raise ValueError(f"verdict « {verdict} » : la règle ne permet pas de lire les jeux gelés")
    check()
    prioriser._refuse_reading(journal, QWEN_MODELE_SHA256, TACHE_GELES)
    rows = _read_jsonl(out / f"{GELES}.jsonl")
    answers = dict(zip([r["task_id"] for r in rows], _answers(out / f"{GELES}_b7.jsonl", rows)))
    if n_action is None:
        reference = C.Reference.load(C.CANDIDATE_PATH)
        embedder = FastEmbedder(reference.embedder_name)

        def n_action(cards: list[dict]) -> np.ndarray:
            X = C.design(cards, embedder, reference.fiche, texte=reference.texte)
            return C._predictions(reference, X)["action"]

    classes, k = C.TARGETS["action"], len(C.TARGETS["action"])

    def score(pred: np.ndarray, y: np.ndarray) -> float:
        return f1_present(pred, y, k)

    results = {}
    for label, name in C.FROZEN_SETS.items():
        _, sources, truth = C.series_truth(name, C.SERIES)
        mine = [r for r in rows if r["task_id"].startswith(f"{label}:")]
        y = truth["action"]
        if len(mine) != len(y):
            raise ValueError(f"{label} : {len(mine)} réponses pour {len(y)} éléments jugés")
        b7 = codes([(answers[r["task_id"]] or {}).get("action") for r in mine], classes)
        n = n_action([r["card"] for r in mine])
        low, high = C.paired_diff_ci(score, b7, n, y)
        results[label] = {
            "serie": name,
            "elements": len(y),
            "B7": round(score(b7, y), 4),
            "N": round(score(n, y), 4),
            "ecart": round(score(b7, y) - score(n, y), 4),
            "ic95": [round(low, 4), round(high, 4)],
            "par_source": {
                s: {"B7": round(score(b7[m], y[m]), 4), "N": round(score(n[m], y[m]), 4)}
                for s in sorted(set(sources))
                for m in [np.array([x == s for x in sources])]
            },
            "sans_reponse": int(sum(answers[r["task_id"]] is None for r in mine)),
        }
    entry = {
        "date": datetime.now(UTC).isoformat(timespec="seconds"),
        "tache": TACHE_GELES,
        **commit(),
        "modele": QWEN_MODELE,
        "modele_sha256": QWEN_MODELE_SHA256,
        "consigne_sha256": CONSIGNE_SHA256,
        "client_sha256": QWEN_CLASSER_SHA256,
        "reponses_sha256": C._sha(out / f"{GELES}_b7.jsonl"),
        "regle": "REGLE_QWEN4 (lecture_gelee)",
        "metrique": "F1 sur les classes présentes (sans réponse = faux), écart apparié B7 − N",
        "resultats": results,
    }
    with journal.open("a", encoding="utf-8", newline="\n") as f:
        f.write(json.dumps(entry, ensure_ascii=False) + "\n")
    return results


MINUTES_CAMPUS = 50  # une heure sur place, moins l'installation et une marge


def _complete(nom: str, out: Path) -> bool:
    rows = _read_jsonl(out / f"{nom}.jsonl")
    valid, attempts = _etat(out / f"{nom}_b7.jsonl")
    return all(r["task_id"] in valid or attempts[r["task_id"]] >= TENTATIVES for r in rows)


def campus(
    minutes: float = MINUTES_CAMPUS,
    out: Path = QWEN_DIR,
    classify: Callable = Q.classify,
    measure: Callable[..., dict] = mesurer,
    test: Callable[..., list[dict]] = essai,
    log: Callable[[str], None] = print,
) -> str:
    """Tout le passage au campus, dans l'ordre de priorité, sans dépasser `minutes` ; relançable
    (chaque passe reprend où elle s'est arrêtée). Renvoie l'étape atteinte.

    1. essai (3 cartes d'entraînement) ; 2. latence (50 cartes, une à la fois) ; 3. dev mixte
    puis tenu à part, chacun avec sa relance ; 4. mesure et verdict de la règle ; 5. seulement si
    B7 est retenu : jeux gelés (lecture de la règle), cartes de l'intégration, distillation."""
    deadline = time.time() + minutes * 60
    kw = {"out": out, "classify": classify, "log": log, "deadline": deadline}
    answers = test(**kw)
    if not any(r.get("action") in C.ACTIONS for r in answers):
        log("essai sans réponse valide : vérifier le tunnel et $env:QWEN_CLE, sinon écrire à David")
        return "essai"
    if not any(r.get("p_action") for r in answers):
        log("attention : pas de probabilités ; l'AUC tenue utilisera les actions répondues")
    latence(**kw)
    for nom in (DEV, TENUE):
        for _ in range(TENTATIVES):
            if not _complete(nom, out) and time.time() < deadline:
                classer(nom, **kw)
        if not _complete(nom, out):
            log(f"{nom} incomplet : relancer --campus (avant le 31/12) pour finir")
            return nom
    result = measure(out=out)
    main_ = result["dev_mixte"]["principale"]
    log(f"F1 B7 {main_['B7']} · N {main_['N']} · écart {main_['ecart']} {main_['ic95']}")
    log(f"objectif 0,95 : {result['objectif_095']} · verdict : {result['verdict']}")
    if result["verdict"] != "retenu":
        log("règle : N reste ; rien d'autre n'est envoyé au serveur")
        return "verdict"
    for nom in (GELES, INTEGRATION, DISTILLATION):
        if time.time() >= deadline:
            log(f"temps écoulé avant {nom} : relancer --campus pour continuer")
            return nom
        classer(nom, **kw)
    left = max(0.0, (deadline - time.time()) / 60)
    log(f"campus terminé ({left:.0f} min de marge) ; tout le reste se fait sur processeur")
    return "fini"


def main(argv: Sequence[str] | None = None) -> int:
    argv = list(sys.argv[1:] if argv is None else argv)
    if argv == ["--exporter"]:
        print(json.dumps(exporter(), ensure_ascii=False, indent=1))
        return 0
    if argv == ["--essai"]:
        for r in essai():
            print(json.dumps(r, ensure_ascii=False))
        return 0
    if argv == ["--latence"]:
        latence()
        return 0
    if argv == ["--exporter-campus"]:
        print(json.dumps(exporter_campus(), ensure_ascii=False, indent=1))
        return 0
    if argv == ["--exporter-reglage"]:
        print(json.dumps(exporter_reglage(), ensure_ascii=False))
        return 0
    if argv == ["--regroupements"]:
        for name, r in mesurer_regroupements().items():
            m = r["principale"]
            print(
                f"{name} : B7 {m['B7']} · N {m['N']} · écart {m['ecart']} {m['ic95']} · {r['verdict']}"
            )
        return 0
    if argv == ["--lire-geles"]:
        print(json.dumps(lire_geles(), ensure_ascii=False, indent=1))
        return 0
    if argv[:1] == ["--campus"] and len(argv) <= 2:
        reached = campus(float(argv[1]) if len(argv) == 2 else MINUTES_CAMPUS)
        return 0 if reached in ("fini", "verdict") else 1
    if (
        len(argv) == 2
        and argv[0] == "--classer"
        and argv[1] in (DEV, TENUE, GELES, INTEGRATION, DISTILLATION, REGLAGE)
    ):
        classer(argv[1])
        return 0
    if argv == ["--mesurer"]:
        result = mesurer()
        main_ = result["dev_mixte"]["principale"]
        print(f"F1 B7 {main_['B7']} · N {main_['N']} · écart {main_['ecart']} {main_['ic95']}")
        print(f"objectif 0,95 : {result['objectif_095']} · verdict : {result['verdict']}")
        return 0
    print(
        "usage : --exporter | --exporter-campus | --campus [minutes] | --essai | --latence | "
        "--exporter-reglage | --classer dev_mixte|tenue|geles_elements|integration|distillation|reglage | --mesurer | --regroupements | --lire-geles"
    )
    return 2


if __name__ == "__main__":
    raise SystemExit(main())
