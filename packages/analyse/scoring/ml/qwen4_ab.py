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
"""

from __future__ import annotations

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
