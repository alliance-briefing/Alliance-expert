"""Score appris des affaires dans le brief (L2.2 ; plan du modèle, M8).

Chaque élément de l'affaire présent au brief (mail, réunion, tâche, fichier) reçoit le score
de priorité de M8 : sa carte (celle que voit l'annotateur), la compréhension N de M6
(MiniLM gelé sur le texte normalisé, fiche, régression), puis les poids Bradley-Terry appris
sur les paires (`scoring/ml/prioriser.py`, `prioriser_modele.json`). L'affaire prend le score
de son **meilleur élément** (règle du 24/11, mesurée sur les paires d'affaires de T-gen) :
un fil plein de relances sans intérêt ne monte pas, un élément urgent suffit.

Score sur 0-100 : le rang centile du score brut (somme pondérée de la fiche) parmi les cartes
des paires d'entraînement (`prioriser_echelle.json`). 70 veut dire « passe avant 70 % des
éléments d'entraînement » ; 50, l'élément médian, est le seuil de la section « actions ».

Éléments notés, comme au brief des paires d'entraînement (`jeux_m5.on_brief`) : mails et
fichiers non lus ou des 3 derniers jours, réunions des 48 h à venir, tâches en retard ou dues
dans les 24 h, jamais un élément postérieur à `now`, ni une tentative d'injection
(`guard/injection.py`, M9), ni un envoi en masse (`ml/noise.py`, comme l'ancien score des
mails). Une affaire sans élément à noter garde le score par règles.

Ce que le contrat A ne donne pas : la relation de chaque correspondant au manager. Elle vient
de la persona (`persona_for`) : configurée pour les jeux de démo, sinon déduite (adresse du
manager, domaine interne), sans hiérarchie ni clients.

Compréhension par Qwen4 (`ALLIANCE_COMPRENDRE=qwen`, 17/12) : les réponses, calculées à
l'avance, sont lues dans un cache (`comprendre_qwen.py`) et M8 est réappris dessus
(`ml/prioriser_qwen.py`). Une carte sans réponse est notée par N ; sans N, le brief repasse aux
règles ; chaque repli est annoncé.

Choix du score (A/B, réunion du 14/10) : variable d'environnement `ALLIANCE_SCORE`,
`regles` (défaut depuis la mesure de M9 du 25/11 : l'acceptation n'est pas atteinte sur le
jeu de développement du lot 3) ou `appris`. Si un modèle manque ou échoue, le brief garde le score par règles et l'annonce dans
un warning : il ne casse jamais.

Choix de la compréhension : `ALLIANCE_COMPRENDRE`, `n` (défaut) ou `qwen`, qui active le score
appris si `ALLIANCE_SCORE` n'est pas défini (`regles` écrit explicitement reste prioritaire).
Avec `qwen`, chaque carte est notée d'après la réponse de Qwen calculée à l'avance
(`comprendre_qwen.py`), avec ses propres poids et sa propre échelle ; une carte sans réponse
est notée par N. Repli, toujours annoncé : Qwen, puis N, puis les règles.
"""

from __future__ import annotations

import json
import os
from collections import Counter
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, field, replace
from datetime import datetime, timedelta
from functools import cache, lru_cache
from pathlib import Path
from typing import TYPE_CHECKING, Literal

from contracts.models import Item
from packages.analyse.aggregate.cases import Case
from packages.analyse.guard.injection import is_injection
from packages.analyse.scoring import comprendre_qwen
from packages.analyse.scoring.ml.noise import noise_reason

if TYPE_CHECKING:
    import numpy as np

    from packages.analyse.rag.embeddings import Embedder
    from packages.analyse.scoring.ml.annoter import Viewpoint
    from packages.analyse.scoring.ml.classer_brief import Day
    from packages.analyse.scoring.ml.comprendre import Reference
    from packages.analyse.scoring.ml.persona import Persona

SCORE_ENV = "ALLIANCE_SCORE"
# Mode par défaut : règle de M9 (plan, §11), le score appris n'est le défaut que s'il bat le
# brief par règles sur le jeu de développement du lot 3 ; mesure du 25/11 : non atteint.
DEFAULT_MODE = "regles"
CACHE_ENV = "FASTEMBED_CACHE_PATH"  # dossier du modèle (rempli à la construction de l'image)
RECENT = timedelta(days=3)
# Fenêtre de Qwen : un mail lu reste candidat une semaine, s'il demande encore une action.
OPEN_REQUEST = timedelta(days=7)
DEMANDS = ("decider", "faire", "repondre", "preparer", "relire")
MAX_REASONS = 3
UNAVAILABLE = "score appris indisponible ({}) : score par règles"
# generator.llm d'un brief noté par le score appris ; l'interface affiche « par le modèle … ».
GENERATOR = "MiniLM (score de priorité appris)"
UNDERSTANDING_ENV = "ALLIANCE_COMPRENDRE"
QWEN_GENERATOR = f"{comprendre_qwen.NAME} (score de priorité appris)"
LIST_MISSING = "classement de Qwen sur la journée absent : affaires classées une à une"
QWEN_UNAVAILABLE = "réponses de Qwen indisponibles ({}) : repli sur N"

# Relation d'un correspondant, telle que la carte l'écrit et que la fiche la relit
# (`comprendre.relation`), d'après le type d'expéditeur de la persona.
RELATION_LABEL = {
    "hiérarchie": "votre N+1",
    "direction": "direction",
    "collègue": "collègue",
    "client": "client",
    "fournisseur": "partenaire",
    "automate": "envoi automatique",
}

# Raisons lisibles : les caractéristiques de la fiche de priorité qui poussent le score vers
# le haut. Une probabilité de N n'est une raison que si elle dépasse 0,5.
REASONS = {
    "N:alerte": "alerte (sécurité, incident, injection)",
    "N:decider": "décision ou validation attendue",
    "N:faire": "action demandée",
    "N:repondre": "réponse attendue",
    "N:preparer": "à préparer",
    "N:relire": "relecture demandée",
    "N:urgent": "ton urgent",
    "tache:en_retard": "tâche en retard",
    "tache:echeance_aujourdhui": "échéance aujourd'hui",
    "tache:verbe=decider": "tâche de décision",
    "reunion:aujourd_hui": "réunion aujourd'hui",
    "reunion:demain": "réunion demain",
    "reunion:pas_repondu": "invitation sans réponse",
    "reunion:organise": "réunion que vous organisez",
    "mail:expediteur=hierarchie": "message de la hiérarchie",
    "mail:expediteur=direction": "message de la direction",
    "mail:expediteur=client": "message d'un client",
    "mail:importance_haute": "importance haute",
    "mail:non_lu": "non lu",
    "fichier:cite": "fichier cité dans un échange",
}
# Raisons tirées des signaux du guide (`ml/signaux_brief.py`), affichées avant celles de M8.
SIGNAL_REASONS = {
    "demande:menace": "réclamation ou litige",
    "demande:relance": "relance, sans réponse visible",
    "demande:delai_depasse": "délai demandé dépassé",
    "demande:delai_du_jour": "réponse demandée pour aujourd'hui",
    "demande:client": "demande d'un client",
    "reunion:mail_lie": "réunion liée à un échange",
}


@dataclass(frozen=True)
class CaseScore:
    """Score d'une affaire, ses raisons, et l'élément qui le porte (affiché dans l'entrée)."""

    score: int
    reasons: list[str]
    best_item_id: str
    model: str  # modèle d'embeddings (generator.llm_version du brief)
    action: str = "rien"  # action que N prévoit pour l'élément qui porte le score (M9)
    alert: bool = False  # un élément de l'affaire est une alerte pour N (probabilité ≥ 0,5)


class ScoredDay(dict[str, CaseScore]):
    """Les scores d'une journée, avec ce que le brief doit en dire. Un dict, pour que tout ce
    qui lit ou garde en mémoire les scores (`selection.CachedScorer`) marche sans rien savoir ;
    porté par le résultat et non par le scoreur, que plusieurs requêtes partagent."""

    generator = GENERATOR
    version: str | None = None
    warnings: tuple[str, ...] = ()


@dataclass(frozen=True)
class CardScore:
    """Score d'un élément : `raw` ne se compare qu'entre cartes notées par le même modèle,
    `on_100` (centile des mêmes cartes d'entraînement) entre N et Qwen aussi."""

    raw: float
    on_100: float
    reasons: list[str]
    model: str
    action: str
    alert: bool
    fiche: np.ndarray | None = field(default=None, compare=False)  # colonnes de PRIORITY_NAMES


class LearnedScorer:
    """Note les affaires avec le score de priorité de M8. Modèles chargés une fois."""

    def __init__(
        self,
        embedder: Embedder | None = None,
        understanding: Reference | None = None,
        priority: dict | None = None,
        scale: Sequence[float] | None = None,
    ) -> None:
        from packages.analyse.scoring.ml import comprendre, prioriser

        self.understanding = understanding or comprendre.Reference.load(comprendre.CANDIDATE_PATH)
        self.priority = priority or json.loads(prioriser.MODEL_PATH.read_text(encoding="utf-8"))
        self.scale = (
            scale or json.loads(prioriser.SCALE_PATH.read_text(encoding="utf-8"))["centiles"]
        )
        if embedder is None:
            from packages.analyse.rag.embeddings import FastEmbedder

            embedder = FastEmbedder(self.understanding.embedder_name, os.environ.get(CACHE_ENV))
        self.embedder = embedder

    def score_cases(
        self, cases: Sequence[Case], items: Sequence[Item], user: str, now: datetime
    ) -> dict[str, CaseScore]:
        """{case_id: CaseScore} des affaires qui ont au moins un élément à noter.

        `items` : tous les items de l'utilisateur (contexte des cartes) ; aucun autre.
        """
        to_score, elements, cards = brief_cards(cases, items, user, now)
        if not elements:
            return {}
        scored = dict(zip((i.item_id for i in elements), self.score_cards(cards), strict=True))
        return best_of_cases(cases, to_score, scored)

    def score_cards(self, cards: Sequence[dict]) -> list[CardScore]:
        """Le score de chaque carte, d'après la compréhension N."""
        import numpy as np

        from packages.analyse.scoring.ml import comprendre, prioriser

        u = self.understanding
        X = comprendre.design(cards, self.embedder, u.fiche, None, u.texte)
        signals = np.array([prioriser.card_signals(c) for c in cards])
        F = np.hstack([signals, prioriser.n_columns(u.models, X)])
        actions = comprendre.TARGETS["action"]
        predicted = u.models["action"].proba(X).argmax(axis=1)
        alerts = u.models["alerte"].proba(X)[:, comprendre.TARGETS["alerte"].index("oui")] >= 0.5
        return _card_scores(
            F,
            self.priority,
            self.scale,
            self.embedder.name,
            [actions[int(n)] for n in predicted],
            [bool(a) for a in alerts],
        )


class QwenScorer:
    """Note les affaires d'après les réponses de Qwen ; N note les cartes sans réponse."""

    def __init__(
        self,
        answers: comprendre_qwen.QwenAnswers,
        priority: dict,
        scale: Sequence[float],
        fallback: Callable[[], LearnedScorer],
        ranking: dict | None = None,
        liste: Mapping[str, list[int]] | None = None,
        ranking_liste: dict | None = None,
        variante: str = "",
    ) -> None:
        """`ranking` : le classement réajusté sur des journées (`ml/classer_brief.py`), None pour
        le seul score de M8. `fallback` construit N : appelé seulement s'il manque une réponse, pour qu'un brief
        entièrement en cache ne charge aucun modèle d'embeddings."""
        from packages.analyse.scoring.ml.prioriser import PRIORITY_NAMES

        # Des poids appris sur d'autres colonnes donneraient un score faux sans erreur.
        if priority["modele"] != "bradley-terry" or tuple(priority["noms"]) != PRIORITY_NAMES:
            raise ValueError("poids de Qwen appris sur une autre fiche de priorité")
        if len(priority["poids"]) != len(PRIORITY_NAMES) or not scale:
            raise ValueError("poids ou échelle de Qwen incomplets")
        self.answers, self.priority, self.scale = answers, priority, scale
        self.fallback, self.ranking = fallback, ranking
        self.liste, self.ranking_liste, self.variante = liste, ranking_liste, variante

    @classmethod
    def load(cls, path: Path, fallback: Callable[[], LearnedScorer]) -> QwenScorer:
        """Les réponses de `path`, avec les poids et l'échelle appris sur Qwen."""
        return cls(
            comprendre_qwen.QwenAnswers(path),
            json.loads(comprendre_qwen.MODEL_PATH.read_text(encoding="utf-8")),
            json.loads(comprendre_qwen.SCALE_PATH.read_text(encoding="utf-8"))["centiles"],
            fallback,
            _load_ranking(),
            *_load_list(path),
        )

    def with_ranking(self, ranking: dict) -> QwenScorer:
        return QwenScorer(self.answers, self.priority, self.scale, self.fallback, ranking)

    def with_list(
        self, liste: Mapping[str, list[int]], variante: str, ranking_liste: dict | None
    ) -> QwenScorer:
        """Avec la liste de Qwen sur la journée ; `ranking` choisit toujours les candidats."""
        return QwenScorer(
            self.answers,
            self.priority,
            self.scale,
            self.fallback,
            self.ranking,
            liste,
            ranking_liste,
            variante,
        )

    def score_cases(
        self, cases: Sequence[Case], items: Sequence[Item], user: str, now: datetime
    ) -> ScoredDay:
        """Comme `LearnedScorer.score_cases`, avec les warnings et le libellé de la journée."""
        return self._score_day(cases, items, user, now)[0]

    def day_columns(
        self, cases: Sequence[Case], items: Sequence[Item], user: str, now: datetime
    ) -> Day:
        """Ce que lit le classement du brief, pour l'apprendre (`ml/classer_brief.py`)."""
        from packages.analyse.scoring.ml.classer_brief import Day

        _, to_score, elements, X = self._score_day(cases, items, user, now)
        return Day(
            [i.item_id for i in elements],
            X,
            {c: [i.item_id for i in its] for c, its in to_score.items() if its},
        )

    def _score_day(
        self, cases: Sequence[Case], items: Sequence[Item], user: str, now: datetime
    ) -> tuple[ScoredDay, dict[str, list[Item]], list[Item], np.ndarray | None]:
        to_score, elements, cards = brief_cards(cases, items, user, now, shown=qwen_window)
        to_score, elements, cards = self._open_requests(to_score, elements, cards, now)
        ids = [i.item_id for i in elements]
        warnings: list[str] = []
        scored: dict[str, CardScore] = {}
        try:
            answers = dict(zip(ids, self.answers.get(cards), strict=True))
            known = [n for n, i in enumerate(ids) if answers[i] is not None]
            if known:
                notes = self.score_cards(
                    [cards[n] for n in known], [answers[ids[n]] for n in known]
                )
                scored = {ids[n]: note for n, note in zip(known, notes, strict=True)}
        except Exception as error:  # noqa: BLE001 — réponse au mauvais format : N note tout
            warnings.append(QWEN_UNAVAILABLE.format(type(error).__name__))
        by_qwen = bool(scored) or not ids  # une journée sans élément à noter n'est pas un repli
        missing = [n for n, i in enumerate(ids) if i not in scored]
        if missing:
            note = f"{_plural(len(missing))} sur {len(ids)} sans réponse de Qwen"
            try:
                notes = self.fallback().score_cards([cards[n] for n in missing])
            except Exception as error:
                # Pas de brief où des éléments manquent en silence : tout passe aux règles.
                raise PartialAnswers(f"{note}, et N en échec, {type(error).__name__}") from error
            scored |= {ids[n]: s for n, s in zip(missing, notes, strict=True)}
            if not warnings:
                warnings.append(f"{note} : notée{'s' if len(missing) > 1 else ''} par N")

        # Une journée notée par N seul garde le classement de N, sur lequel M9 a été réglé.
        X = None
        if by_qwen and elements:
            X, scored, listed = self._rank(
                scored, to_score, elements, cards, cases, items, user, now
            )
            if not listed:
                warnings.append(LIST_MISSING)
        day = ScoredDay(best_of_cases(cases, to_score, scored))
        day.warnings = tuple(warnings)
        if by_qwen:
            day.generator = QWEN_GENERATOR
            day.version = comprendre_qwen.NAME if day else None
        return day, to_score, elements, X

    def _rank(
        self,
        scored: dict[str, CardScore],
        to_score: dict[str, list[Item]],
        elements: Sequence[Item],
        cards: Sequence[dict],
        cases: Sequence[Case],
        items: Sequence[Item],
        user: str,
        now: datetime,
    ) -> tuple[np.ndarray, dict[str, CardScore], bool]:
        """Les colonnes du classement du brief, les scores qu'il donne (ceux de M8 sans lui), et
        False si la liste de Qwen sur la journée manque alors qu'elle est demandée.
        Il lit les mêmes colonnes pour une carte comprise par N : ses scores se comparent donc
        entre eux dans une journée mixte."""
        import numpy as np

        from packages.analyse.scoring.ml import classer_brief

        notes = [scored[i.item_id] for i in elements]
        X = classer_brief.columns(
            np.array([n.fiche for n in notes]),
            np.array(self.priority["poids"]),
            elements,
            cards,
            [n.action for n in notes],
            cases,
            items,
            persona_for(user, items).address.lower(),
            now,
        )
        if self.ranking is None:
            return X, scored, True
        model, listed = self.ranking, True
        beta = np.array(model["poids"])
        if self.liste is not None:
            from packages.analyse.scoring.ml import liste_brief

            ids = [i.item_id for i in elements]
            asked = liste_brief.demande(
                to_score,
                dict(zip(ids, cards, strict=True)),
                {i: n.action for i, n in zip(ids, notes, strict=True)},
                dict(zip(ids, (X @ beta).tolist(), strict=True)),
                now,
            )
            numbers = self.liste.get(liste_brief.cle(self.variante, asked.message))
            listed = numbers is not None
            if numbers is not None:
                X = np.hstack([X, liste_brief.colonnes(asked, numbers, to_score, ids)])
                model = self.ranking_liste or model
                beta = np.array(model["poids"])
        raw = X[:, : len(beta)] @ beta
        on_100 = classer_brief.probability(raw, model)
        return (
            X,
            {
                i.item_id: replace(
                    note,
                    raw=float(r),
                    on_100=float(p),
                    reasons=_signal_reasons(x[: len(beta)] * beta, note.reasons),
                )
                for i, note, r, p, x in zip(elements, notes, raw, on_100, X, strict=True)
            },
            listed,
        )

    def _open_requests(
        self,
        to_score: dict[str, list[Item]],
        elements: list[Item],
        cards: list[dict],
        now: datetime,
    ) -> tuple[dict[str, list[Item]], list[Item], list[dict]]:
        """Sans les mails déjà lus et anciens où Qwen ne voit pas de demande. Sans réponse de
        Qwen non plus : N se trompe trop sur la démo pour rouvrir un mail que l'utilisateur a
        déjà lu, et l'ancienne fenêtre l'écartait de toute façon."""
        old = [n for n, i in enumerate(elements) if i.source == "mail" and not on_brief(i, now)]
        try:
            answers = self.answers.get([cards[n] for n in old])
        except Exception:  # noqa: BLE001 — cache illisible : le repli suit, sans ces mails
            answers = [None] * len(old)
        dropped = {
            elements[n].item_id
            for n, a in zip(old, answers, strict=True)
            if a is None or a["action"] not in DEMANDS
        }
        kept = [n for n, i in enumerate(elements) if i.item_id not in dropped]
        return (
            {c: [i for i in its if i.item_id not in dropped] for c, its in to_score.items()},
            [elements[n] for n in kept],
            [cards[n] for n in kept],
        )

    def score_cards(self, cards: Sequence[dict], answers: Sequence[dict]) -> list[CardScore]:
        """Le score de chaque carte d'après sa réponse (jamais `brut`, qui n'entre pas au brief)."""
        import numpy as np

        from packages.analyse.scoring.ml import prioriser

        signals = np.array([prioriser.card_signals(c) for c in cards])
        return _card_scores(
            np.hstack([signals, comprendre_qwen.qwen_columns(answers)]),
            self.priority,
            self.scale,
            comprendre_qwen.NAME,
            [a["action"] for a in answers],
            [a["alerte"] == "oui" for a in answers],
        )


class PartialAnswers(RuntimeError):
    """Des cartes sans réponse de Qwen, et N indisponible : le message va dans le warning."""


def _plural(n: int) -> str:
    return f"{n} carte{'s' if n > 1 else ''}"


def _card_scores(
    F: np.ndarray,
    priority: dict,
    scale: Sequence[float],
    model: str,
    actions: Sequence[str],
    alerts: Sequence[bool],
) -> list[CardScore]:
    """Les scores des fiches `F` (une ligne par carte) avec les poids et l'échelle donnés."""
    from packages.analyse.scoring.ml import prioriser

    raw = prioriser.model_score(priority, F)
    on_100 = prioriser.to_100(raw, scale)
    return [
        CardScore(float(r), float(s), _reasons(priority, fiche), model, action, alert, fiche)
        for r, s, fiche, action, alert in zip(raw, on_100, F, actions, alerts, strict=True)
    ]


def _reasons(priority: dict, fiche: Sequence[float]) -> list[str]:
    """Les plus fortes contributions positives de la fiche, en clair (Bradley-Terry)."""
    from packages.analyse.scoring.ml.prioriser import PRIORITY_NAMES

    if priority.get("modele") != "bradley-terry":
        return []
    contributions = sorted(
        (
            (w * v, name)
            for name, w, v in zip(PRIORITY_NAMES, priority["poids"], fiche, strict=True)
            if name in REASONS and w * v > 0 and (not name.startswith("N:") or v >= 0.5)
        ),
        key=lambda x: (-x[0], x[1]),
    )
    return [REASONS[name] for _, name in contributions][:MAX_REASONS]


def _signal_reasons(contributions: Sequence[float], others: list[str]) -> list[str]:
    """Les signaux du guide qui ont fait monter l'élément, puis les raisons de M8."""
    from packages.analyse.scoring.ml.classer_brief import NAMES

    found = sorted(
        (-c, name)
        for name, c in zip(NAMES, contributions[: len(NAMES)], strict=True)
        if name in SIGNAL_REASONS and c > 0
    )
    return list(dict.fromkeys([SIGNAL_REASONS[n] for _, n in found] + others))[:MAX_REASONS]


def _load_ranking() -> dict:
    from packages.analyse.scoring.ml import classer_brief

    return classer_brief.load_model()


def _load_list(path: Path) -> tuple[dict[str, list[int]] | None, dict | None, str]:
    """(réponses, classement avec liste, variante) ; les réponses sont à côté de `path`."""
    from packages.analyse.scoring.ml import classer_brief, liste_brief

    if not classer_brief.LIST_MODEL_PATH.exists():
        return None, None, ""
    model = classer_brief.load_model(classer_brief.LIST_MODEL_PATH, classer_brief.LIST_NAMES)
    variante = model["variante"]
    answers = liste_brief.reponses(liste_brief.cache_file(variante, path.parent))
    return answers, model, variante


def best_of_cases(
    cases: Sequence[Case], to_score: dict[str, list[Item]], scored: dict[str, CardScore]
) -> dict[str, CaseScore]:
    """Chaque affaire prend le score de son meilleur élément ; à score égal, le plus petit
    item_id (déterministe). Le score brut départage (il ne sature pas à 100), sauf dans une
    journée mixte, où seul le score 0-100 se compare entre N et Qwen."""
    mixed = len({s.model for s in scored.values()}) > 1
    out = {}
    for case in cases:
        elements = to_score[case.case_id]
        if not elements:
            continue
        best_id = min(
            (i.item_id for i in elements),
            key=lambda i: (-(scored[i].on_100 if mixed else scored[i].raw), i),
        )
        best = scored[best_id]
        out[case.case_id] = CaseScore(
            round(best.on_100),
            best.reasons,
            best_id,
            best.model,
            best.action,
            any(scored[i.item_id].alert for i in elements),
        )
    return out


def brief_cards(
    cases: Sequence[Case],
    items: Sequence[Item],
    user: str,
    now: datetime,
    shown: Callable[[Item, datetime, Sequence[Item], str], bool] | None = None,
) -> tuple[dict[str, list[Item]], list[Item], list[dict]]:
    """Les éléments notés de chaque affaire, et les cartes de ces éléments (ordre des item_id),
    exactement comme la compréhension les lit au brief : seulement les items de `user`.
    `shown` : la fenêtre, `on_brief` par défaut (N) ou `qwen_window`."""
    from packages.analyse.scoring.ml.annoter import card

    mine = [item for item in items if item.owner_user_id == user]
    known = [item for item in mine if item.created_at <= now]
    vp = viewpoint_for(persona_for(user, mine), mine, now)

    def in_window(item: Item, case: Case) -> bool:
        return (
            on_brief(item, now)
            if shown is None
            else shown(item, now, case.items, vp.manager_email.lower())
        )

    to_score = {
        case.case_id: [
            i
            for i in case.items
            if i.owner_user_id == user
            and in_window(i, case)
            and not is_injection(i)
            and noise_reason(i) is None
        ]
        for case in cases
    }
    elements = sorted(
        {i.item_id: i for its in to_score.values() for i in its}.values(),
        key=lambda i: i.item_id,
    )
    return to_score, elements, [card(i, vp, known) for i in elements]


def on_brief(item: Item, now: datetime) -> bool:
    """L'élément figure-t-il au brief de `now` ? Les fenêtres des paires d'entraînement :
    mails et fichiers non lus ou récents, réunions des 48 h, tâches en retard ou dues
    dans les 24 h et non terminées ; jamais un élément pas encore visible."""
    if item.created_at > now:
        return False
    if item.source == "calendar":
        return item.start_at is not None and now <= item.start_at < now + timedelta(days=2)
    if item.source == "task":
        return (
            item.due_at is not None and item.due_at < now + timedelta(days=1) and not item.completed
        )
    stamp = item.updated_at if item.source == "file" else item.created_at
    return item.is_read is False or now - stamp <= RECENT


def qwen_window(item: Item, now: datetime, case: Sequence[Item], manager: str) -> bool:
    """La fenêtre du brief noté par Qwen : celle de `on_brief`, et un mail lu reste candidat
    `OPEN_REQUEST` après sa réception, sauf si le manager a répondu depuis dans le même fil :
    « lu » ne veut pas dire « traité » (guide du lot 3). `QwenScorer` ne garde ensuite que ceux
    qui demandent une action."""
    if item.source != "mail" or on_brief(item, now):
        return on_brief(item, now)
    if not timedelta(0) <= now - item.created_at <= OPEN_REQUEST:
        return False
    sent_by_manager = any(
        p.role == "from" and p.email.lower() == manager for p in item.participants
    )
    answered = any(
        other.source == "mail"
        and item.thread_id is not None
        and other.thread_id == item.thread_id
        and item.created_at < other.created_at <= now
        and any(p.role == "from" and p.email.lower() == manager for p in other.participants)
        for other in case
    )
    return not sent_by_manager and not answered


def viewpoint_for(persona: Persona, items: Sequence[Item], now: datetime) -> Viewpoint:
    """Le point de vue du manager pour les cartes : son adresse, et la relation de chaque
    correspondant selon la persona (ce qu'un annuaire donnerait)."""
    from packages.analyse.scoring.ml.annoter import Viewpoint

    people = {
        p.email: RELATION_LABEL[persona.sender_kind(p.email)]
        for item in items
        for p in item.participants
        if p.email.lower() != persona.address
    }
    return Viewpoint(persona.address, now, people, "")


def persona_for(user: str, items: Sequence[Item]) -> Persona:
    """Qui est qui pour `user`. Le contrat A ne donne ni l'adresse du manager ni son
    organigramme : configuration connue pour les jeux de démo, sinon l'adresse déduite
    (destinataire principal le plus fréquent), sans hiérarchie ni clients."""
    from packages.analyse.scoring.ml.persona import DEMO_CAMILLE, GRAPH_HELENE, Persona

    known = {"u_demo_001": DEMO_CAMILLE, "u_graph_helene": GRAPH_HELENE}
    if user in known:
        return known[user]
    counts = Counter(
        p.email.lower()
        for item in items
        if item.source == "mail"
        for p in item.participants
        if p.role == "to"
    )
    address = min(counts, key=lambda e: (-counts[e], e)) if counts else ""
    empty: frozenset[str] = frozenset()
    return Persona(address, address.partition("@")[2], empty, empty, empty)


@cache
def _default_scorer() -> LearnedScorer:
    """N, chargé une fois : ne dépend d'aucun fichier qui change, et sert aussi de repli à Qwen."""
    return LearnedScorer()


@lru_cache(maxsize=1)  # le fichier grossit pendant une passe : ne garder que sa dernière version
def _qwen_scorer(path: Path, mtime_ns: int, size: int) -> QwenScorer:
    """Le scoreur Qwen de ce fichier, relu dès que sa date ou sa taille change."""
    return QwenScorer.load(path, lambda: _default_scorer())


def understanding_mode() -> tuple[str, str | None]:
    """(`n` ou `qwen`, warning si la valeur de `ALLIANCE_COMPRENDRE` est inconnue)."""
    value = os.environ.get(UNDERSTANDING_ENV, "").strip().lower() or "n"
    if value in ("n", "qwen"):
        return value, None
    return "n", f"{UNDERSTANDING_ENV}={value!r} inconnu (attendu : n ou qwen) : compréhension par N"


def _current_qwen() -> QwenScorer:
    path = comprendre_qwen.cache_file()
    stat = path.stat()
    return _qwen_scorer(path, stat.st_mtime_ns, stat.st_size)


def learned_case_scores(
    cases: Sequence[Case],
    items: Sequence[Item],
    user: str,
    now: datetime,
    scorer: LearnedScorer | QwenScorer | Literal["auto"] | None = "auto",
) -> tuple[dict[str, CaseScore] | None, str | None]:
    """(scores appris, warning éventuel). `scorer` : "auto" (selon `ALLIANCE_SCORE` et
    `ALLIANCE_COMPRENDRE`), None (score par règles seul) ou un scorer donné (tests). Les scores valent None quand le
    score appris n'est pas utilisé (règles demandées, ou repli sur erreur) et {} quand il
    l'est mais que la journée n'a aucun élément à noter : le brief appris reste alors vide
    plutôt que de retomber sur les règles (M9)."""
    warnings: list[str] = []
    if scorer == "auto":
        if os.environ.get(SCORE_ENV) == "regles":
            return None, None
        mode, unknown = understanding_mode()
        if unknown:
            warnings.append(unknown)
        # Demander Qwen, c'est demander le score appris : sans lui, Qwen ne servirait à rien.
        if mode == "n" and os.environ.get(SCORE_ENV, DEFAULT_MODE) == "regles":
            return None, _joined(warnings)
        if mode == "qwen":
            try:
                scorer = _current_qwen()
            except Exception as error:  # noqa: BLE001 — cache ou poids absents, vides, illisibles
                warnings.append(QWEN_UNAVAILABLE.format(type(error).__name__))
        if scorer == "auto":
            try:
                scorer = _default_scorer()
            except Exception as error:  # noqa: BLE001 — le brief ne casse jamais : repli annoncé
                return None, _joined([*warnings, UNAVAILABLE.format(type(error).__name__)])
    if scorer is None:
        return None, None
    try:
        scored = scorer.score_cases(cases, items, user, now)
    except PartialAnswers as error:
        return None, _joined([*warnings, UNAVAILABLE.format(error)])
    except Exception as error:  # noqa: BLE001 — modèle absent, téléchargement impossible…
        return None, _joined([*warnings, UNAVAILABLE.format(type(error).__name__)])
    # Un scoreur passé à la main peut rendre un simple dict : il n'a alors rien à annoncer.
    return scored, _joined([*warnings, *getattr(scored, "warnings", ())])


def _joined(warnings: Sequence[str]) -> str | None:
    return " ; ".join(warnings) or None


def download_model() -> None:
    """Télécharge le modèle d'embeddings (construction de l'image Docker)."""
    LearnedScorer().embedder.embed(["préchargement"])
