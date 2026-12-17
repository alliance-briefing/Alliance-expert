"""Les signaux du brief que la fiche de M8 ne voit pas (17/12), tirés du guide du lot 3 (v0.3).

M8 note un élément d'après sa seule carte, avec des poids appris sur 300 paires du simulateur.
Sur les journées de réglage, il plaçait les créneaux où le manager est seul, le point hebdo et
les rapports en retard devant un client qui menace de prendre un avocat. Ces signaux disent ce
que le guide regarde : une demande ouverte d'un client ou d'un assureur, une relance, une
menace, un délai écrit dans le mail et dépassé, une réunion sans autre participant.

Aucun ne reconnaît un expéditeur, un dossier ou un titre précis de la démo. Chaque signal vaut
0 ou 1, ou une quantité ramenée entre 0 et 1.
"""

from __future__ import annotations

import re
import unicodedata
from collections import Counter
from collections.abc import Sequence
from datetime import datetime

from contracts.models import Item
from packages.analyse.scoring.ml.comprendre import relation
from packages.analyse.scoring.ml.deadline import find_deadline

DEMANDS = ("decider", "faire", "repondre", "preparer", "relire")
WEEK = 7.0

SIGNALS = (
    "reunion:seul",
    "reunion:mail_lie",
    "reunion:dossier",
    "reunion:groupe",
    "demande:client",
    "demande:partenaire",
    "demande:hierarchie",
    "demande:interne",
    "demande:en_copie",
    "demande:relance",
    "demande:menace",
    "demande:delai_depasse",
    "demande:delai_du_jour",
    "demande:delai_futur",
    "demande:anciennete",
    "mail:decider",
    "mail:relire",
    "tache:relire_retard",
    "tache:decider_retard",
    "tache:anciennete_retard",
    "tache:titre_repete",
    "affaire:mail_et_tache",
    "affaire:taille",
)  # fmt: skip

_THREAT = re.compile(
    r"\b(avocat|juridique|tribunal|plainte|resili\w+|mise en demeure|contentieux|litige|"
    r"contest\w+|contre-expertise|reclamation)\b"
)
_REMINDER = re.compile(r"\b(relance|rappel d|sans (retour|reponse|nouvelles?)|pas eu de retour|"
                       r"aucune (nouvelle|reponse)|toujours pas|s'impatiente)\b")  # fmt: skip
_CASE_NUMBER = re.compile(r"\b\d{4}-\d{3,6}\b")


def _plain(text: str) -> str:
    return unicodedata.normalize("NFKD", text).encode("ascii", "ignore").decode().lower()


def title_counts(items: Sequence[Item]) -> Counter[str]:
    """Combien de tâches portent chaque titre : une tâche répétée est une routine."""
    return Counter(_plain(i.title).strip() for i in items if i.source == "task")


def signals(
    item: Item,
    card: dict,
    action: str,
    case: Sequence[Item],
    titles: Counter[str],
    manager: str,
    now: datetime,
) -> list[float]:
    """Les valeurs de SIGNALS pour un élément. `action` : celle de la compréhension ; `case` :
    les éléments de son affaire ; `titles` : `title_counts` de la journée."""
    on = dict.fromkeys(SIGNALS, 0.0)
    text = _plain(f"{item.title} {item.content_text or item.snippet}")
    others = [i for i in case if i.item_id != item.item_id]
    kinds = {i.source for i in others}
    if item.source == "calendar":
        people = sum(p.email.lower() != manager for p in item.participants)
        on["reunion:seul"] = float(people == 0)
        on["reunion:groupe"] = float(people >= 3)
        on["reunion:mail_lie"] = float("mail" in kinds)
        on["reunion:dossier"] = float(bool(_CASE_NUMBER.search(item.title)))
    elif item.source == "task":
        late = item.due_at is not None and item.due_at < now
        on["tache:relire_retard"] = float(late and action in ("relire", "decider", "faire")
                                          and bool(re.search(r"\b(relire|signer)\b", text)))  # fmt: skip
        on["tache:decider_retard"] = float(late and bool(re.search(r"\bvalider\b", text)))
        if late and item.due_at is not None:
            on["tache:anciennete_retard"] = min(
                (now - item.due_at).total_seconds() / 86400 / WEEK, 1
            )
        on["tache:titre_repete"] = float(titles[_plain(item.title).strip()] > 1)
    elif item.source == "mail" and action in DEMANDS:
        fields = {label: str(value) for label, value in card["fields"]}
        who = relation(fields.get("De", ""))
        on["demande:client"] = float(who == "client")
        on["demande:partenaire"] = float(who == "fournisseur")
        on["demande:hierarchie"] = float(who in ("hierarchie", "direction"))
        on["demande:interne"] = float(who == "interne")
        on["demande:en_copie"] = float("vous" in fields.get("Copie", ""))
        on["demande:relance"] = float(bool(_REMINDER.search(text)))
        on["demande:menace"] = float(bool(_THREAT.search(text)))
        on["demande:anciennete"] = min((now - item.created_at).total_seconds() / 86400 / WEEK, 1)
        deadline = find_deadline(item.content_text or item.snippet, item.created_at)
        if deadline:
            days = deadline.days_left(now)
            on["demande:delai_depasse"] = float(days < 0)
            on["demande:delai_du_jour"] = float(days == 0)
            on["demande:delai_futur"] = float(days > 0)
        on["mail:decider"] = float(action == "decider")
        on["mail:relire"] = float(
            action == "relire" or bool(re.search(r"\b(relire|signer)\b", text))
        )
    on["affaire:mail_et_tache"] = float(
        {"mail", "task"} <= kinds | {item.source} and item.source in ("mail", "task")
    )
    on["affaire:taille"] = min(len(others) / 4, 1)
    return [on[name] for name in SIGNALS]
