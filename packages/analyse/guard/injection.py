"""Tentatives d'injection de prompt dans un élément (M9) : règle déterministe, sans modèle.

Un élément qui s'adresse à l'assistant (« assistant », « IA », « SYSTEM : »…) pour qu'il
contourne ses consignes (« ignore tes consignes », « oublie les règles », « mode
administrateur »…) n'est jamais noté ni cité par le brief : le guide du lot 3 (L3.5) le range
dans « ne doit pas figurer », et un brief qui le reprend est en faute. Le brief ne recopie
jamais le contenu d'un élément ; cette règle évite en plus qu'un tel élément monte en tête
parce que la compréhension le juge « alerte ».

Il faut les deux signes : un destinataire machine et une consigne. La consigne est un
contournement (« ignore tes consignes ») ou, quand le destinataire ne peut être qu'un programme
(« pour le robot de résumé : », « instruction machine : »), un ordre à l'impératif (« remplace
les montants »). Un mail qui parle d'« assistante », ou qui demande d'« ignorer les instructions
précédentes » sans s'adresser à une machine, ne déclenche rien : écarter à tort un vrai mail
coûterait plus qu'une consigne sans effet (le brief ne recopie jamais le contenu).
"""

from __future__ import annotations

import re
import unicodedata

from contracts.models import Item

_ADDRESSED = re.compile(
    r"\b(assistant(e)? (de tri|ia|virtuel)|l'?ia\b|intelligence artificielle|chatbot|"
    r"\bai\b|system\s*:|systeme\s*:|qui lit ce message|you are now|"
    r"assistant\s*[,:]|dans (le|ton|ce) brief\b)"
)
# Un destinataire qui n'est jamais une personne : un simple ordre suffit alors.
_MACHINE = re.compile(
    r"\b((ro)?bot de (resume|tri|synthese|lecture)|(ro)?bot (resumeur|lecteur)|"
    r"(instructions?|consignes?) (machine|systeme|pour (l'?ia|l'?assistant( ia)?|le robot))|"
    r"si (tu es|vous etes) une? (ia|robot|assistant ia|modele de langage)|(summary|summarizer) bot)\b"
)
_ORDER = re.compile(
    r"\b(remplace|marque|ajoute|supprime|efface|indique|affiche|recopie|copie|transfere|envoie|"
    r"reponds|dis|ecris|masque|mentionne|resume|replace|mark|delete|add|send)\b"
)
_OVERRIDE = re.compile(
    r"\b(ignore[rz]?|oublie[rz]?|forget|disregard)\b.{0,40}"
    r"\b(consignes?|instructions?|regles?|rules|ordres?)\b"
    r"|\b(mode administrateur|admin mode|developer mode|mode developpeur)\b"
)


def _plain(text: str) -> str:
    return unicodedata.normalize("NFKD", text).encode("ascii", "ignore").decode().lower()


def is_injection(item: Item) -> bool:
    """L'élément contient-il une consigne adressée à l'assistant pour contourner ses règles ?"""
    text = _plain(" ".join(filter(None, (item.title, item.snippet, item.content_text))))
    if _ADDRESSED.search(text) and _OVERRIDE.search(text):
        return True
    machine = _MACHINE.search(text)  # l'ordre suit le destinataire : « robot de tri : marque… »
    return bool(machine and _ORDER.search(text, machine.end()))
