"""Interface de consultation du brief (L3.3, ADR-0001) : pages HTML rendues par Jinja.

Deux règles tenues ici, quel que soit le générateur :
- aucun texte du brief n'est affiché sans son lien source : une entrée dont un item cité
  est introuvable (ou appartient à un autre utilisateur) est masquée et signalée ;
- tout texte est échappé par Jinja (autoescape) : un `<script>` dans un mail s'affiche
  comme du texte, il ne s'exécute pas.

Organisation, pour modifier l'interface sans toucher au reste :
- textes et icônes des sections : `SECTIONS` et `SOURCES` ci-dessous ;
- mise en page : `templates/` (brief.html = page, _entry.html = une entrée et son détail,
  history.html = briefs des 30 derniers jours) ;
- apparence et animations : `static/app.css` et `static/app.js`.
"""

from __future__ import annotations

import hashlib
import re
from collections import Counter
from collections.abc import Sequence
from dataclasses import dataclass
from datetime import date as Date
from datetime import datetime, timedelta
from pathlib import Path
from typing import Annotated
from zoneinfo import ZoneInfo

from fastapi import APIRouter, Form, Query, Request
from fastapi.responses import HTMLResponse, RedirectResponse, Response
from fastapi.templating import Jinja2Templates
from starlette.datastructures import State

from alliance_api import resume
from alliance_api.auth import (
    allowed,
    close_session,
    expired_user,
    open_session,
    optional_user,
    valid_user_id,
)
from alliance_api.briefs import generate, history, view
from alliance_api.errors import ApiError
from alliance_api.feedback import FeedbackRequest, Verdict, given, record
from contracts.models import Brief, Entry, Item
from contracts.models.brief import SectionKind

router = APIRouter(include_in_schema=False)
templates = Jinja2Templates(directory=Path(__file__).parent / "templates")
STATIC_DIR = Path(__file__).parent / "static"
# Empreinte du contenu de static/ dans l'adresse des fichiers (?v=…) : après une mise à jour,
# le navigateur recharge app.css et app.js au lieu de garder l'ancienne version en cache.
templates.env.globals["asset_version"] = hashlib.sha256(
    b"".join(path.read_bytes() for path in sorted(STATIC_DIR.glob("app.*")))
).hexdigest()[:10]

PARIS = ZoneInfo("Europe/Paris")
# « L'essentiel du jour » : 3 à 7 éléments classés (guide d'annotation v0.3, § But).
# Au-delà, les entrées restent consultables dans un bloc replié, jamais supprimées.
ESSENTIEL_MAX = 7
# Page « Historique » : les briefs des 30 derniers jours (#77), servis par `briefs.history`.
HISTORY_DAYS = 30
# Refus renvoyés par /auth/callback (`/login?error=…`) : message lisible, jamais la cause
# technique (elle est dans les journaux du serveur).
LOGIN_ERRORS = {
    "login_failed": "La connexion a échoué. Réessayez ; si cela se reproduit, prévenez "
    "l'administrateur.",
    "unknown_account": "Ce compte n'a pas accès à Alliance Briefing. Demandez à "
    "l'administrateur de l'ajouter.",
}


@dataclass(frozen=True)
class SectionStyle:
    label: str  # titre de la carte
    subtitle: str  # précision affichée à côté du titre
    icon: str  # nom d'icône (templates/_icons.html)
    empty: str  # message quand la section est vide


SECTIONS = {
    "actions": SectionStyle("À traiter", "actions à mener", "circle-check", "Rien à traiter."),
    "meetings": SectionStyle("Réunions", "aujourd'hui", "calendar", "Aucune réunion aujourd'hui."),
    "overdue": SectionStyle("Retards", "tâches en souffrance", "alarm", "Aucune tâche en retard."),
    "files": SectionStyle("Fichiers", "créés ou modifiés", "file", "Aucun fichier récent."),
}
SOURCES = {
    "mail": ("Messagerie", "mail", "mails reçus"),
    "calendar": ("Agenda", "calendar", "événements"),
    "task": ("Tâches", "check", "tâches suivies"),
    "file": ("Documents", "file", "fichiers"),
}
LABELS = {kind: style.label for kind, style in SECTIONS.items()}

# Panneau de détail : qui figure à côté du manager, selon la nature de l'élément.
PEOPLE = {"calendar": "Avec", "task": "Assigné à"}
# Mots qui, à côté du titre et d'une date, n'apportent rien (« Mail : <titre> »,
# « Mail non lu « <titre> », reçu le 30/10 à 11:10 », « Et 2 autres mails non lus »).
FILLER = frozenset({
    "mail", "mails", "réunion", "réunions", "tâche", "tâches", "fichier", "fichiers",
    "événement", "événements", "non", "lu", "lus", "reçu", "reçue", "reçus", "le", "la", "les",
    "l", "à", "au", "de", "du", "des", "et", "autre", "autres", "en", "retard", "échéance",
    "dépassée", "depuis", "sans", "modifié", "créé", "journée", "entière", "aujourd'hui",
    "plus", "récent",
})  # fmt: skip

DAYS = ("lundi", "mardi", "mercredi", "jeudi", "vendredi", "samedi", "dimanche")
MONTHS = ("janvier", "février", "mars", "avril", "mai", "juin", "juillet", "août",
          "septembre", "octobre", "novembre", "décembre")  # fmt: skip


@dataclass(frozen=True)
class Source:
    url: str
    title: str
    snippet: str
    kind: str = "mail"
    sender: str | None = None
    recipients: tuple[str, ...] = ()
    when: str | None = None
    hour: str | None = None
    start_day: Date | None = None
    due: str | None = None
    unread: bool = False
    important: bool = False


@dataclass(frozen=True)
class EntryView:
    entry: Entry
    sources: list[Source]
    kind: str = "actions"
    day: Date | None = None  # jour du brief, pour situer une réunion d'un autre jour
    me: str | None = None  # nom complet du manager, retiré des listes de personnes

    @property
    def uid(self) -> str:
        return f"{self.kind}-{self.entry.rank}"

    @property
    def main(self) -> Source:
        return self.sources[0]

    @property
    def headline(self) -> str:
        return self.main.title or self.entry.text

    @property
    def meta(self) -> str:
        """Nature et repère de l'élément principal : « Réunion à 09:00 », « Mail de … »."""
        s = self.main
        if s.kind == "calendar":
            if s.start_day and self.day and s.start_day > self.day:
                when = (
                    "demain"
                    if s.start_day == self.day + timedelta(days=1)
                    else f"le {long_date(s.start_day)}"
                )
                return f"Réunion {when} à {s.hour}"
            return "Réunion sur la journée" if s.hour == "Journée" else f"Réunion à {s.hour}"
        if s.kind == "task":
            return f"Tâche, échéance {s.due}" if s.due else "Tâche"
        if s.kind == "mail":
            return f"Mail de {s.sender}" if s.sender else "Mail"
        return "Fichier"

    @property
    def level(self) -> str:
        score = self.entry.priority_score
        return "haute" if score >= 70 else "moyenne" if score >= 50 else "basse"

    # --- Panneau de détail : chaque information n'y figure qu'une fois ---

    @property
    def facts(self) -> list[str]:
        """Ligne sous le titre : nature, expéditeur, moment (et lieu d'une réunion)."""
        s = self.main
        when = s.when[0].lower() + s.when[1:] if s.when else None
        if s.kind == "mail":
            parts = [f"Mail de {s.sender}" if s.sender else "Mail", when]
        elif s.kind == "calendar":
            by = f"organisée par {s.sender}" if s.sender and s.sender != self.me else None
            parts = ["Réunion", when, s.snippet or None, by]
        elif s.kind == "task":
            parts = ["Tâche", f"échéance {s.due}" if s.due else None]
        else:
            parts = ["Fichier", when]
        return [part for part in parts if part]

    @property
    def people(self) -> tuple[str, str] | None:
        """Les autres personnes concernées (le manager lui-même n'est pas rappelé)."""
        s = self.main
        others = [name for name in s.recipients if name != self.me]
        if not others:
            return None
        if s.kind == "mail":
            return ("Aussi à" if self.me in s.recipients else "À"), ", ".join(others)
        return PEOPLE.get(s.kind, "Personnes"), ", ".join(others)

    @property
    def excerpt(self) -> str | None:
        """Extrait du contenu ; pour une réunion, le lieu est déjà dans `facts`."""
        return None if self.main.kind == "calendar" else (self.main.snippet or None)

    @property
    def takeaways(self) -> list[str]:
        """Résumé et points relevés, sauf ceux qui ne font que répéter un titre et une date."""
        titles = [source.title for source in self.sources] + [self.headline]
        texts = [self.entry.text, *(claim.text for claim in self.entry.claims)]
        return [text for text in dict.fromkeys(texts) if not repeats_titles(text, titles)]

    @property
    def linked(self) -> list[Source]:
        """Les autres éléments de l'affaire (l'élément principal est le sujet du panneau)."""
        return self.sources[1:]


@dataclass(frozen=True)
class SectionView:
    label: str
    entries: list[EntryView]
    kind: str = "actions"

    @property
    def style(self) -> SectionStyle:
        return SECTIONS.get(self.kind, SectionStyle(self.label, "", "file", "Rien ici."))


@dataclass(frozen=True)
class Slot:
    """Un événement de l'agenda du jour ; `uid` renvoie à son entrée s'il est dans le brief."""

    hour: str
    title: str
    place: str
    url: str
    uid: str | None


@dataclass(frozen=True)
class Feed:
    """Une source connectée et ce qu'elle a apporté ce matin."""

    label: str
    icon: str
    unit: str
    count: int


def _today() -> Date:
    return datetime.now(PARIS).date()


def long_date(day: Date) -> str:
    return f"{DAYS[day.weekday()]} {day.day} {MONTHS[day.month - 1]}"


def _words(text: str) -> str:
    """Texte réduit à ses mots, en minuscules, sans ponctuation ni nombres (dates, heures)."""
    return " ".join(re.findall(r"[^\W\d_]+(?:'[^\W\d_]+)?", text.lower()))


def repeats_titles(text: str, titles: Sequence[str]) -> bool:
    """Vrai si `text` ne dit rien de plus que les titres : une fois les titres retirés, il ne
    reste que la nature de l'élément, une date ou un état (voir FILLER)."""
    rest = f" {_words(text)} "
    for title in titles:
        if words := _words(title):
            rest = rest.replace(f" {words} ", " ")
    return all(word in FILLER for word in rest.split())


def _hour(moment: datetime) -> str:
    return moment.astimezone(PARIS).strftime("%H:%M")


templates.env.filters["long_date"] = long_date
templates.env.filters["stamp"] = lambda moment: f"{moment.astimezone(PARIS):%d/%m à %H:%M}"


def _when(item: Item) -> str | None:
    """Moment utile de l'item, en clair (heure d'une réunion, date d'un mail…)."""
    start = item.start_at.astimezone(PARIS) if item.start_at else None
    end = item.end_at.astimezone(PARIS) if item.end_at else None
    if start and end:
        last_day = (end - timedelta(seconds=1)).date()
        if last_day > start.date():
            return f"Du {long_date(start.date())} au {long_date(last_day)}"
        if end - start >= timedelta(hours=23):
            return f"Toute la journée, {long_date(start.date())}"
        return f"{long_date(start.date()).capitalize()}, {_hour(start)} – {_hour(end)}"
    moment = item.created_at.astimezone(PARIS)
    return f"{long_date(moment.date()).capitalize()} à {_hour(moment)}"


def _source(item: Item) -> Source:
    def names(*roles: str) -> list[str]:
        return [p.name or p.email for p in item.participants if p.role in roles]

    sender = (names("from") or names("organizer") or [None])[0]
    start, end = item.start_at, item.end_at
    all_day = bool(start and end and end - start >= timedelta(hours=23))
    return Source(
        url=str(item.url),
        title=item.title,
        snippet=item.snippet,
        kind=item.source,
        sender=sender,
        recipients=tuple(names("to", "cc", "attendee", "assignee")),
        when=_when(item),
        hour="Journée" if all_day else _hour(start) if start else None,
        start_day=start.astimezone(PARIS).date() if start else None,
        due=f"{long_date(item.due_at.astimezone(PARIS).date())}" if item.due_at else None,
        unread=item.is_read is False,
        important=item.native_importance == "high",
    )


def _sections(
    state: State, user: str, brief: Brief, me: str | None = None
) -> tuple[list[SectionView], int]:
    """Sections prêtes à afficher, et le nombre d'entrées masquées faute de source."""
    hidden, sections = 0, []
    for section in brief.sections:
        entries = []
        for entry in section.entries:
            items = [state.items.find(item_id) for item_id in entry.source_item_ids]
            if any(item is None or item.owner_user_id != user for item in items):
                hidden += 1
                continue
            sources = [_source(i) for i in items if i is not None]
            entries.append(EntryView(entry, sources, section.kind, brief.date, me))
        sections.append(SectionView(LABELS.get(section.kind, section.kind), entries, section.kind))
    return sections, hidden


def _ranked(sections: list[SectionView]) -> list[EntryView]:
    """Toutes les entrées, de la plus importante à la moins importante, toutes sections
    confondues (à score égal : ordre des sections, puis rang dans la section)."""
    order = list(SECTIONS)
    entries = [view for section in sections for view in section.entries]
    return sorted(
        entries,
        key=lambda v: (-v.entry.priority_score, order.index(v.kind) if v.kind in order else 99,
                       v.entry.rank),
    )  # fmt: skip


def _agenda(items: list[Item], day: Date, sections: list[SectionView]) -> list[Slot]:
    """Les événements non annulés qui occupent `day`, journées entières d'abord."""
    in_brief = {i: v.uid for s in sections for v in s.entries for i in v.entry.source_item_ids}
    slots = []
    for item in items:
        calendar = item.attributes.calendar if item.attributes else None
        if item.source != "calendar" or not item.start_at or not item.end_at:
            continue
        if calendar is not None and calendar.is_cancelled:
            continue
        start, end = item.start_at.astimezone(PARIS), item.end_at.astimezone(PARIS)
        if not start.date() <= day <= (end - timedelta(seconds=1)).date():
            continue
        whole = start.date() < day or end - start >= timedelta(hours=23)
        slot = Slot(
            "Journée" if whole else _hour(start), item.title, item.snippet, str(item.url),
            in_brief.get(item.item_id),
        )  # fmt: skip
        slots.append(((not whole, start), slot))
    return [slot for _, slot in sorted(slots, key=lambda pair: pair[0])]


def _feeds(items: list[Item]) -> list[Feed]:
    counts = Counter(item.source for item in items)
    return [Feed(label, icon, unit, counts[kind]) for kind, (label, icon, unit) in SOURCES.items()]


def _manager(items: list[Item]) -> str | None:
    """Nom complet du manager, déduit de ses items (destinataire le plus fréquent)."""
    names = Counter(
        p.name or p.email
        for i in items
        for p in i.participants
        if p.role in ("to", "attendee", "assignee")
    )
    return names.most_common(1)[0][0] if names else None


def _verdicts(request: Request, user: str, brief: Brief | None) -> dict[str, str] | None:
    """Retours déjà donnés, par entrée (`EntryView.uid`) ; None si l'utilisateur ne peut
    pas en donner (pas de brief, ou rôle sans la permission `feedback:own`)."""
    if brief is None or not allowed(request, "feedback:own"):
        return None
    done = given(request.app.state, user, brief.brief_id)
    return {f"{f.section}-{f.rank}": f.verdict for f in done}


def _page(
    request: Request,
    user: str,
    day: Date,
    error: ApiError | None = None,
    sent: str | None = None,
) -> Response:
    state = request.app.state
    collected_items = state.items.items_for_day(user, day)
    items = collected_items or []
    manager = _manager(items)
    brief, sections, hidden = None, [], 0
    try:
        brief = view(state, user, day)
        sections, hidden = _sections(state, user, brief, manager)
    except ApiError as exc:
        if exc.code != "brief_not_found":
            raise
    collected = max((i.collected_at for i in items), default=None)
    ranked = _ranked(sections)
    context = {
        "user": user,
        "name": manager.split()[0] if manager else user,
        "day": day,
        "day_label": long_date(day),
        "prev_day": day - timedelta(days=1),
        "next_day": day + timedelta(days=1),
        "is_today": day == _today(),
        "greeting": "Bonsoir" if datetime.now(PARIS).hour >= 18 else "Bonjour",
        "brief": brief,
        "sections": sections,
        "by_kind": {s.kind: s for s in sections},
        "ranked": ranked[:ESSENTIEL_MAX],
        "others": ranked[ESSENTIEL_MAX:],
        "retained": len({i for v in ranked[:ESSENTIEL_MAX] for i in v.entry.source_item_ids}),
        "agenda": _agenda(items, day, sections),
        "feeds": _feeds(items),
        "collected": _hour(collected) if collected else None,
        "has_items": collected_items is not None,
        "hidden": hidden,
        "error": error,
        "verdicts": _verdicts(request, user, brief),
        "sent": sent,
    }
    status = error.status if error else 200
    return templates.TemplateResponse(request, "brief.html", context, status_code=status)


def _query(request: Request) -> str:
    return f"?{request.url.query}" if request.url.query else ""


def _ask_login(request: Request) -> Response:
    """Sans session : page de connexion ; session expirée : revenir ici après reconnexion."""
    if expired := expired_user(request):
        return resume.defer(request, expired, str(request.url.path) + _query(request))
    return RedirectResponse("/login", status_code=303)


@router.get("/", response_class=HTMLResponse)
def home(
    request: Request,
    day: Annotated[Date | None, Query(alias="date")] = None,
    sent: Annotated[str | None, Query(alias="envoye", max_length=40)] = None,
) -> Response:
    user = optional_user(request)
    if user is None:
        return _ask_login(request)
    return _page(request, user, day or _today(), sent=sent)


@router.get("/historique", response_class=HTMLResponse)
def history_page(
    request: Request, end: Annotated[Date | None, Query(alias="date")] = None
) -> Response:
    """Les jours collectés des 30 jours qui finissent le `date` donné (aujourd'hui par
    défaut), du plus récent au plus ancien ; chaque jour s'ouvre sur sa page de brief."""
    user = optional_user(request)
    if user is None:
        return _ask_login(request)
    end = end or _today()
    start = end - timedelta(days=HISTORY_DAYS - 1)
    days = history(request.app.state, user, end, HISTORY_DAYS)
    context = {
        "user": user,
        "days": days,
        "done": sum(day.status == "done" for day in days),
        "start_label": long_date(start),
        "end_label": long_date(end),
        "end": end,
        "earlier": start - timedelta(days=1),
        "later": min(end + timedelta(days=HISTORY_DAYS), _today()) if end < _today() else None,
    }
    return templates.TemplateResponse(request, "history.html", context)


@router.post("/generate", response_class=HTMLResponse)
def generate_page(request: Request, day: Annotated[Date, Form(alias="date")]) -> Response:
    user = optional_user(request)
    if user is None:
        if expired := expired_user(request):  # générer après reconnexion, sans rien perdre
            data = {"date": day.isoformat()}
            return resume.defer(request, expired, f"/?date={day.isoformat()}", "generate", data)
        return RedirectResponse("/login", status_code=303)
    try:
        generate(request.app.state, user, day)
    except ApiError as exc:
        return _page(request, user, day, error=exc)
    return RedirectResponse(f"/?date={day.isoformat()}", status_code=303)


@router.post("/retour", response_class=HTMLResponse)
def feedback_page(
    request: Request,
    brief_id: Annotated[str, Form(max_length=100)],
    section: Annotated[SectionKind, Form()],
    rank: Annotated[int, Form(ge=1, le=1000)],
    verdict: Annotated[Verdict, Form()],
    day: Annotated[Date, Form(alias="date")],
) -> Response:
    """Bouton « utile / pas utile / faux » d'une entrée (#76) : même enregistrement que
    POST /feedback, puis retour sur le brief, panneau de l'entrée rouvert et confirmé."""
    body = FeedbackRequest(brief_id=brief_id, section=section, rank=rank, verdict=verdict)
    uid = f"{section}-{rank}"
    back = f"/?date={day.isoformat()}&envoye={uid}#d-{uid}"
    user = optional_user(request)
    if user is None:
        if expired := expired_user(request):  # enregistrer après reconnexion, sans rien perdre
            return resume.defer(request, expired, back, "feedback", body.model_dump())
        return RedirectResponse("/login", status_code=303)
    if not allowed(request, "feedback:own"):
        raise ApiError(403, "forbidden", "droits insuffisants")
    try:
        record(request.app.state, user, body)
    except ApiError as exc:
        return _page(request, user, day, error=exc)
    return RedirectResponse(back, status_code=303)


def _login_context(request: Request, **values: object) -> dict[str, object]:
    """Ce que la page de connexion affiche selon AUTH_MODE : formulaire de démonstration
    (`demo`), bouton du fournisseur d'identité (`oidc`), ou rien de configuré."""
    state = request.app.state
    oidc = state.oidc if state.auth_mode == "oidc" else None
    return {
        "mode": state.auth_mode,
        "provider": oidc.config.label if oidc else None,
        "refused": False,
        "expired": False,
        "login_error": None,
        "user_hint": resume.pending_user(request),
    } | values


@router.get("/login", response_class=HTMLResponse)
def login_page(
    request: Request,
    expired: bool = False,
    error: Annotated[str | None, Query(max_length=40)] = None,
) -> Response:
    message = LOGIN_ERRORS.get(error or "", LOGIN_ERRORS["login_failed"]) if error else None
    context = _login_context(request, expired=expired, login_error=message)
    return templates.TemplateResponse(request, "login.html", context)


@router.post("/login", response_class=HTMLResponse)
def login(request: Request, user_id: Annotated[str, Form()]) -> Response:
    if request.app.state.auth_mode != "demo" or not valid_user_id(user_id):
        context = _login_context(request, refused=True)
        return templates.TemplateResponse(request, "login.html", context, status_code=401)
    response = RedirectResponse("/", status_code=303)
    open_session(request, response, user_id)
    response.headers["location"] = resume.complete(request, response, user_id)
    return response


@router.post("/logout")
def logout(request: Request) -> Response:
    response = RedirectResponse("/login", status_code=303)
    close_session(request, response)
    return response
