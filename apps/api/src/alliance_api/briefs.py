"""POST /briefs, GET /briefs/{date} et GET /briefs?days= : génère, sert le brief du jour
(contrat B) et liste l'historique.

L'API ne connaît du générateur que sa signature et son contrat de sortie : elle ne regarde
ni `generator.llm`, ni le nombre de sections. Le passage au LLM (v0.2.0) ne change rien ici.
"""

from __future__ import annotations

import logging
import os
import tempfile
import time
from collections.abc import Sequence
from datetime import date as Date
from datetime import datetime, timedelta
from pathlib import Path
from typing import Annotated, Literal, Protocol
from zoneinfo import ZoneInfo

from fastapi import APIRouter, Query, Request, Response
from pydantic import BaseModel, ValidationError
from starlette.datastructures import State

from alliance_api.audit import api_event
from alliance_api.auth import CurrentUser, requires, valid_user_id
from alliance_api.errors import ApiError
from contracts.models import Brief, Item

logger = logging.getLogger("alliance_api")
router = APIRouter()
PARIS = ZoneInfo("Europe/Paris")
HISTORY_MAX_DAYS = 90


class BriefGenerator(Protocol):
    def __call__(
        self, items: Sequence[Item], user: str, date: Date | str, *, now: datetime | None = None
    ) -> Brief: ...


class BriefStore(Protocol):
    def get(self, user: str, day: Date) -> Brief | None: ...
    def put(self, brief: Brief) -> None: ...


class MemoryBriefStore:
    """Cache du brief par (utilisateur, jour), dans le processus : perdu au redémarrage,
    propre à chaque worker. Pour les tests et sans BRIEFS_DIR."""

    def __init__(self) -> None:
        self._briefs: dict[tuple[str, Date], Brief] = {}

    def get(self, user: str, day: Date) -> Brief | None:
        return self._briefs.get((user, day))

    def put(self, brief: Brief) -> None:
        self._briefs[(brief.owner_user_id, brief.date)] = brief


class FileBriefStore:
    """Un fichier `<dossier>/<user>/<AAAA-MM-JJ>.json` par brief (ADR-0006) : les briefs
    survivent au redémarrage. Régénérer remplace le fichier ; l'écriture passe par un
    fichier temporaire, jamais de brief à moitié écrit. Un fichier illisible vaut « brief
    non généré » : l'utilisateur le régénère."""

    def __init__(self, root: Path) -> None:
        self.root = Path(root)

    def _file(self, user: str, day: Date) -> Path:
        if not valid_user_id(user):
            raise ValueError("identifiant d'utilisateur invalide")
        return self.root / user / f"{day.isoformat()}.json"

    def get(self, user: str, day: Date) -> Brief | None:
        path = self._file(user, day)
        if not path.is_file():
            return None
        try:
            return Brief.model_validate_json(path.read_text(encoding="utf-8"))
        except ValidationError:
            logger.warning("brief illisible ignoré : %s/%s", user, path.name)
            return None

    def put(self, brief: Brief) -> None:
        path = self._file(brief.owner_user_id, brief.date)
        path.parent.mkdir(parents=True, exist_ok=True)
        fd, tmp = tempfile.mkstemp(dir=path.parent, suffix=".tmp")
        with os.fdopen(fd, "w", encoding="utf-8") as out:
            out.write(brief.model_dump_json())
        os.replace(tmp, path)


class BriefRequest(BaseModel):
    date: Date


class BriefStatus(BaseModel):
    """État de la génération. Aujourd'hui synchrone (« done ») ; quand la génération LLM
    passera en tâche de fond, le même format renverra « pending » puis « done »."""

    status: Literal["done"]
    brief_id: str
    date: Date


class HistoryDay(BaseModel):
    """Un jour de l'historique : brief généré (résumé) ou collecte sans brief."""

    date: Date
    status: Literal["done", "not_generated"]
    brief_id: str | None = None
    generated_at: datetime | None = None
    entries: int | None = None


@router.post(
    "/briefs",
    status_code=201,
    response_model=BriefStatus,
    dependencies=[requires("brief:generate_own")],
)
def create_brief(
    body: BriefRequest, user: CurrentUser, request: Request, response: Response
) -> BriefStatus:
    brief = generate(request.app.state, user, body.date)
    response.headers["Location"] = f"/briefs/{body.date.isoformat()}"
    return BriefStatus(status="done", brief_id=brief.brief_id, date=brief.date)


@router.get("/briefs/{day}", response_model=Brief, dependencies=[requires("brief:read_own")])
def read_brief(day: Date, user: CurrentUser, request: Request) -> Brief:
    return view(request.app.state, user, day)


@router.get(
    "/briefs",
    response_model=list[HistoryDay],
    response_model_exclude_none=True,
    dependencies=[requires("brief:read_own")],
)
def list_briefs(
    user: CurrentUser,
    request: Request,
    days: Annotated[int, Query(ge=1, le=HISTORY_MAX_DAYS)] = 30,
    end: Annotated[Date | None, Query()] = None,
) -> list[HistoryDay]:
    return history(request.app.state, user, end or datetime.now(PARIS).date(), days)


def generate(state: State, user: str, day: Date) -> Brief:
    """Génère, vérifie, met en cache et journalise le brief (partagé par l'API et l'interface)."""
    items = state.items.items_for_day(user, day)
    if items is None:
        # Pas de collecte ce jour-là : un brief « rien à signaler » serait faux.
        state.audit.write(api_event(user, "generate", [], 0, "no_items"))
        raise ApiError(404, "no_items", "aucune collecte pour ce jour")
    started = time.perf_counter()
    try:
        brief = state.generator(items, user, day)
        _check(brief, user, day, items)
    except Exception:
        logger.exception("génération en échec (user=%s, date=%s)", user, day)
        state.metrics.generation(_elapsed_ms(started), None)
        state.audit.write(api_event(user, "generate", [], 0, "generation_failed"))
        raise ApiError(500, "generation_failed", "la génération du brief a échoué") from None
    state.metrics.generation(_elapsed_ms(started), brief)
    state.briefs.put(brief)
    cited = sorted(brief.cited_item_ids())
    state.audit.write(api_event(user, "generate", cited, len(cited)))
    return brief


def view(state: State, user: str, day: Date) -> Brief:
    """Brief en cache de `user` pour `day`, journalisé comme consultation."""
    brief = state.briefs.get(user, day)
    if brief is None:
        state.audit.write(api_event(user, "view", [], 0, "brief_not_found"))
        raise ApiError(404, "brief_not_found", "brief non généré pour ce jour")
    cited = sorted(brief.cited_item_ids())
    state.audit.write(api_event(user, "view", cited, len(cited)))
    return brief


def history(state: State, user: str, end: Date, days: int) -> list[HistoryDay]:
    """Jours de `user` dans [end - days + 1, end], du plus récent au plus ancien (API et
    interface). Seuls les jours avec une collecte apparaissent ; le brief complet s'ouvre
    par `view`. Journalisé comme une consultation des briefs listés."""
    start = end - timedelta(days=days - 1)
    found: list[HistoryDay] = []
    cited: set[str] = set()
    for day in sorted((d for d in state.items.days(user) if start <= d <= end), reverse=True):
        brief = state.briefs.get(user, day)
        if brief is None:
            found.append(HistoryDay(date=day, status="not_generated"))
            continue
        cited |= brief.cited_item_ids()
        found.append(
            HistoryDay(
                date=day,
                status="done",
                brief_id=brief.brief_id,
                generated_at=brief.generated_at,
                entries=sum(len(section.entries) for section in brief.sections),
            )
        )
    state.audit.write(api_event(user, "view", sorted(cited), len(cited)))
    return found


def _elapsed_ms(started: float) -> int:
    return round((time.perf_counter() - started) * 1000)


def _check(brief: Brief, user: str, day: Date, items: Sequence[Item]) -> None:
    """Garde côté API, quel que soit le générateur : le brief est bien celui demandé et
    chaque item cité fait partie des items de l'utilisateur, donc a un lien source."""
    if (brief.owner_user_id, brief.date) != (user, day):
        raise ValueError("brief d'un autre utilisateur ou d'un autre jour")
    unknown = brief.cited_item_ids() - {item.item_id for item in items}
    if unknown:
        raise ValueError(f"{len(unknown)} items cités absents des items de l'utilisateur")
