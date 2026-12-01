"""Retour par entrée dans l'interface (#76) : utile / pas utile / faux, état, confirmation."""

import re
from datetime import UTC, datetime, timedelta
from pathlib import Path

import pytest
from alliance_api.main import create_app
from alliance_api.permissions import Policy
from alliance_api.resume import PendingStore
from alliance_api.sessions import MemorySessionStore
from alliance_api.stores import DemoItemStore
from fastapi.testclient import TestClient

from apps.api.tests.factories import DAY, USER_A, USER_B

BRIEF_ID = f"b_{DAY}_{USER_A}"


class Clock:
    def __init__(self) -> None:
        self.now = datetime(2026, 11, 18, 8, 0, tzinfo=UTC)

    def __call__(self) -> datetime:
        return self.now


@pytest.fixture
def clock() -> Clock:
    return Clock()


@pytest.fixture
def ui(data_root: Path, clock: Clock) -> TestClient:
    client = TestClient(
        create_app(
            item_store=DemoItemStore(data_root),
            session_store=MemorySessionStore(clock=clock),
            pending_store=PendingStore(clock=clock),
            auth_mode="demo",
        )
    )
    client.post("/login", data={"user_id": USER_A})
    assert client.post("/generate", data={"date": DAY}).status_code == 200
    return client


def _first_entry(page: str) -> tuple[str, str]:
    """Section et rang de la première entrée qui propose un retour."""
    section = re.search(r'name="section" value="(\w+)"', page)
    rank = re.search(r'name="rank" value="(\d+)"', page)
    assert section and rank
    return section.group(1), rank.group(1)


def _send(client: TestClient, section: str, rank: str, verdict: str, **changes: str):
    data = {"brief_id": BRIEF_ID, "section": section, "rank": rank, "verdict": verdict}
    return client.post("/retour", data={**data, "date": DAY, **changes}, follow_redirects=False)


def _pressed(page: str, uid: str) -> list[str]:
    """Verdicts marqués aria-pressed="true" dans le panneau de l'entrée `uid`."""
    drawer = page.split(f'id="d-{uid}"')[1].split("</dialog>")[0]
    return re.findall(r'value="(\w+)" class="verdict[^"]*" aria-pressed="true"', drawer)


def test_chaque_panneau_propose_trois_retours(ui: TestClient) -> None:
    page = ui.get(f"/?date={DAY}").text
    drawers = page.count('<dialog class="drawer"')
    assert drawers and page.count('action="/retour"') == drawers
    for label in (">Utile<", ">Pas utile<", ">Faux<"):
        assert page.count(label) == drawers
    assert not re.search(r'class="verdict[^"]*" aria-pressed="true"', page)  # aucun retour


def test_retour_enregistre_puis_confirme(ui: TestClient) -> None:
    section, rank = _first_entry(ui.get(f"/?date={DAY}").text)
    uid = f"{section}-{rank}"
    response = _send(ui, section, rank, "useful")
    assert response.status_code == 303
    assert response.headers["location"] == f"/?date={DAY}&envoye={uid}#d-{uid}"
    page = ui.get(response.headers["location"]).text
    assert _pressed(page, uid) == ["useful"]
    assert "Merci, votre retour « Utile » est enregistré." in page
    stored = ui.get("/feedback", params={"brief_id": BRIEF_ID}).json()
    assert [(f["section"], f["rank"], f["verdict"]) for f in stored] == [
        (section, int(rank), "useful")
    ]


def test_changer_d_avis_remplace_le_retour(ui: TestClient) -> None:
    section, rank = _first_entry(ui.get(f"/?date={DAY}").text)
    _send(ui, section, rank, "useful")
    _send(ui, section, rank, "wrong")
    page = ui.get(f"/?date={DAY}").text  # sans `envoye` : état seul, pas de confirmation
    assert _pressed(page, f"{section}-{rank}") == ["wrong"]
    assert "Merci, votre retour" not in page


def test_entree_inconnue_message_lisible(ui: TestClient) -> None:
    section, _ = _first_entry(ui.get(f"/?date={DAY}").text)
    response = _send(ui, section, "999", "useful")
    assert response.status_code == 422
    assert "Brief indisponible : aucune entrée à cette section et à ce rang" in response.text


def test_brief_d_un_autre_utilisateur_refuse(ui: TestClient) -> None:
    response = _send(ui, "actions", "1", "useful", brief_id=f"b_{DAY}_{USER_B}")
    assert response.status_code == 404
    assert ui.get("/feedback", params={"brief_id": BRIEF_ID}).json() == []


def test_sans_connexion_rien_n_est_enregistre(data_root: Path) -> None:
    client = TestClient(create_app(item_store=DemoItemStore(data_root), auth_mode="demo"))
    response = _send(client, "actions", "1", "useful")
    assert (response.status_code, response.headers["location"]) == (303, "/login")


def test_session_expiree_retour_enregistre_apres_reconnexion(ui: TestClient, clock: Clock) -> None:
    section, rank = _first_entry(ui.get(f"/?date={DAY}").text)
    clock.now += timedelta(minutes=61)  # une heure d'inactivité : session expirée
    response = _send(ui, section, rank, "not_useful")
    assert response.headers["location"] == "/login?expired=1"
    login = ui.post("/login", data={"user_id": USER_A}, follow_redirects=False)
    uid = f"{section}-{rank}"
    assert login.headers["location"] == f"/?date={DAY}&envoye={uid}#d-{uid}"
    assert _pressed(ui.get(login.headers["location"]).text, uid) == ["not_useful"]


def test_role_sans_permission_ne_voit_pas_les_boutons(data_root: Path) -> None:
    lecture = Policy(
        roles={"manager": frozenset({"brief:read_own", "brief:generate_own"})},
        users={},
        default_role="manager",
    )
    client = TestClient(
        create_app(item_store=DemoItemStore(data_root), policy=lecture, auth_mode="demo")
    )
    client.post("/login", data={"user_id": USER_A})
    page = client.post("/generate", data={"date": DAY}).text
    assert 'action="/retour"' not in page
    assert _send(client, "actions", "1", "useful").status_code == 403


def test_fichiers_statiques_recharges_apres_mise_a_jour(ui: TestClient) -> None:
    """L'ouverture du panneau après l'envoi vit dans app.js : une version en cache ne la
    ferait pas ; l'adresse change donc avec le contenu des fichiers."""
    page = ui.get(f"/?date={DAY}").text
    assert re.search(r'src="/static/app\.js\?v=[0-9a-f]{10}"', page)
    assert re.search(r'href="/static/app\.css\?v=[0-9a-f]{10}"', page)
