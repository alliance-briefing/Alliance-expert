"""Page « Historique » (#77) : briefs des 30 derniers jours, ouverture, cas vide, isolation."""

import re
from pathlib import Path

import pytest
from alliance_api.main import create_app
from alliance_api.stores import DemoItemStore
from fastapi.testclient import TestClient

from apps.api.tests.factories import DAY, USER_A, USER_B, make_item, write_day

# Jours de USER_A : DAY (2026-09-30, fixture) plus ceux-ci ; USER_B n'a que DAY.
OTHER_DAYS = ["2026-08-31", "2026-09-15"]


@pytest.fixture
def ui(data_root: Path) -> TestClient:
    for day in OTHER_DAYS:
        write_day(data_root, USER_A, day, [make_item(USER_A, 1)])
    client = TestClient(create_app(item_store=DemoItemStore(data_root), auth_mode="demo"))
    assert client.post("/login", data={"user_id": USER_A}).status_code == 200
    return client


def _days(page: str) -> list[str]:
    return re.findall(r'<a class="day-link" href="/\?date=([\d-]+)">', page)


def test_sans_connexion_redirige_vers_la_connexion(client: TestClient) -> None:
    response = client.get("/historique", follow_redirects=False)
    assert (response.status_code, response.headers["location"]) == (303, "/login")


def test_liste_les_30_jours_du_plus_recent_au_plus_ancien(ui: TestClient) -> None:
    page = ui.get(f"/historique?date={DAY}").text
    # 2026-08-31 est hors de la fenêtre de 30 jours qui finit le 30/09.
    assert _days(page) == [DAY, "2026-09-15"]
    assert "Du mardi 1 septembre au mercredi 30 septembre 2026" in page
    assert page.count("À générer") == 2


def test_un_brief_genere_s_affiche_et_s_ouvre(ui: TestClient) -> None:
    assert ui.post("/generate", data={"date": DAY}).status_code == 200
    page = ui.get(f"/historique?date={DAY}").text
    assert page.count("Brief prêt") == 1
    assert re.search(r"\d+ entrées?, généré le \d\d/\d\d à \d\d:\d\d", page)
    assert "1 brief généré sur 2 jours collectés" in page
    opened = ui.get(f"/?date={DAY}").text  # le lien de la liste ouvre la page du brief
    assert "L'essentiel du jour" in opened


def test_periode_sans_collecte_message_lisible(ui: TestClient) -> None:
    page = ui.get("/historique?date=2026-07-31").text
    assert "Aucun brief sur cette période." in page
    assert _days(page) == []
    assert 'href="/historique?date=2026-07-01"' in page  # 30 jours précédents


def test_navigation_entre_periodes(ui: TestClient) -> None:
    page = ui.get(f"/historique?date={DAY}").text
    assert 'href="/historique?date=2026-08-31">' in page  # veille du début de la fenêtre
    assert "30 jours suivants" in page  # le 30/09/2026 est passé
    assert 'aria-current="page"' in page


def test_un_utilisateur_ne_voit_que_ses_jours(data_root: Path) -> None:
    write_day(data_root, USER_A, "2026-09-15", [make_item(USER_A, 1)])
    client = TestClient(create_app(item_store=DemoItemStore(data_root), auth_mode="demo"))
    client.post("/login", data={"user_id": USER_B})
    assert _days(client.get(f"/historique?date={DAY}").text) == [DAY]


def test_page_du_brief_mene_a_l_historique(ui: TestClient) -> None:
    page = ui.get(f"/?date={DAY}").text
    assert f'href="/historique?date={DAY}"' in page
    assert "Historique des 30 derniers jours" in page
