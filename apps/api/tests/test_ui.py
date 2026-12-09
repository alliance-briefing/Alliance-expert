"""Interface (L3.3) : connexion de démo, XSS, lien source pour chaque texte, alertes."""

import re
from collections.abc import Sequence
from datetime import date
from pathlib import Path

import pytest
from alliance_api.auth import DEMO_COOKIE
from alliance_api.main import create_app
from alliance_api.stores import DemoItemStore
from alliance_api.ui import repeats_titles
from fastapi.testclient import TestClient

from apps.api.tests.factories import DAY, USER_A, USER_B, XSS, make_item, write_day
from contracts.models import Brief, Item
from packages.analyse import generate_brief


def _logged_in(client: TestClient, user: str = USER_A) -> TestClient:
    response = client.post("/login", data={"user_id": user}, follow_redirects=False)
    assert response.status_code == 303
    assert "samesite=strict" in response.headers["set-cookie"].lower()
    assert "httponly" in response.headers["set-cookie"].lower()
    return client


def _brief_page(client: TestClient) -> str:
    response = client.post("/generate", data={"date": DAY})
    assert response.status_code == 200, response.text
    return response.text


def test_sans_connexion_redirige_vers_la_connexion(client: TestClient) -> None:
    response = client.get("/", follow_redirects=False)
    assert (response.status_code, response.headers["location"]) == (303, "/login")


def test_identifiant_invalide_refuse(client: TestClient) -> None:
    response = client.post("/login", data={"user_id": "../etc"}, follow_redirects=False)
    assert response.status_code == 401
    assert DEMO_COOKIE not in response.headers.get("set-cookie", "")


def test_page_sans_brief_propose_de_le_generer(client: TestClient) -> None:
    page = _logged_in(client).get(f"/?date={DAY}").text
    assert "Générer le brief" in page


def test_brief_affiche_sections_score_raisons_et_sources(client: TestClient) -> None:
    page = _brief_page(_logged_in(client))
    for label in ("À traiter", "Réunions", "Retards"):
        assert label in page
    assert "Priorité 70/100" in page  # native_importance=high → +20 → score 70
    assert f'href="https://outlook.reseau-expertis.test/mail/id/{USER_A}-2"' in page


def test_script_d_un_mail_echappe_et_non_injecte(tmp_path: Path) -> None:
    write_day(tmp_path, USER_A, DAY, [make_item(USER_A, 1, title=XSS, snippet=XSS)])
    client = TestClient(create_app(item_store=DemoItemStore(tmp_path), auth_mode="demo"))
    page = _brief_page(_logged_in(client))
    assert "<script>" not in page
    assert "&lt;script&gt;alert(&#39;xss&#39;)&lt;/script&gt;" in page


def test_chaque_entree_affichee_a_un_lien_source(client: TestClient) -> None:
    page = _brief_page(_logged_in(client))
    entries = re.findall(r'<li class="entry">(.*?)</ul>\s*</li>', page, flags=re.DOTALL)
    assert entries
    assert all('href="https://' in entry and "Voir la source" in entry for entry in entries)


def _forgetful_page(root: Path, lost: str) -> str:
    """Brief affiché quand l'item `lost` a disparu du store (ou a changé de propriétaire)."""

    class Forgetful(DemoItemStore):
        def find(self, item_id: str) -> Item | None:
            return None if item_id == lost else super().find(item_id)

    client = TestClient(create_app(item_store=Forgetful(root), auth_mode="demo"))
    return _brief_page(_logged_in(client))


# Deux affaires : les mails 1 et 2 partagent fil et dossier (une entrée), le 3 est à part.
OTHER_CASE = {"thread_id": "conv:3", "title": "Expertise 2026-0999"}


def test_entree_sans_source_resoluble_masquee_et_signalee(tmp_path: Path) -> None:
    write_day(tmp_path, USER_A, DAY, [make_item(USER_A, 1), make_item(USER_A, 3, **OTHER_CASE)])
    page = _forgetful_page(tmp_path, f"mail:{USER_A}-1")
    assert "1 entrée(s) masquée(s)" in page
    assert f"{USER_A}-1" not in page
    assert f"{USER_A}-3" in page


def test_entree_masquee_si_un_item_de_son_affaire_est_introuvable(tmp_path: Path) -> None:
    # L2.1 : une entrée cite tous les items de son affaire ; il suffit qu'un manque.
    items = [make_item(USER_A, 1), make_item(USER_A, 2), make_item(USER_A, 3, **OTHER_CASE)]
    write_day(tmp_path, USER_A, DAY, items)
    page = _forgetful_page(tmp_path, f"mail:{USER_A}-2")
    assert "1 entrée(s) masquée(s)" in page
    assert f"{USER_A}-1" not in page and f"{USER_A}-2" not in page
    assert f"{USER_A}-3" in page


def test_warnings_du_brief_visibles(data_root: Path) -> None:
    def with_warning(items: Sequence[Item], user: str, day: date | str, **kw: object) -> Brief:
        data = generate_brief(items, user, day).model_dump(mode="json")
        data["warnings"] = ["source mail indisponible"]
        return Brief.model_validate(data)

    store = DemoItemStore(data_root)
    client = TestClient(create_app(item_store=store, generator=with_warning, auth_mode="demo"))
    assert "source mail indisponible" in _brief_page(_logged_in(client))


def test_jour_sans_collecte_message_lisible(client: TestClient) -> None:
    response = _logged_in(client).post("/generate", data={"date": "2026-01-01"})
    assert response.status_code == 404
    assert "aucune collecte pour ce jour" in response.text


def test_chaque_bouton_detail_ouvre_un_panneau(client: TestClient) -> None:
    page = _brief_page(_logged_in(client))
    targets = set(re.findall(r'data-open="(d-[a-z]+-\d+)"', page))
    panels = set(re.findall(r'<dialog class="drawer" id="(d-[a-z]+-\d+)"', page))
    assert targets and targets == panels


def test_l_essentiel_garde_7_elements_et_replie_les_autres(tmp_path: Path) -> None:
    items = [make_item(USER_A, n, thread_id=f"conv:{n}", title=f"Sujet {n}") for n in range(1, 10)]
    write_day(tmp_path, USER_A, DAY, items)

    def nine_entries(items: Sequence[Item], user: str, day: date | str, **kw: object) -> Brief:
        data = generate_brief(items, user, day).model_dump(mode="json")
        data["sections"] = [
            {
                "kind": "actions",
                "entries": [
                    {
                        "rank": n,
                        "priority_score": 100 - n,
                        "priority_reasons": [f"raison {n}"],
                        "text": f"Sujet {n}",
                        "source_item_ids": [f"mail:{USER_A}-{n}"],
                    }
                    for n in range(1, 10)
                ],
            }
        ]
        return Brief.model_validate(data)

    store = DemoItemStore(tmp_path)
    client = TestClient(create_app(item_store=store, generator=nine_entries, auth_mode="demo"))
    page = _brief_page(_logged_in(client))
    top, others = page.split('<details class="others">')
    assert top.count('<li class="entry">') == 7
    assert others.count('<li class="entry">') == 2
    assert "Priorité 8, " in others and "Priorité 9, " in others  # rang lu, à la suite du haut
    assert "Voir les 2 autres éléments du brief" in page


def test_jour_sans_collecte_ne_propose_pas_de_generer(client: TestClient) -> None:
    page = _logged_in(client).get("/?date=2026-01-01").text
    assert "Aucune donnée collectée" in page
    assert "Générer le brief" not in page


def test_un_utilisateur_ne_voit_pas_le_brief_d_un_autre(client: TestClient) -> None:
    _brief_page(_logged_in(client, USER_A))
    page = _logged_in(client, USER_B).get(f"/?date={DAY}").text
    assert "Générer le brief" in page
    assert f"{USER_A}-" not in page


def test_menu_outils_mene_aux_autres_interfaces(client: TestClient) -> None:
    for page in (client.get("/login").text, _logged_in(client).get(f"/?date={DAY}").text):
        links = re.findall(r'<details class="tools">.*?</details>', page, flags=re.DOTALL)[0]
        for path in ("/docs", "/redoc", "/openapi.json", "/me", "/health"):
            assert f'href="{path}"' in links
            assert client.get(path).status_code == 200


TITLE = "URGENT – poids lourd immobilisé – Volvo FH – SD-837-MC"


@pytest.mark.parametrize(
    "text",
    [
        f"Mail : {TITLE}",
        f"2 mails non lus : {TITLE}",
        f"Mail non lu « {TITLE} », reçu le 30/10 à 11:10",
        f"Réunion 09:00 : {TITLE}",
        f"Tâche « {TITLE} », échéance dépassée le 14/10",
        "Et 2 autres mails non lus",
    ],
)
def test_texte_qui_repete_le_titre(text: str) -> None:
    assert repeats_titles(text, [TITLE])


@pytest.mark.parametrize(
    "text",
    [
        "Le client demande un expert en urgence pour son tracteur.",
        f"Mail « {TITLE} » : le client propose un rendez-vous jeudi",
        f"Réunion « {TITLE} » le 15/10 à 09:00, annulée",
    ],
)
def test_texte_qui_apporte_une_information(text: str) -> None:
    assert not repeats_titles(text, [TITLE])


def _drawers(page: str) -> list[str]:
    return re.findall(r'<dialog class="drawer".*?</dialog>', page, flags=re.DOTALL)


def test_detail_sans_resume_ni_points_qui_repetent_le_titre(client: TestClient) -> None:
    drawer = _drawers(_brief_page(_logged_in(client)))[0]
    assert "Ce qu'il faut retenir" not in drawer and "Points relevés" not in drawer
    assert 'class="excerpt"' in drawer
    assert "Ouvrir le mail" in drawer
    assert "Élément lié (1)" in drawer  # les 2 mails de l'affaire : un sujet, un lié


def test_detail_garde_un_resume_qui_apporte_une_information(data_root: Path) -> None:
    def informative(items: Sequence[Item], user: str, day: date | str, **kw: object) -> Brief:
        data = generate_brief(items, user, day).model_dump(mode="json")
        data["sections"][0]["entries"][0]["text"] = "Le client attend la validation du devis."
        return Brief.model_validate(data)

    store = DemoItemStore(data_root)
    client = TestClient(create_app(item_store=store, generator=informative, auth_mode="demo"))
    drawer = _drawers(_brief_page(_logged_in(client)))[0]
    assert "Ce qu'il faut retenir" in drawer
    assert "Le client attend la validation du devis." in drawer


def test_detail_ne_rappelle_pas_le_manager_parmi_les_destinataires(tmp_path: Path) -> None:
    people = [
        {"name": "Julie Marchand", "email": "julie@horizon-sud.test", "role": "from"},
        {"name": "Camille Laurent", "email": "camille@expertis.test", "role": "to"},
        {"name": "Paul Girard", "email": "paul@expertis.test", "role": "cc"},
    ]
    write_day(tmp_path, USER_A, DAY, [make_item(USER_A, 1, participants=people)])
    client = TestClient(create_app(item_store=DemoItemStore(tmp_path), auth_mode="demo"))
    drawer = _drawers(_brief_page(_logged_in(client)))[0]
    assert "Mail de Julie Marchand" in drawer
    assert '<p class="drawer-people">Aussi à : Paul Girard</p>' in drawer


def _rail(page: str) -> str:
    return re.findall(r'<nav class="rail".*?</nav>', page, flags=re.DOTALL)[0]


def test_barre_laterale_mene_au_brief_du_jour_actif_seulement_aujourd_hui(
    client: TestClient,
) -> None:
    client = _logged_in(client)
    today, other = _rail(client.get("/").text), _rail(client.get("/?date=2026-01-01").text)
    assert 'href="/"' in today and 'aria-current="page"' in today
    assert 'href="/"' in other and 'aria-current="page"' not in other
    assert 'href="#' not in today  # plus de raccourcis vers des cartes de la même page


def test_historique_filtres_par_etat_du_brief(data_root: Path) -> None:
    """Page Historique (test_ui_history.py) : filtres Tous / Générés / Non générés."""
    for day in ("2026-08-31", "2026-09-01", "2026-09-15"):
        write_day(data_root, USER_A, day, [make_item(USER_A, 1)])
    client = _logged_in(
        TestClient(create_app(item_store=DemoItemStore(data_root), auth_mode="demo"))
    )
    client.post("/generate", data={"date": DAY})
    page = client.get(f"/historique?date={DAY}").text
    assert re.findall(r'data-filter="(\w+)"[^>]*>[^<]*<span>(\d+)</span>', page) == [
        ("all", "3"),
        ("done", "1"),
        ("not_generated", "2"),
    ]
    # Chaque ligne porte l'état que le script compare au filtre choisi.
    assert re.findall(r'data-section="(\w+)"', page) == ["done", "not_generated", "not_generated"]
    assert 'href="/"' in _rail(page)  # retour au brief du jour


def test_outils_techniques_caches_hors_mode_demo(data_root: Path) -> None:
    client = TestClient(create_app(item_store=DemoItemStore(data_root), auth_mode=""))
    assert 'class="tools"' not in client.get("/login").text


def test_deconnexion_efface_le_cookie(client: TestClient) -> None:
    client = _logged_in(client)
    client.post("/logout")
    assert client.get("/", follow_redirects=False).status_code == 303
