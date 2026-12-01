"""Accessibilité de l'interface (#75) : structure, ARIA, noms uniques, contrastes de app.css."""

import re
from pathlib import Path

import pytest
from alliance_api.main import create_app
from alliance_api.stores import DemoItemStore
from alliance_api.ui import STATIC_DIR
from fastapi.testclient import TestClient

from apps.api.tests.factories import DAY, USER_A, make_item, write_day

CSS = (STATIC_DIR / "app.css").read_text(encoding="utf-8")
AA_TEXT = 4.5  # WCAG AA, texte normal


@pytest.fixture
def page(tmp_path: Path) -> str:
    """Un brief de plusieurs entrées (fils de discussion distincts)."""
    items = [make_item(USER_A, n, thread_id=f"conv:{n}", title=f"Sujet {n}") for n in range(1, 5)]
    write_day(tmp_path, USER_A, DAY, items)
    client = TestClient(create_app(item_store=DemoItemStore(tmp_path), auth_mode="demo"))
    client.post("/login", data={"user_id": USER_A})
    response = client.post("/generate", data={"date": DAY})
    assert response.status_code == 200
    return response.text


def _text(html: str) -> str:
    """Nom accessible approché : le texte, balises retirées (texte sr-only compris)."""
    return " ".join(re.sub(r"<[^>]+>", " ", html).split())


def test_lien_d_evitement_vers_le_contenu(page: str) -> None:
    assert '<a class="skip" href="#contenu">' in page
    assert 'id="contenu"' in page


def test_filtres_exposent_leur_etat(page: str) -> None:
    filters = re.findall(r'<button type="button" class="filter"[^>]*>', page)
    assert filters and all('aria-pressed="' in f for f in filters)
    assert sum('aria-pressed="true"' in f for f in filters) == 1


def test_ce_qui_ouvre_un_panneau_l_annonce(page: str) -> None:
    openers = re.findall(r"<(?:button|a)\b[^>]*\bdata-open=[^>]*>", page)
    assert openers and all('aria-haspopup="dialog"' in o for o in openers)


def test_boutons_details_ont_des_noms_differents(page: str) -> None:
    names = [_text(b) for b in re.findall(r'class="entry-open"[^>]*>(.*?)</button>', page)]
    assert len(names) >= 2
    assert len(set(names)) == len(names)
    assert all(name.startswith("Détails : ") for name in names)


def test_chaque_panneau_a_un_titre_existant(page: str) -> None:
    labels = re.findall(r'<dialog class="drawer" id="[^"]+" aria-labelledby="([^"]+)"', page)
    assert labels
    assert all(f'id="{label}"' in page for label in labels)


def test_rang_sans_aria_label_ignore_et_niveau_dit_en_texte(page: str) -> None:
    ranks = re.findall(r'<span class="entry-rank[^"]*"[^>]*>', page)
    assert ranks and all("aria-label" not in r and 'aria-hidden="true"' in r for r in ranks)
    assert re.search(r'<span class="sr-only">Priorité \d+, (haute|moyenne|basse)\.</span>', page)


def test_rang_lu_est_le_rang_affiche(page: str) -> None:
    """Le lecteur d'écran dit le numéro de la pastille, masquée pour lui."""
    ranks = re.findall(
        r'<span class="entry-rank[^>]*>(\d+)</span>\s*<span class="sr-only">Priorité (\d+), ',
        page,
    )
    assert ranks == [(str(n), str(n)) for n in range(1, 5)]


def test_lien_source_visible_sur_mobile() -> None:
    mobile = CSS.split("@media (max-width: 820px)")[1].split("@media")[0]
    assert ".entry-links { display: none; }" not in mobile
    assert '"lead open links"' in mobile


# ---------- Contrastes (WCAG 2.1, formule de luminance relative) ----------


def _luminance(hex_color: str) -> float:
    def channel(c: int) -> float:
        c = c / 255
        return c / 12.92 if c <= 0.03928 else ((c + 0.055) / 1.055) ** 2.4

    r, g, b = (int(hex_color[i : i + 2], 16) for i in (1, 3, 5))
    return 0.2126 * channel(r) + 0.7152 * channel(g) + 0.0722 * channel(b)


def contrast(a: str, b: str) -> float:
    high, low = sorted((_luminance(a), _luminance(b)), reverse=True)
    return (high + 0.05) / (low + 0.05)


VARS = dict(re.findall(r"--([\w-]+):\s*(#[0-9a-fA-F]{6})\b", CSS.split("}")[0]))


def _rule(selector: str) -> str:
    match = re.search(re.escape(selector) + r"\s*\{([^}]*)\}", CSS)
    assert match, selector
    return match.group(1)


def _stops(selector: str) -> list[str]:
    gradient = re.search(r"gradient\(([^;]*)\)", _rule(selector))
    assert gradient, selector
    return re.findall(r"#[0-9a-fA-F]{6}\b", gradient.group(1))


def test_la_formule_de_contraste() -> None:
    assert contrast("#000000", "#ffffff") == pytest.approx(21)
    assert contrast("#777777", "#ffffff") == pytest.approx(4.48, abs=0.01)


@pytest.mark.parametrize(
    ("text", "background"),
    [
        ("ink", "surface"),
        ("ink", "raised"),
        ("ink", "night"),
        ("mist", "surface"),
        ("mist", "raised"),
        ("mist", "panel"),
        ("mint", "surface"),
        ("coral", "surface"),
        ("amber", "surface"),
    ],
)
def test_texte_lisible_sur_les_fonds(text: str, background: str) -> None:
    assert contrast(VARS[text], VARS[background]) >= AA_TEXT


@pytest.mark.parametrize(
    "selector",
    [".btn--primary", ".btn--primary:hover", ".entry:first-child .entry-rank"],
)
def test_texte_blanc_lisible_sur_tout_le_degrade(selector: str) -> None:
    stops = _stops(selector)
    assert len(stops) >= 2
    for stop in stops:
        assert contrast("#ffffff", stop) >= AA_TEXT, (selector, stop)


def test_filtre_actif_lisible() -> None:
    assert "color: #0f0d2a; background: var(--iris)" in _rule('.filter[aria-pressed="true"]')
    assert contrast("#0f0d2a", VARS["iris"]) >= AA_TEXT


def test_pied_de_page_et_aides_lisibles() -> None:
    for selector in (".footnote", ".hint"):
        color = re.search(r"(?<!-)color:\s*(#[0-9a-fA-F]{6})", _rule(selector))
        assert color, selector
        assert contrast(color.group(1), VARS["panel"]) >= AA_TEXT, selector


def test_page_de_connexion_bouton_principal(client: TestClient) -> None:
    page = client.get("/login").text
    assert 'class="btn btn--primary"' in page  # le bouton vérifié ci-dessus


def test_variables_de_couleur_lues() -> None:
    assert {"ink", "mist", "surface", "panel", "iris"} <= VARS.keys()
