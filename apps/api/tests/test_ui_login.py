"""Page de connexion (L3.4, étape D) : bouton du fournisseur d'identité en mode oidc,
formulaire de démonstration en mode demo, refus du fournisseur affichés lisiblement."""

from pathlib import Path

import pytest
from alliance_api.main import create_app
from alliance_api.oidc import OidcConfig
from alliance_api.stores import DemoItemStore
from fastapi.testclient import TestClient

from apps.api.tests.test_oidc import FakeProvider, make_oidc


def _client(root: Path, mode: str, **config: str) -> TestClient:
    oidc = make_oidc(FakeProvider(), **config) if mode == "oidc" else None
    app = create_app(item_store=DemoItemStore(root), oidc_login=oidc, auth_mode=mode)
    return TestClient(app)


def test_mode_oidc_bouton_microsoft_sans_formulaire_de_demo(data_root: Path) -> None:
    page = _client(data_root, "oidc").get("/login").text
    assert '<a class="btn btn--primary btn--lg" href="/auth/login">' in page
    assert "Se connecter avec Microsoft" in page
    assert 'name="user_id"' not in page


def test_nom_du_fournisseur_configurable(data_root: Path) -> None:
    page = _client(data_root, "oidc", label="Okta").get("/login").text
    assert "Se connecter avec Okta" in page


def test_oidc_label_lu_dans_l_environnement(monkeypatch: pytest.MonkeyPatch) -> None:
    for name, value in {
        "OIDC_ISSUER": "https://login.example/v2.0",
        "OIDC_CLIENT_ID": "client",
        "OIDC_REDIRECT_URI": "http://localhost:8000/auth/callback",
        "USERS_FILE": "users.toml",
    }.items():
        monkeypatch.setenv(name, value)
    assert OidcConfig.from_env().label == "Microsoft"
    monkeypatch.setenv("OIDC_LABEL", "Keycloak")
    assert OidcConfig.from_env().label == "Keycloak"


def test_mode_demo_formulaire_sans_bouton(data_root: Path) -> None:
    page = _client(data_root, "demo").get("/login").text
    assert 'name="user_id"' in page
    assert "/auth/login" not in page


@pytest.mark.parametrize(
    ("code", "message"),
    [
        ("unknown_account", "Ce compte n&#39;a pas accès à Alliance Briefing."),
        ("login_failed", "La connexion a échoué. Réessayez"),
        ("<script>", "La connexion a échoué. Réessayez"),  # code inconnu : message générique
    ],
)
def test_refus_du_fournisseur_lisible(data_root: Path, code: str, message: str) -> None:
    page = _client(data_root, "oidc").get("/login", params={"error": code}).text
    assert message in page
    assert code not in page or code == "login_failed"


def test_mode_non_configure_le_dit(data_root: Path) -> None:
    page = _client(data_root, "").get("/login").text
    assert "La connexion n'est pas configurée sur ce serveur" in page
    assert 'name="user_id"' not in page


def test_identifiant_de_demo_refuse_reste_sur_le_formulaire(data_root: Path) -> None:
    response = _client(data_root, "demo").post("/login", data={"user_id": "../etc"})
    assert response.status_code == 401
    assert "Identifiant refusé" in response.text
    assert 'name="user_id"' in response.text
