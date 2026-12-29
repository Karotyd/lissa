"""Étape 8 : preview (planche-contact, zooms 1:1, carte des écarts, métriques, CLI)."""

import json

import numpy as np
import pytest
from PIL import Image
from typer.testing import CliRunner

from lissa import preview as pv
from lissa.cli import app
from lissa.config import Reglages
from lissa.io import Master, ecrire_master

PAPIER = [0.94, 0.87, 0.72]
CREME = [0.95, 0.85, 0.70]


def _master(nom="planche_0042", h=300, w=200):
    rgb = np.empty((h, w, 3), np.float32)
    rgb[:] = PAPIER
    alpha = np.zeros((h, w), np.float32)
    alpha[100:200, 50:150] = 1.0
    rgb[100:200, 50:150] = (0.2, 0.4, 0.1)
    alpha[20, 20] = 0.3  # point pâle isolé
    rgb[20, 20] = (0.5, 0.4, 0.3)
    meta = {"nom": nom, "version": "0.1.0", "page": 42, "ppp_reel": 325.0, "geometrie": {},
            "reglages": Reglages().vers_dict(),
            "papier": {"srgb": PAPIER, "hex": "#F0DEB8",
                       "creme": {"srgb": CREME, "hex": "#F2D9B2"}},
            "stats": {"taches_supprimees": 3, "taches_par_dm2": 12.0, "couverture_papier": 0.7,
                      "aplat_ecart_grille_L_avant": 8.0, "aplat_ecart_grille_L_apres": 0.8},
            "avertissements": []}
    return Master(rgb=rgb, alpha=alpha, meta=meta)


def test_carte_ecarts_pixel_isole_visible():
    m = _master()
    compo = pv.composition(m, "blanc")
    carte = np.asarray(pv.carte_ecarts(compo, (1, 1, 1), 30))  # réduction ×10
    assert carte.shape[0] == 30
    assert carte[2, 2].max() < 128  # le point pâle (20, 20) survit à la réduction
    assert carte[25:, :].min() == 255  # fond exact : blanc pur
    vide = np.ones((300, 200, 3), np.float32)
    assert np.asarray(pv.carte_ecarts(vide, (1, 1, 1), 30)).min() == 255


def test_ligne_planche_colonnes():
    m = _master()
    src = np.full((300, 200, 3), 0.8, np.float32)
    ctrls = pv.controles(m, ["blanc", "creme"])
    avec = pv.ligne_planche(m, src, ["blanc", "creme"], ctrls)
    sans = pv.ligne_planche(m, None, ["blanc", "creme"], ctrls)
    v = round(200 * pv.HAUTEUR_VIGNETTE / 300)
    assert avec.width - sans.width == v + 16  # une colonne « source » de plus
    assert sans.width == 4 * 16 + 3 * v  # blanc, crème, écarts


def test_controles_fond_exact():
    m = _master()
    c = pv.controles(m, ["blanc", "creme"])
    assert c["blanc"]["fond_exact_strict"] == 1.0 and c["creme"]["fond_exact_strict"] == 1.0
    assert c["creme"]["couleur"] == "#F2D9B2"  # fond crème = papier.creme, pas la cible


def test_zooms_1_1(tmp_path):
    m = _master()
    zones = [{"nom": "figure", "boite": [0.2, 0.3, 0.8, 0.7]}]
    (p,) = pv.zooms(m, None, ["blanc"], zones, tmp_path)
    im = Image.open(p)
    # 2 panneaux (blanc, alpha) de 120 × 120 px, sans réduction.
    assert im.width == 2 * 120 + 3 * 8
    assert im.height == 120 + 58 + 8


def test_police_repli_ascii(monkeypatch):
    monkeypatch.setattr(pv, "POLICES", ("police_absente.ttf",))
    pv._police.cache_clear()
    try:
        _, unicode = pv._police(16)
        assert not unicode
        pv.ligne_planche(_master(), None, ["blanc"], pv.controles(_master(), ["blanc"]))
    finally:
        pv._police.cache_clear()


@pytest.fixture
def dossiers(tmp_path):
    masters = tmp_path / "masters"
    ecrire_master(masters, _master())
    src = tmp_path / "src"
    src.mkdir()
    Image.fromarray(np.full((300, 200, 3), 200, np.uint8)).save(src / "planche_0042.png")
    zones = tmp_path / "zones.yaml"
    zones.write_text('"0042":\n  - nom: figure\n    boite: [0.2, 0.3, 0.8, 0.7]\n', encoding="utf-8")
    return tmp_path, masters, src, zones


def test_cli_preview(dossiers):
    tmp, masters, src, zones = dossiers
    out = tmp / "previews"
    r = CliRunner().invoke(app, ["preview", str(masters), "--source", str(src), "--fond", "blanc,creme",
                                 "-o", str(out), "--zones", str(zones)])
    assert r.exit_code == 0, r.output
    assert (out / "planche-contact_blanc-creme.png").is_file()
    assert (out / "zones" / "planche_0042__figure.png").is_file()
    met = json.loads((out / "metriques.json").read_text(encoding="utf-8"))["planche_0042"]
    assert met["controles"]["blanc"]["fond_exact_strict"] == 1.0
    assert met["controles"]["creme"]["couleur"] == "#F2D9B2"
    assert "source introuvable" not in met["avertissements"]


def test_cli_preview_sans_source(dossiers):
    tmp, masters, _, _ = dossiers
    out = tmp / "previews"
    r = CliRunner().invoke(app, ["preview", str(masters), "-o", str(out), "--zones", str(tmp / "absent.yaml")])
    assert r.exit_code == 0, r.output
    met = json.loads((out / "metriques.json").read_text(encoding="utf-8"))["planche_0042"]
    assert "source introuvable" in met["avertissements"]
    assert not (out / "zones").exists()


def test_cli_preview_fond_invalide(dossiers):
    _, masters, _, _ = dossiers
    r = CliRunner().invoke(app, ["preview", str(masters), "--fond", "rouge"])
    assert r.exit_code != 0


# --- Étape 14 : agrandissement A3 dans la planche-contact ---------------------------

def test_mise_en_page_a3():
    petit = pv.mise_en_page_a3(_master(h=300, w=200), Reglages())
    assert petit.format == "A3" and petit.avertissement and "A3" in petit.avertissement
    grand = pv.mise_en_page_a3(_master(h=3000, w=2000), Reglages())
    assert grand.avertissement is None and grand.agrandissement < 1.5


def test_cli_preview_agrandissement_a3(dossiers):
    tmp, masters, src, zones = dossiers
    out = tmp / "previews"
    r = CliRunner().invoke(app, ["preview", str(masters), "--source", str(src), "-o", str(out),
                                 "--zones", str(zones), "--reglages", str(tmp / "reglages")])
    assert r.exit_code == 0, r.output
    met = json.loads((out / "metriques.json").read_text(encoding="utf-8"))["planche_0042"]
    assert met["a3"]["agrandissement"] > 1.5
    assert any("agrandissement" in a and "A3" in a for a in met["avertissements"])
