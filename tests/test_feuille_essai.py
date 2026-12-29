"""Étape 14c : feuille d'essai A4 des tons (`scripts/feuille_essai.py`), sur des masters synthétiques."""

import importlib.util
import json
import sys
from pathlib import Path

import numpy as np
import pikepdf
import pytest
import tifffile

from lissa.config import Reglages
from lissa.couleur import rgb_vers_hex
from lissa.export import chemin_export, ecrire_tiff, rendre_page
from lissa.io import Master, ecrire_master, lire_master

_chemin = Path(__file__).resolve().parent.parent / "scripts" / "feuille_essai.py"
_spec = importlib.util.spec_from_file_location("feuille_essai", _chemin)
fe = importlib.util.module_from_spec(_spec)
sys.modules["feuille_essai"] = fe  # requis par @dataclass
_spec.loader.exec_module(fe)

PAPIER = (0.93, 0.87, 0.71)
A4_PX = (3508, 2480)


def _master(nom, w=1600, h=2000, graine=0):
    """Encre (dégradé de gris et lavis pâle) partout, papier transparent par bandes."""
    rng = np.random.default_rng(graine)
    rgb = rng.random((h, w, 3), dtype=np.float32)
    alpha = rng.random((h, w), dtype=np.float32)
    alpha[:, ::7] = 0.0
    alpha[::5] = 0.0
    meta = {"nom": nom, "ppp_reel": 325.0,
            "papier": {"srgb": list(PAPIER), "hex": rgb_vers_hex(PAPIER), "creme": {"srgb": [1.0, 0.84, 0.66]}}}
    return Master(rgb=rgb, alpha=alpha, meta=meta)


def test_variantes_par_defaut_et_etiquettes():
    v = [fe.Variante(e, n) for e, n in fe.VARIANTES_DEFAUT]
    assert [x.etiquette for x in v] == [
        "neutre (tirage 1)", "éclaircie 0,26", "éclaircie 0,4", "noir 0,1 %",
        "éclaircie 0,26 + noir 0,1 %", "éclaircie 0,4 + noir 0,1 %"]


@pytest.mark.parametrize("texte, attendu", [("neutre", (0.0, None)), ("eclaircir=0.26", (0.26, None)),
                                            ("e=0.4,noir=0.1", (0.4, 0.1)), ("point_noir=0.5", (0.0, 0.5))])
def test_lire_variante(texte, attendu):
    v = fe.lire_variante(texte)
    assert (v.eclaircir, v.point_noir) == attendu


@pytest.mark.parametrize("texte", ["eclaircir=0.5", "noir=60", "gamma=1.1"])
def test_lire_variante_refuse(texte):
    with pytest.raises(ValueError):
        fe.lire_variante(texte)


def test_cases_hauteur_des_zones_ou_prorata():
    col, w, hs = fe.cases(6, [828, 325])
    assert col == 3 and w > 600 and hs == [828, 325]  # tient sur la page : aucune coupe
    col, w, hs = fe.cases(6, [2000, 1000])
    assert hs[0] < 2000 and hs[0] == pytest.approx(2 * hs[1], abs=2)
    with pytest.raises(ValueError):
        fe.cases(60, [800, 800])


def test_rect_zone_recadre_sur_l_encre():
    alpha = np.zeros((1000, 1000), np.float32)
    alpha[800:900, 100:200] = 1.0  # encre en bas de la zone
    x, y, w, h = fe.rect_zone((0.0, 0.0, 1.0, 1.0), (1000, 1000), 1000, 300, alpha)
    assert (w, h) == (1000, 300) and y <= 800 and y + h >= 900
    # Sans dépassement : la zone entière.
    assert fe.rect_zone((0.1, 0.2, 0.3, 0.4), (1000, 1000), 500, 500, alpha) == (100, 200, 200, 200)


def _preparer(tmp_path):
    masters = tmp_path / "masters"
    for i, nom in enumerate(("x_0403", "x_0331")):
        ecrire_master(masters, _master(nom, graine=i))
    exports = tmp_path / "exports"
    r = Reglages()
    for nom in ("x_0403", "x_0331"):
        m = lire_master(masters / f"{nom}.tif")  # relu en 16 bits, comme le script
        ecrire_tiff(chemin_export(exports, nom, "A4", "blanc", "tif"), rendre_page(m, "A4", "blanc", r), 300)
    return masters, exports


def test_feuille_bout_en_bout(tmp_path):
    masters, exports = _preparer(tmp_path)
    sortie = tmp_path / "essais"
    code = fe.main(["--masters", str(masters), "--exports", str(exports), "--reglages", str(tmp_path / "rien"),
                    "-o", str(sortie)])
    assert code == 0
    page = tifffile.imread(sortie / "essai_tons_A4_blanc.tif")
    assert page.shape[:2] == A4_PX
    with pikepdf.open(sortie / "essai_tons_A4_blanc.pdf") as pdf:
        assert len(pdf.pages) == 1
        assert [float(v) for v in pdf.pages[0].MediaBox][2:] == pytest.approx([595.28, 841.89], abs=0.05)
    res = json.loads((sortie / "essai_tons_A4_blanc.json").read_text(encoding="utf-8"))
    assert len(res["variantes"]) == 6 and len(res["blocs"]) == 2
    c = res["controles"]
    assert c == {"page_a4_px": True, "fond_exact_hors_vignettes": True,
                 "0403_neutre_identique_export_A4": True, "0331_neutre_identique_export_A4": True}


def test_feuille_variantes_differentes_et_neutre_detecte(tmp_path):
    masters, exports = _preparer(tmp_path)
    m = _master("x_0403")
    zone = next(z for z in fe.charger_zones(None)["0403"] if z["nom"] == "fig3_WM_81")
    vs = [fe.Variante(), fe.Variante(0.26), fe.Variante(0.0, 0.1)]
    b = fe.rendre_bloc(m, "x_0403", zone, "blanc", vs, None, 700, 400)
    assert not np.array_equal(b.vignettes[0].image, b.vignettes[1].image)
    assert not np.array_equal(b.vignettes[0].image, b.vignettes[2].image)
    assert b.vignettes[1].image.mean() > b.vignettes[0].image.mean()  # éclaircie
    # Export A4 altéré : le contrôle du neutre échoue.
    tif = chemin_export(exports, "x_0403", "A4", "blanc", "tif")
    a = tifffile.imread(tif)
    x, y, w, h = b.vignettes[0].rect_page
    a[y + h // 2, x + w // 2] ^= 1
    tifffile.imwrite(tif, a)
    c = fe.controler(np.full((*A4_PX, 3), 255, np.uint8), (255, 255, 255), [], [], [b], "blanc", exports)
    assert c["0403_neutre_identique_export_A4"] is False and c["fond_exact_hors_vignettes"] is True


def test_zone_inconnue(tmp_path):
    masters, exports = _preparer(tmp_path)
    assert fe.main(["--masters", str(masters), "--zone", "0403:inexistante", "-o", str(tmp_path / "e")]) == 2
