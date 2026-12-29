import pytest

from lissa.config import Reglages
from lissa.mise_en_page import ErreurMiseEnPage, mettre_en_page

R = Reglages()
# Taille typique d'un échantillon (0259) à 325 ppp.
W, H = 2947, 3991


@pytest.mark.parametrize(
    "fmt,attendu",
    [("A5", (1748, 2480)), ("A4", (2480, 3508)), ("A3", (3508, 4961))],
)
def test_taille_pages(fmt, attendu):
    assert mettre_en_page(W, H, fmt, R).page_px == attendu


@pytest.mark.parametrize("fmt", ["a5", "A4", " a3 "])
@pytest.mark.parametrize("dims", [(W, H), (2000, 4000), (3000, 3100)])
def test_marges_et_centrage(fmt, dims):
    mp = mettre_en_page(*dims, fmt, R)
    mg = mp.marges_px
    assert min(mg.values()) >= mp.marge_px
    assert mp.marge_px == round(0.12 * min(mp.page_px))
    assert abs(mg["gauche"] - mg["droite"]) <= 1  # centré en largeur
    assert mg["bas"] >= mg["haut"]
    # La planche touche la zone utile sur au moins une dimension.
    assert min(mg["gauche"], mg["haut"]) == mp.marge_px
    # Proportions conservées (à l'arrondi près).
    iw, ih = mp.image_px
    assert abs(iw / ih - dims[0] / dims[1]) < 2 / ih


def test_centrage_optique_reste_vertical():
    # Planche limitée en largeur : du reste vertical, 45 % en haut, 55 % en bas.
    mp = mettre_en_page(W, H, "A4", R)
    mg = mp.marges_px
    reste = mg["haut"] + mg["bas"] - 2 * mp.marge_px
    assert reste > 100
    assert mg["bas"] > mg["haut"]
    assert abs((mg["haut"] - mp.marge_px) - 0.45 * reste) <= 1


def test_centrage_optique_reglable():
    mp = mettre_en_page(W, H, "A4", Reglages(centrage_optique=0.5))
    mg = mp.marges_px
    assert abs(mg["haut"] - mg["bas"]) <= 1


def test_bascule_paysage():
    mp = mettre_en_page(4000, 3000, "A4", R)
    assert mp.orientation == "paysage"
    assert mp.page_px == (3508, 2480)
    assert mettre_en_page(3000, 3000, "A4", R).orientation == "portrait"


def test_echelle_et_agrandissement():
    mp = mettre_en_page(W, H, "A3", R)
    assert mp.agrandissement == pytest.approx(mp.echelle * 300 / 325)
    assert mp.avertissement is None
    # Taille imprimée = taille réelle × échelle.
    largeur_mm = mp.image_px[0] / 300 * 25.4
    assert largeur_mm == pytest.approx(W / 325 * 25.4 * mp.echelle, abs=0.1)


def test_petit_master_avertit():
    mp = mettre_en_page(1000, 1400, "A3", R)
    assert mp.agrandissement > 1.5
    assert mp.avertissement and "agrandissement" in mp.avertissement
    assert mettre_en_page(1000, 1400, "A3", Reglages(agrandissement_max=4)).avertissement is None


def test_ppp_reel_du_master_prioritaire():
    a = mettre_en_page(W, H, "A4", R, ppp_reel=600)
    b = mettre_en_page(W, H, "A4", R)
    assert a.agrandissement == b.agrandissement  # en px, ne dépend pas du ppp
    assert a.echelle == pytest.approx(b.echelle * 600 / 325)


@pytest.mark.parametrize(
    "args",
    [(W, H, "A2", R), (0, H, "A4", R), (W, H, "A4", Reglages(marge=0.5)), (W, H, "A4", Reglages(centrage_optique=1.2))],
)
def test_erreurs(args):
    with pytest.raises(ErreurMiseEnPage):
        mettre_en_page(*args)
