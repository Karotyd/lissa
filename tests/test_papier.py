"""Masque papier et couleur papier (mode Lab) sur planches synthétiques."""

import cv2
import numpy as np
import pytest

from lissa.config import Reglages
from lissa.couleur import delta_e, lab_vers_srgb, srgb_vers_lab
from lissa.etapes.papier import estimer

R = Reglages()
H, W = 1300, 1000  # ~10 × 8 cm à 325 ppp


def _planche(papier_lab=(88.0, 3.0, 20.0), vignettage=0.0, bruit=0.008, graine=0):
    rng = np.random.default_rng(graine)
    p = lab_vers_srgb(np.array(papier_lab, np.float32))
    img = np.broadcast_to(p, (H, W, 3)).astype(np.float32).copy()
    if vignettage:
        yy, xx = np.mgrid[0:H, 0:W].astype(np.float32)
        r2 = ((yy - H / 2) / (H / 2)) ** 2 + ((xx - W / 2) / (W / 2)) ** 2
        img *= (1.0 - vignettage * r2 / 2)[..., None]
    encre = np.zeros((H, W), np.uint8)
    cv2.ellipse(encre, (500, 550), (250, 380), 15, 0, 360, 1, -1)  # grande illustration
    for i in range(6):  # ligne de texte : traits fins
        cv2.rectangle(encre, (300 + 40 * i, 1150), (300 + 40 * i + 6, 1190), 1, -1)
    cv2.circle(encre, (900, 1250), 4, 1, -1)  # numéro de page
    ink = np.array([0.25, 0.45, 0.2], np.float32)
    img[encre > 0] = ink
    img += rng.normal(0, bruit, img.shape).astype(np.float32)
    return np.clip(img, 0, 1), encre > 0, p


def _dilate(m, mm):
    k = int(round(R.mm_vers_px(mm))) * 2 + 1
    return cv2.dilate(m.astype(np.uint8), cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k, k))) > 0


def test_couleur_papier_exacte_sans_vignettage():
    img, _, p = _planche()
    pap = estimer(img, R)
    assert delta_e(pap.lab, srgb_vers_lab(p)) < 1.0
    assert np.allclose(pap.srgb, p, atol=0.01)
    assert np.allclose(lab_vers_srgb(np.array(pap.lab, np.float32)), pap.srgb, atol=1e-5)


@pytest.mark.parametrize("vignettage", [0.0, 0.10])
def test_masque_exclut_encre_et_couvre_le_papier(vignettage):
    img, encre, _ = _planche(vignettage=vignettage)
    pap = estimer(img, R)
    # Aucune encre, ni son voisinage immédiat (marge de 0,4 mm, moins 1 px de tolérance).
    assert not (pap.masque & _dilate(encre, R.papier_marge_encre_mm - 25.4 / R.ppp_reel)).any()
    # Papier loin des encres (> 1 mm) : presque entièrement reconnu, coins vignettés compris.
    loin = ~_dilate(encre, 1.0)
    assert pap.masque[loin].mean() > 0.97
    for coin in (pap.masque[:60, :60], pap.masque[-60:, -60:]):
        assert coin.mean() > 0.97
    assert 0.5 < pap.couverture < 0.9


def test_vignettage_couleur_papier_proche_du_centre():
    img, _, p = _planche(vignettage=0.10)
    pap = estimer(img, R)
    # Mode AVANT aplat (gardé pour trace dans NOM.json) : il tombe entre centre et coins.
    # La couleur papier retenue est celle du papier aplati, référence centre : tests/test_aplat.py.
    lab_c = srgb_vers_lab(p)
    assert abs(pap.lab[1] - lab_c[1]) < 1.5 and abs(pap.lab[2] - lab_c[2]) < 2.0
    assert lab_c[0] - 8 < pap.lab[0] <= lab_c[0] + 0.5


def test_canal_rouge_ecrete():
    # Papier crème soutenu dont le rouge sature (cas 0309 / 0331).
    img, _, _ = _planche(papier_lab=(93.0, 1.0, 27.0), bruit=0.01)
    assert (img[..., 0] >= 1.0).mean() > 0.3
    pap = estimer(img, R)
    assert pap.srgb[0] > 0.98
    assert pap.couverture > 0.5


def test_repli_si_aucun_papier():
    rng = np.random.default_rng(3)
    img = rng.random((400, 300, 3), dtype=np.float32)  # aucune zone uniforme
    pap = estimer(img, R)
    assert pap.couverture < 0.3
    assert pap.masque.any() and all(0 <= v <= 1 for v in pap.srgb)
