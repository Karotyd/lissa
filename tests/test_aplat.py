"""Mise à plat : papier uniforme, ramené à la teinte du centre (décision du 17/11)."""

import cv2
import numpy as np

from lissa.config import Reglages
from lissa.couleur import delta_e, lab_vers_srgb, srgb_vers_lab
from lissa.etapes.aplat import mettre_a_plat
from lissa.etapes.papier import estimer
from lissa.metriques import ecart_grille, grille_L

R = Reglages()
H, W = 1300, 1000  # ~10 × 8 cm à 325 ppp
PAPIER = (88.0, 3.0, 20.0)
ENCRE = np.array([0.25, 0.45, 0.2], np.float32)


def _vignettage(v):
    yy, xx = np.mgrid[0:H, 0:W].astype(np.float32)
    r2 = ((yy - H / 2) / (H / 2)) ** 2 + ((xx - W / 2) / (W / 2)) ** 2
    return 1.0 - v * r2 / 2  # 1 au centre, 1 - v aux coins


def _planche(eclairement=None, papier_lab=PAPIER, bruit=0.008, illustration=((500, 550), (250, 380)), graine=0,
             papier_rgb=None):
    """Papier + encre (réflectances), multipliés par un éclairement, puis bruit.

    `papier_rgb` permet un papier hors gamut (canal > 1), écrêté par le « scanner ».
    """
    rng = np.random.default_rng(graine)
    p = np.asarray(papier_rgb, np.float32) if papier_rgb is not None else lab_vers_srgb(np.array(papier_lab, np.float32))
    img = np.broadcast_to(p, (H, W, 3)).astype(np.float32).copy()
    encre = np.zeros((H, W), np.uint8)
    centre, axes = illustration
    cv2.ellipse(encre, centre, axes, 15, 0, 360, 1, -1)
    for i in range(6):  # ligne de texte
        cv2.rectangle(encre, (300 + 40 * i, 1150), (300 + 40 * i + 6, 1190), 1, -1)
    img[encre > 0] = ENCRE
    verite = img.copy()  # planche sans éclairement ni bruit
    if eclairement is not None:
        img *= eclairement[..., None]
    img += rng.normal(0, bruit, img.shape).astype(np.float32)
    return np.clip(img, 0, 1), encre > 0, p, verite


def _aplat(img):
    pap = estimer(img, R)
    return pap, mettre_a_plat(img, pap.masque, R)


def _eclairement_zone(ecl, masque, frac):
    """Éclairement réel médian du papier de la zone centrale utilisée comme référence."""
    y0, y1 = int(H * (1 - frac) / 2), int(np.ceil(H * (1 + frac) / 2))
    x0, x1 = int(W * (1 - frac) / 2), int(np.ceil(W * (1 + frac) / 2))
    return float(np.median(ecl[y0:y1, x0:x1][masque[y0:y1, x0:x1]]))


def test_sans_vignettage_papier_inchange():
    img, _, p, _ = _planche()
    pap, apl = _aplat(img)
    assert delta_e(apl.lab, srgb_vers_lab(p)) < 0.7
    assert np.allclose(apl.reference, p, atol=0.01)
    # Sur le papier, la division ne change quasiment rien.
    assert np.abs(apl.plat - img)[pap.masque].mean() < 0.003


def test_vignettage_papier_ramene_a_la_teinte_du_centre():
    ecl = _vignettage(0.10)
    img, _, p, _ = _planche(ecl)
    pap, apl = _aplat(img)
    # Référence = papier réel de la zone centrale (et non le mode avant aplat, tiré vers les coins).
    k = _eclairement_zone(ecl, pap.masque, apl.zone_centre)
    attendu = srgb_vers_lab(p * k)
    assert delta_e(apl.lab, attendu) < 0.7
    assert apl.lab[0] > pap.lab[0] + 1.5  # nettement plus clair que le mode avant aplat
    # Le papier aplati est uniforme : coins et centre au même L.
    L = srgb_vers_lab(apl.plat)[..., 0]
    assert ecart_grille(grille_L(L, pap.masque)) < 0.8
    for coin in ((slice(0, 80), slice(0, 80)), (slice(-80, None), slice(-80, None)),
                 (slice(0, 80), slice(-80, None)), (slice(-80, None), slice(0, 80))):
        m = pap.masque[coin]
        assert abs(np.median(L[coin][m]) - apl.lab[0]) < 0.8


def test_gradient_asymetrique_reference_au_centre():
    # Éclairement linéaire de 0,80 (gauche) à 1,00 (droite) : ≈ 0,90 au centre.
    ecl = np.broadcast_to(np.linspace(0.80, 1.00, W, dtype=np.float32), (H, W))
    img, _, p, _ = _planche(ecl)
    pap, apl = _aplat(img)
    k = _eclairement_zone(ecl, pap.masque, apl.zone_centre)
    assert 0.87 < k < 0.93
    assert delta_e(apl.lab, srgb_vers_lab(p * k)) < 0.7
    # Bords gauche et droit au même L : pas de liseré.
    L = srgb_vers_lab(apl.plat)[..., 0]
    g, d = (slice(100, -100), slice(0, 30)), (slice(100, -100), slice(-30, None))
    assert abs(np.median(L[g][pap.masque[g]]) - np.median(L[d][pap.masque[d]])) < 0.6


def test_encre_restauree_sous_le_vignettage():
    ecl = _vignettage(0.10)
    img, encre, p, verite = _planche(ecl)
    _, apl = _aplat(img)
    # L'encre (ici au centre, éclairement ≈ 1) garde sa couleur ; l'encre du texte, plus
    # bas et assombrie, est ramenée vers sa valeur sans vignettage.
    coeur = cv2.erode(encre.astype(np.uint8), np.ones((15, 15), np.uint8)) > 0
    lab_plat = srgb_vers_lab(apl.plat[coeur].mean(0))
    assert delta_e(lab_plat, srgb_vers_lab(ENCRE)) < 1.5
    texte = np.zeros_like(encre)
    texte[1150:1191, 300:500] = True
    texte &= encre
    err_avant = np.abs(img[texte].mean(0) - verite[texte].mean(0)).max()
    err_apres = np.abs(apl.plat[texte].mean(0) - verite[texte].mean(0)).max()
    assert err_apres < err_avant / 2


def test_centre_occupe_zone_elargie():
    # Grande illustration couvrant tout le centre : la zone de référence s'élargit.
    img, _, p, _ = _planche(_vignettage(0.10), illustration=((500, 650), (420, 560)))
    pap, apl = _aplat(img)
    h, w = pap.masque.shape
    c = pap.masque[int(h * 0.35):int(h * 0.65), int(w * 0.35):int(w * 0.65)]
    assert c.mean() < R.aplat_centre_part_min
    assert apl.zone_centre > R.aplat_zone_centre
    k = _eclairement_zone(_vignettage(0.10), pap.masque, apl.zone_centre)
    assert delta_e(apl.lab, srgb_vers_lab(p * k)) < 0.7


def test_canal_rouge_ecrete():
    # Papier dont le rouge sature au centre mais pas aux coins (cas 0309 / 0331), vignetté.
    img, _, _, _ = _planche(_vignettage(0.08), papier_lab=(93.0, 1.0, 27.0), bruit=0.01)
    assert (img[..., 0] >= 1.0).mean() > 0.01
    pap, apl = _aplat(img)
    assert apl.srgb[0] > 0.98
    # Aux coins, le rouge est remonté au niveau du centre (pas de coin plus vert ou plus terne).
    for coin in ((slice(0, 80), slice(0, 80)), (slice(-80, None), slice(-80, None))):
        m = pap.masque[coin]
        assert np.median(apl.plat[coin][m][:, 0]) > 0.98
    L = srgb_vers_lab(apl.plat)[..., 0]
    assert ecart_grille(grille_L(L, pap.masque)) < 0.8


def test_creme_sans_ecretage_egale_papier():
    img, _, _, _ = _planche(_vignettage(0.10))
    _, apl = _aplat(img)
    assert apl.canaux_ecretes == []
    assert np.allclose(apl.creme_srgb, apl.srgb)


def test_creme_reconstruit_le_rouge_ecrete():
    # Vrai papier : R = 1,08 (hors de portée du scanner), écrêté au centre, pas aux coins.
    vrai = np.array([1.08, 0.94, 0.74], np.float32)
    img, _, _, _ = _planche(_vignettage(0.16), papier_rgb=vrai, bruit=0.008)
    h, w = img.shape[:2]
    assert (img[h // 2 - 100:h // 2 + 100, :100, 0] >= 1).mean() > 0.5
    pap, apl = _aplat(img)
    assert apl.canaux_ecretes == ["R"]
    # Cible du Couleur-vers-alpha : le papier tel qu'il est dans l'image (rouge écrêté).
    assert apl.srgb[0] > 0.98
    # Crème : teinte du vrai papier (rapports entre canaux), ramenée dans le gamut.
    c = np.asarray(apl.creme_srgb)
    assert c.max() <= 1.0 and c[0] > 0.99
    assert abs(c[0] / c[1] - vrai[0] / vrai[1]) < 0.02
    assert abs(c[1] / c[2] - vrai[1] / vrai[2]) < 0.02
    # Sans correction, la teinte serait plus verte : a* nettement plus bas.
    assert apl.creme_lab[1] > apl.lab[1] + 2
