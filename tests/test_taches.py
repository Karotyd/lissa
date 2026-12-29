"""Taches (étape 6) : cas synthétiques. 325 ppp : 1 mm ≈ 12,8 px."""

import cv2
import numpy as np

from lissa.config import Reglages
from lissa.etapes import taches


def _vide(h=400, w=400):
    return np.zeros((h, w), np.float32)


def _point(a, x, y, rayon=1, val=0.6):
    cv2.circle(a, (x, y), rayon, float(val), -1)


def _figure(a):
    """Grande encre (illustration) : rectangle de 6 × 6 mm."""
    a[100:180, 100:180] = 0.9


def test_point_isole_supprime():
    a = _vide(); _figure(a)
    _point(a, 320, 320)
    res = taches.detecter(a, Reglages())
    assert len(res.centres) == 1
    _, a2 = taches.supprimer(np.zeros(a.shape + (3,), np.float32), a, res, Reglages())
    assert a2[315:326, 315:326].max() == 0
    assert np.all(a2[100:180, 100:180] == 0.9)


def test_point_pale_supprime():
    # Points pâles (alpha < 0,12) laissés par l'étape 5 : candidats aussi.
    a = _vide(); _figure(a)
    _point(a, 320, 320, val=0.05)
    assert len(taches.detecter(a, Reglages()).centres) == 1


def test_ponctuation_pres_du_texte_preservee():
    # « 81. » : point à 0,3 mm du chiffre.
    a = _vide()
    a[200:230, 200:212] = 0.8  # « 1 » (30 × 12 px ≈ 2,2 mm²)
    _point(a, 216, 228, rayon=1)
    res = taches.detecter(a, Reglages())
    assert res.centres == []
    assert not res.masque.any()


def test_tampon():
    r = Reglages()
    a = _vide(); _figure(a)
    _point(a, 180 + int(r.mm_vers_px(1.0)), 140)  # à 1 mm : protégé
    _point(a, 180 + int(r.mm_vers_px(2.5)), 140)  # à 2,5 mm : supprimé
    res = taches.detecter(a, r)
    assert [c[0] for c in res.centres] == [180 + int(r.mm_vers_px(2.5))]


def test_motif_serre_protege_petit_groupe_supprime():
    a = _vide(600, 600); _figure(a)
    # Pointillé détaché : 12 points espacés de 0,5 mm, loin de toute encre.
    for i in range(12):
        _point(a, 300 + 6 * (i % 4), 400 + 6 * (i // 4), rayon=1)
    # Amas de 3 rousseurs.
    for dx in (0, 8, 16):
        _point(a, 500 + dx, 200)
    res = taches.detecter(a, Reglages())
    xs = sorted(c[0] for c in res.centres)
    assert xs == [500, 508, 516]
    assert not res.masque[395:420, 295:325].any()


def test_grande_composante_preservee():
    a = _vide(); _figure(a)
    _point(a, 320, 320, rayon=7)  # ≈ 154 px ≈ 0,9 mm² > 0,5 mm²
    assert taches.detecter(a, Reglages()).centres == []


def test_masque_ne_touche_jamais_l_encre():
    rng = np.random.default_rng(0)
    a = _vide(); _figure(a)
    for x, y in rng.integers(0, 400, (200, 2)):
        _point(a, int(x), int(y), rayon=int(rng.integers(0, 3)))
    figure = np.zeros(a.shape, bool); figure[100:180, 100:180] = True
    res = taches.detecter(a, Reglages())
    assert not (res.masque & figure).any()


def test_secours_inpaint():
    a = _vide(); _figure(a)
    _point(a, 320, 320)
    encre = np.full(a.shape + (3,), 0.5, np.float32)
    r = Reglages(taches_inpaint=True)
    res = taches.detecter(a, r)
    e2, a2 = taches.supprimer(encre, a, res, r)
    assert a2[320, 320] == 0 and e2.shape == encre.shape


def test_densite_dm2():
    # 1 dm² = 100 mm × 100 mm ; à 254 ppp, 1 000 × 1 000 px.
    assert abs(taches.densite_dm2(50, (1000, 1000), 254.0) - 50.0) < 1e-6
    assert abs(taches.densite_dm2(50, (2000, 1000), 254.0) - 25.0) < 1e-6


def test_seuil_alerte_au_dessus_des_echantillons():
    assert Reglages().taches_alerte_dm2 > 708  # max des 5 échantillons (0259)
