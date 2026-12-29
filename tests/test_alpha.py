"""Couleur vers alpha (étape 5) : cas synthétiques."""

import cv2
import numpy as np

from lissa.config import Reglages
from lissa.couleur import hex_vers_rgb, rgb_vers_hex
from lissa.etapes.alpha import couleur_vers_alpha, distance
from lissa.fond import composer
from lissa.io import Master

PAPIER = hex_vers_rgb("#F0E0B0")  # exact en 8 bits : composer(..., "#F0E0B0") = papier cible


def _grain(h, w, ecart, graine=0):
    """Grain spatialement corrélé (~1 px), comme le papier aplati des JP2."""
    rng = np.random.default_rng(graine)
    n = rng.normal(0, 1, (h, w, 3)).astype(np.float32)
    n = cv2.GaussianBlur(n, (0, 0), 0.7)
    return n / n.std() * ecart


def _master(img, encre, alpha):
    return Master(rgb=encre, alpha=alpha, meta={"papier": {"srgb": list(PAPIER), "hex": rgb_vers_hex(PAPIER)}})


def test_grain_du_papier_transparent():
    r = Reglages()
    img = np.clip(np.asarray(PAPIER, np.float32) + _grain(400, 400, 0.02), 0, 1)
    d = distance(img, PAPIER)
    assert np.percentile(d, 99.9) > 0.08  # grain du même ordre que sur les échantillons
    _, alpha = couleur_vers_alpha(img, PAPIER, r)
    assert (alpha > 0).mean() < 0.002


def test_aller_retour_sur_papier():
    r = Reglages()
    c = np.asarray(PAPIER, np.float32)
    img = np.broadcast_to(c, (200, 300, 3)).copy()
    img[50:150, 20:90] = (0.2, 0.3, 0.1)  # encre foncée
    img[50:150, 110:180] = c * (1 - np.array([0.12, 0.25, 0.05], np.float32))  # encre moyenne
    img[50:150, 200:270] = (0.85, 0.55, 0.55)  # rose
    encre, alpha = couleur_vers_alpha(img, PAPIER, r)
    out = composer(_master(img, encre, alpha), "#F0E0B0")
    assert np.allclose(out, img, atol=1e-5)
    assert np.all(alpha[:40] == 0)  # papier pur : transparent


def test_encre_pale_conservee_malgre_le_grain():
    r = Reglages()
    c = np.asarray(PAPIER, np.float32)
    img = np.broadcast_to(c, (300, 300, 3)).copy()
    # Lavis pâle de 3 mm : d = 0,10 seulement (proche du grain p99,9 brut).
    img[100:200, 100:200] *= 1 - np.array([0.03, 0.10, 0.06], np.float32)
    img = np.clip(img + _grain(300, 300, 0.02, graine=1), 0, 1)
    _, alpha = couleur_vers_alpha(img, PAPIER, r)
    lavis = alpha[110:190, 110:190]
    assert (lavis > 0).mean() > 0.97
    assert (alpha[:80] > 0).mean() < 0.002


def test_canal_ecrete():
    # Papier cible avec R = 1 (écrêté) : une encre rose (R reste à 1) garde de l'alpha
    # et se recompose exactement sur le papier.
    papier = (1.0, 0.8, 0.6)
    img = np.broadcast_to(np.asarray(papier, np.float32), (60, 60, 3)).copy()
    img[20:40, 20:40] = (1.0, 0.6, 0.45)
    encre, alpha = couleur_vers_alpha(img, papier, Reglages())
    assert alpha[25:35, 25:35].min() > 0.2
    a = alpha[..., None]
    assert np.allclose(encre * a + np.asarray(papier, np.float32) * (1 - a), img, atol=1e-5)


def test_plus_clair_que_le_papier_transparent():
    c = np.asarray(PAPIER, np.float32)
    img = np.broadcast_to(c, (60, 60, 3)).copy()
    img[20:40, 20:40] = np.minimum(1, c + 0.05)
    _, alpha = couleur_vers_alpha(img, PAPIER, Reglages())
    assert np.all(alpha == 0)


def test_flou_desactivable():
    r = Reglages(alpha_flou_mm=0.0)
    img = np.clip(np.asarray(PAPIER, np.float32) + _grain(200, 200, 0.02), 0, 1)
    _, a0 = couleur_vers_alpha(img, PAPIER, r)
    _, a1 = couleur_vers_alpha(img, PAPIER, Reglages())
    assert (a0 > 0).mean() > (a1 > 0).mean()


def test_trait_fin_pale_conserve():
    # Trait de 1 px, d = 0,25 : le flou seul le ferait presque disparaître.
    c = np.asarray(PAPIER, np.float32)
    img = np.broadcast_to(c, (80, 80, 3)).copy()
    img[40, 10:70] = c * (1 - np.array([0.10, 0.25, 0.15], np.float32))
    encre, alpha = couleur_vers_alpha(img, PAPIER, Reglages())
    assert alpha[40, 10:70].min() > 0.2
    out = composer(_master(img, encre, alpha), "#F0E0B0")
    assert np.allclose(out, img, atol=1e-5)
