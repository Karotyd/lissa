"""Couleur vers alpha (équivalent GIMP) vers la couleur papier, sans composition.

Distance d'un pixel p à la couleur papier c, par canal (mesure de GIMP) :
  plus sombre : (c - p) / c        plus clair : (p - c) / (1 - c)
d = max sur les canaux.

alpha = min(1, d / seuil_opacite) × max(rampe(d_flou ; seuil_transparence),
                                        rampe(d ; seuil_transparence_brut))
encre = c + (p - c) / alpha     (ainsi composer(encre, alpha, c) redonne p)

d_flou est la même distance calculée sur l'image légèrement floutée (`alpha_flou_mm`) :
le grain du papier (pixel isolé) y baisse de moitié, une encre pâle (zone cohérente)
beaucoup moins. Le flou ne sert qu'au critère de transparence : alpha et couleur
d'encre restent ceux de l'image brute. Le second critère, sur d brute avec un seuil
au-dessus du grain, garde les traits fins et les bords nets que le flou affaiblit.
"""

from __future__ import annotations

import cv2
import numpy as np

from lissa.config import Reglages


def distance(img: np.ndarray, c: np.ndarray, ignorer_plus_clair: bool = True) -> np.ndarray:
    c = np.asarray(c, np.float32)
    sombre = np.clip((c - img) / np.maximum(c, 1e-6), 0.0, 1.0)
    if ignorer_plus_clair:
        return sombre.max(axis=2)
    clair = np.clip((img - c) / np.maximum(1.0 - c, 1e-6), 0.0, 1.0)
    return np.maximum(sombre, clair).max(axis=2)


def rampe(x: np.ndarray) -> np.ndarray:
    """Smoothstep 0..1."""
    x = np.clip(x, 0.0, 1.0)
    return x * x * (3.0 - 2.0 * x)


def couleur_vers_alpha(img: np.ndarray, papier_srgb, r: Reglages) -> tuple[np.ndarray, np.ndarray]:
    c = np.asarray(papier_srgb, np.float32)
    p = np.minimum(img, c) if r.ignorer_plus_clair else img
    d = distance(img, c, r.ignorer_plus_clair)
    sigma = r.mm_vers_px(r.alpha_flou_mm)
    d_crit = distance(cv2.GaussianBlur(img, (0, 0), sigma), c, r.ignorer_plus_clair) if sigma > 0.3 else d

    alpha = np.minimum(1.0, d / max(r.seuil_opacite, 1e-6))
    if r.largeur_transition > 0:
        l = r.largeur_transition
        porte = np.maximum(rampe((d_crit - r.seuil_transparence) / l),
                           rampe((d - r.seuil_transparence_brut) / l))
    else:
        porte = (d_crit > r.seuil_transparence) | (d > r.seuil_transparence_brut)
    alpha *= porte
    alpha = alpha.astype(np.float32)

    encre = np.empty_like(img)
    ok = alpha > 1e-6
    encre[ok] = c + (p[ok] - c) / alpha[ok][:, None]
    encre[~ok] = c
    np.clip(encre, 0.0, 1.0, out=encre)
    return encre, alpha
