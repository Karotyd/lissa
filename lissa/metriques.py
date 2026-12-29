"""Mesures de contrôle, calculées sur des compositions (jamais sur le master brut)."""

from __future__ import annotations

import cv2
import numpy as np

from lissa.couleur import srgb_vers_lab, vers_u8
from lissa.fond import composer, couleur_fond
from lissa.io import Master


def grille_L(L: np.ndarray, masque: np.ndarray | None = None, n: int = 5, demi: int = 40,
             part_min: float = 0.5) -> np.ndarray:
    """Percentile 90 de L sur une grille n×n (blocs de 2·demi px).

    Avec un masque, un bloc n'est retenu que si au moins `part_min` de ses pixels
    en font partie : un bloc presque entièrement couvert d'encre mesurerait les
    bords de l'illustration, pas le fond.
    """
    h, w = L.shape
    ys = np.linspace(h * 0.1, h * 0.9, n).astype(int)
    xs = np.linspace(w * 0.1, w * 0.9, n).astype(int)
    g = np.full((n, n), np.nan, np.float32)
    for i, y in enumerate(ys):
        for j, x in enumerate(xs):
            blk = L[y - demi : y + demi, x - demi : x + demi]
            if masque is not None:
                mb = masque[y - demi : y + demi, x - demi : x + demi]
                if mb.sum() < max(50, part_min * mb.size):
                    continue
                blk = blk[mb]
            g[i, j] = np.percentile(blk, 90)
    return g


def ecart_grille(g: np.ndarray) -> float:
    v = g[np.isfinite(g)]
    return float(v.max() - v.min()) if v.size else float("nan")


def masque_fond(master: Master, marge_px: int = 5) -> np.ndarray:
    """Fond = hors encre dilatée."""
    encre = (master.alpha > 0).astype(np.uint8)
    k = 2 * marge_px + 1
    encre = cv2.dilate(encre, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k, k)))
    return encre == 0


def controle(master: Master, fond: str, img: np.ndarray | None = None) -> dict:
    """Contrôles d'une composition ; `img` = composition déjà calculée (sinon `composer`)."""
    if img is None:
        img = composer(master, fond)
    u8 = vers_u8(img)
    f8 = vers_u8(np.asarray(couleur_fond(fond, master), np.float32))
    fondm = masque_fond(master)
    # Pixels de fond exacts : sur le fond strict (alpha = 0) et sur le fond élargi.
    exact = np.all(u8 == f8, axis=2)
    strict = master.alpha <= 0
    ecart = np.abs(u8.astype(np.int16) - f8.astype(np.int16)).max(axis=2)
    h, w = master.alpha.shape
    b = max(2, int(0.02 * min(h, w)))
    bande = np.zeros((h, w), bool)
    bande[:b] = bande[-b:] = True
    bande[:, :b] = bande[:, -b:] = True
    bf = bande & fondm
    L = srgb_vers_lab(img)[..., 0]
    return {
        "fond": fond,
        "couleur": "#%02X%02X%02X" % tuple(int(v) for v in f8),
        "part_alpha_nul": round(float(strict.mean()), 4),
        "fond_exact_strict": round(float(exact[strict].mean()) if strict.any() else 1.0, 5),
        "fond_exact_hors_encre": round(float(exact[fondm].mean()) if fondm.any() else 1.0, 5),
        "fond_presque": int(((ecart >= 1) & (ecart <= 5) & fondm).sum()),
        "bord_alpha_max": round(float(master.alpha[bf].max()) if bf.any() else 0.0, 4),
        "bord_px_non_fond": int((~exact & bf).sum()),
        "ecart_L_grille_fond": round(ecart_grille(grille_L(L, fondm)), 3),
    }
