"""Masque papier et estimation de la couleur papier (mode en Lab)."""

from __future__ import annotations

from dataclasses import dataclass

import cv2
import numpy as np

from lissa.config import Reglages
from lissa.couleur import lab_vers_srgb, srgb_vers_lab


@dataclass
class Papier:
    masque: np.ndarray  # bool HxW
    lab: tuple[float, float, float]
    srgb: tuple[float, float, float]
    couverture: float  # part de la planche reconnue comme papier
    fond_local_L: np.ndarray  # L du fond local (pleine résolution), pour le debug


def _impair(n: float) -> int:
    n = max(3, int(round(n)))
    return n if n % 2 else n + 1


def reduire(img: np.ndarray, f: int) -> np.ndarray:
    h, w = img.shape[:2]
    return cv2.resize(img, (max(1, w // f), max(1, h // f)), interpolation=cv2.INTER_AREA)


def agrandir(img: np.ndarray, forme: tuple[int, int]) -> np.ndarray:
    h, w = forme
    return cv2.resize(img, (w, h), interpolation=cv2.INTER_CUBIC)


def masque_papier(img: np.ndarray, r: Reglages, lab: np.ndarray | None = None) -> tuple[np.ndarray, np.ndarray]:
    """Pixels de papier : proches du fond local en clarté et de la chromie du papier."""
    if lab is None:
        lab = srgb_vers_lab(img)
    # Débruitage léger : le grain du papier et le bruit JP2 ne doivent pas trouer le masque.
    labf = cv2.GaussianBlur(lab, (0, 0), r.mm_vers_px(0.12))
    L, A, B = labf[..., 0], labf[..., 1], labf[..., 2]
    h, w = L.shape
    f = r.reduction

    # Fond local en clarté : fermeture morphologique (efface les encres sombres plus petites que le noyau).
    Ls = reduire(L, f)
    k = _impair(r.mm_vers_px(r.papier_fermeture_mm) / f)
    noyau = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k, k))
    fond = cv2.morphologyEx(Ls, cv2.MORPH_CLOSE, noyau)
    fond = cv2.GaussianBlur(fond, (0, 0), k / 2)
    fond_L = agrandir(fond, (h, w))

    # Chromie locale du papier : médiane à grande échelle (suit le virage de teinte des bords).
    km = min(255, _impair(2.5 * k))
    ab_loc = []
    for C in (A, B):
        c8 = np.clip(np.rint(reduire(C, f) + 128), 0, 255).astype(np.uint8)
        ab_loc.append(agrandir(cv2.medianBlur(c8, km).astype(np.float32) - 128, (h, w)))

    L_haut = float(np.percentile(L, 95))
    m = (L >= fond_L - r.papier_dL) & (np.hypot(A - ab_loc[0], B - ab_loc[1]) < r.papier_dC) & (L > L_haut - 20)

    # Combler les petits trous isolés (grain), puis retirer le voisinage des encres.
    m8 = cv2.morphologyEx(m.astype(np.uint8), cv2.MORPH_CLOSE, np.ones((3, 3), np.uint8))
    e = _impair(2 * r.mm_vers_px(r.papier_marge_encre_mm) + 1)
    m = cv2.erode(m8, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (e, e))) > 0
    return m, fond_L


def mode_lab(lab: np.ndarray, masque: np.ndarray) -> tuple[float, float, float]:
    """Mode 3D (histogramme L 0,5 / a,b 1) puis moyenne autour du mode (ΔE < 2)."""
    pts = lab[masque]
    if len(pts) > 2_000_000:
        idx = np.random.default_rng(0).choice(len(pts), 2_000_000, replace=False)
        pts = pts[idx]
    pas = np.array([0.5, 1.0, 1.0], np.float32)
    q = np.floor(pts / pas).astype(np.int32)
    q -= q.min(axis=0)
    dims = q.max(axis=0) + 1
    cle = np.ravel_multi_index(q.T, dims)
    compte = np.bincount(cle)
    centre = np.array(np.unravel_index(int(compte.argmax()), dims))
    # Retour en coordonnées Lab.
    base = np.floor(pts / pas).astype(np.int32).min(axis=0)
    mode = (centre + base + 0.5) * pas
    proches = pts[np.sqrt(((pts - mode) ** 2).sum(1)) < 2.0]
    if len(proches) > 100:
        mode = proches.mean(axis=0)
    return tuple(float(v) for v in mode)  # type: ignore[return-value]


def estimer(img: np.ndarray, r: Reglages) -> Papier:
    lab = srgb_vers_lab(img)
    m, fond_L = masque_papier(img, r, lab)
    couverture = float(m.mean())
    if couverture < 0.01:
        # Repli : pixels les plus clairs.
        L = lab[..., 0]
        m = L > np.percentile(L, 80)
    plab = mode_lab(lab, m)
    srgb = tuple(float(v) for v in lab_vers_srgb(np.array(plab, np.float32)))
    return Papier(masque=m, lab=plab, srgb=srgb, couverture=couverture, fond_local_L=fond_L)  # type: ignore[arg-type]
