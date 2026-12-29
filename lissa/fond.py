"""Composition d'un master RGBA sur un fond. Fonction partagée par preview, export et compose."""

from __future__ import annotations

import numpy as np

from lissa.couleur import hex_vers_rgb, rgb_vers_hex
from lissa.io import Master

FONDS_NOMMES = ("blanc", "creme")


def couleur_fond(fond: str, master: Master | None = None) -> tuple[float, float, float]:
    """`blanc` | `creme` (couleur crème de la planche, cf. NOM.json papier.creme) | `#RRGGBB`."""
    f = fond.strip().lower()
    if f == "blanc":
        return (1.0, 1.0, 1.0)
    if f in ("creme", "crème"):
        if master is None:
            raise ValueError("le fond 'creme' demande un master (couleur papier estimée)")
        # La couleur crème est arrondie à 8 bits pour que le fond soit exact en sortie 8 bits.
        return hex_vers_rgb(rgb_vers_hex(master.creme_srgb))
    return hex_vers_rgb(fond)


def gain_creme(master: Master) -> np.ndarray:
    """Gain par canal crème (arrondie 8 bits) / papier cible du C2A ; 1 si crème = papier."""
    c = np.asarray(couleur_fond("creme", master), np.float32)
    p = np.asarray(master.papier_srgb, np.float32)
    return (c / np.maximum(p, 1e-6)).astype(np.float32)


def valider_fond(fond: str) -> str:
    f = fond.strip().lower()
    if f in ("blanc", "creme", "crème"):
        return "creme" if f == "crème" else f
    hex_vers_rgb(f)  # lève ValueError si invalide
    return "#" + f.lstrip("#").upper()


def composer(master: Master, fond: str = "blanc", point_noir: float | None = None) -> np.ndarray:
    """Retourne une image RGB float32 [0,1].

    Là où alpha = 0, le pixel vaut exactement la couleur de fond.
    `point_noir` (percentile de clarté des encres, ex. 0.5) étire les encres vers le noir
    en gardant le fond fixe ; désactivé par défaut.
    """
    f = np.asarray(couleur_fond(fond, master), dtype=np.float32)
    a = master.alpha[..., None]
    rgb = master.rgb
    if valider_fond(fond) == "creme":
        # Décalage global vers la crème (17/11) : on compose sur le papier cible du C2A,
        # puis on applique à toute l'image le gain par canal crème / papier. Papier et
        # encres pâles se décalent ensemble ; le fond vaut exactement la crème.
        # gain·(rgb·α + papier·(1−α)) = (gain·rgb)·α + crème·(1−α).
        rgb = np.clip(rgb * gain_creme(master), 0.0, 1.0)
    out = rgb * a + f * (1.0 - a)
    # Garantie stricte : alpha nul -> fond exact (indépendant des arrondis flottants).
    out[master.alpha <= 0] = f

    if point_noir is not None:
        out = _etirer_noir(out, master.alpha, f, point_noir)
    return out


ECLAIRCIR_MAX = 0.4  # au-delà, une encre pâle (rapport au fond ≥ 0,75) perd plus de 10 % de son ΔE au fond


def tons_neutres(eclaircir: float = 0.0, point_noir: float | None = None) -> bool:
    return eclaircir == 0.0 and point_noir is None


def valider_tons(eclaircir: float = 0.0, point_noir: float | None = None) -> None:
    if not 0.0 <= eclaircir <= ECLAIRCIR_MAX:
        raise ValueError(f"tons_eclaircir doit être entre 0 et {ECLAIRCIR_MAX} (reçu {eclaircir})")
    if point_noir is not None and not 0.0 <= point_noir < 50.0:
        raise ValueError(f"point_noir est un percentile entre 0 et 50 (reçu {point_noir})")


def courbe_tons(x: np.ndarray, a: float) -> np.ndarray:
    """g(x) = x + a·x·(1−x)² pour x ∈ [0, 1] (x = rapport au fond) ; x > 1 inchangé.

    g(0) = 0, g(1) = 1 et g'(1) = 1 : le fond ne bouge pas et les encres pâles gardent
    leur écart au fond (au premier ordre) ; les tons moyens s'éclaircissent (max en x = 1/3).
    Croissante pour a < 3.
    """
    if a == 0.0:
        return x
    xc = np.clip(x, 0.0, 1.0)
    return np.where(x <= 1.0, xc + a * xc * (1.0 - xc) ** 2, x).astype(np.float32)


def corriger_tons(img: np.ndarray, master: Master, fond: str, eclaircir: float = 0.0,
                  point_noir: float | None = None) -> np.ndarray:
    """Correction de tons de l'export (décision du 20/11), appliquée au résultat de `composer`.

    1. point noir (percentile des encres, étirement linéaire autour du fond) ;
    2. éclaircissement des tons moyens, par canal sur le rapport au fond (`courbe_tons`).
    Neutre par défaut (image renvoyée telle quelle). Le fond reste exact là où alpha = 0.
    """
    valider_tons(eclaircir, point_noir)
    if tons_neutres(eclaircir, point_noir):
        return img
    f = np.asarray(couleur_fond(fond, master), dtype=np.float32)
    out = img
    if point_noir is not None:
        out = _etirer_noir(out, master.alpha, f, point_noir)
    if eclaircir:
        fs = np.maximum(f, 1e-6)
        out = np.clip(courbe_tons(out / fs, eclaircir) * fs, 0.0, 1.0).astype(np.float32)
    out = out.copy() if out is img else out
    out[master.alpha <= 0] = f
    return out


def _etirer_noir(img: np.ndarray, alpha: np.ndarray, f: np.ndarray, percentile: float) -> np.ndarray:
    encre = alpha > 0.5
    if not encre.any():
        return img
    lum = img[..., 0] * 0.2126 + img[..., 1] * 0.7152 + img[..., 2] * 0.0722
    k = float(np.percentile(lum[encre], percentile))
    if k <= 0.0:
        return img
    # Application linéaire par canal : le fond f reste fixe, la clarté k est envoyée vers 0.
    fl = float(f @ np.array([0.2126, 0.7152, 0.0722], np.float32))
    if fl - k <= 1e-3:
        return img
    gain = fl / (fl - k)
    out = f + (img - f) * gain
    out[alpha <= 0] = f
    return np.clip(out, 0.0, 1.0)
