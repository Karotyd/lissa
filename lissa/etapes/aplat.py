"""Mise à plat du fond : carte d'éclairement du papier, puis division.

La carte est calculée à résolution réduite par convolution normalisée sur le masque
papier (ajustement d'un plan local, cf. `_ajustement_plan`) ; sous les
grandes illustrations (peu d'appui), l'échelle de lissage est
élargie jusqu'à combler les trous.

La division ramène tout le papier à la teinte du papier au **centre** de la planche
(décision du 17/11) : le vignettage du scanner assombrit les coins, pas le papier.
La couleur papier retenue (NOM.json, `--fond creme`, cible du Couleur-vers-alpha)
est le mode du papier aplati.
"""

from __future__ import annotations

from dataclasses import dataclass

import cv2
import numpy as np

from lissa.config import Reglages
from lissa.couleur import lab_vers_srgb, srgb_vers_lab
from lissa.etapes.papier import agrandir, mode_lab, reduire


@dataclass
class Aplat:
    carte: np.ndarray  # HxWx3, éclairement local du papier
    plat: np.ndarray  # HxWx3, image aplatie
    reference: tuple[float, float, float]  # valeur de la carte au centre (sRGB)
    zone_centre: float  # fraction (par côté) de la zone centrale réellement utilisée
    lab: tuple[float, float, float]  # couleur papier après aplat (cible du Couleur-vers-alpha)
    srgb: tuple[float, float, float]
    creme_srgb: tuple[float, float, float]  # couleur du fond `creme` (canaux écrêtés reconstruits)
    creme_lab: tuple[float, float, float]
    canaux_ecretes: list[str]  # canaux reconstruits ("R", "G", "B"), vide si aucun
    creme_note: str = ""


def _flou(x: np.ndarray, s: float) -> np.ndarray:
    # Bord à zéro : hors de l'image il n'y a pas de papier (pas de reflet qui fausserait la pente).
    return cv2.GaussianBlur(x, (0, 0), s, borderType=cv2.BORDER_CONSTANT)


def _ajustement_plan(moyenne: np.ndarray, poids: np.ndarray, s: float) -> tuple[np.ndarray, np.ndarray]:
    """Convolution normalisée d'ordre 1 : en chaque cellule, plan ajusté par moindres carrés
    pondérés (gaussienne σ = s × poids papier). Renvoie (valeur du plan au centre, appui).

    Contrairement à une moyenne pondérée, un dégradé (vignettage) est extrapolé sans biais
    au bord d'un trou (illustration) ou de l'image, où le papier n'est que d'un côté.
    """
    h, w = poids.shape
    yy, xx = np.mgrid[0:h, 0:w].astype(np.float64)
    X, Y = xx / s, yy / s  # coordonnées en unités de σ (bon conditionnement)
    wgt = poids.astype(np.float64)
    G = lambda a: _flou(a, s)  # noqa: E731
    S0 = G(wgt)
    Sx, Sy = G(wgt * X), G(wgt * Y)
    Sxx, Sxy, Syy = G(wgt * X * X), G(wgt * X * Y), G(wgt * Y * Y)
    # Moments centrés sur chaque cellule.
    cx, cy = Sx - X * S0, Sy - Y * S0
    cxx = Sxx - 2 * X * Sx + X * X * S0
    cyy = Syy - 2 * Y * Sy + Y * Y * S0
    cxy = Sxy - X * Sy - Y * Sx + X * Y * S0
    ridge = 0.05 * S0 + 1e-9  # retombe sur la moyenne pondérée si la pente est mal contrainte
    A = np.stack([np.stack([S0, cx, cy], -1),
                  np.stack([cx, cxx + ridge, cxy], -1),
                  np.stack([cy, cxy, cyy + ridge], -1)], -2)  # h×w×3×3
    A[..., 0, 0] += 1e-12
    out = np.empty(moyenne.shape, np.float64)
    for c in range(moyenne.shape[2]):
        f = moyenne[..., c].astype(np.float64) * wgt
        F, Fx, Fy = G(f), G(f * X), G(f * Y)
        b = np.stack([F, Fx - X * F, Fy - Y * F], -1)[..., None]
        out[..., c] = np.linalg.solve(A, b)[..., 0, 0]
    return out.astype(np.float32), S0.astype(np.float32)


def carte_eclairement(img: np.ndarray, masque: np.ndarray, r: Reglages) -> np.ndarray:
    h, w = masque.shape
    f = r.reduction
    m = masque.astype(np.float32)
    part = reduire(m, f)
    somme = reduire(img * m[..., None], f)
    with np.errstate(invalid="ignore", divide="ignore"):
        moyenne = somme / np.maximum(part, 1e-6)[..., None]
    appui = part >= r.aplat_part_papier
    poids = np.where(appui, part, 0.0).astype(np.float32)
    moyenne = np.where(appui[..., None], moyenne, 0.0).astype(np.float32)
    if not appui.any():
        return np.ones((h, w, 3), np.float32) * np.float32(np.median(img.reshape(-1, 3), axis=0))

    sigma = r.mm_vers_px(r.aplat_sigma_mm) / f
    carte = np.zeros_like(moyenne)
    reste = np.ones(poids.shape, bool)
    # Comblement progressif : sous les grandes illustrations, l'échelle s'élargit.
    for facteur in (1, 2, 4, 8, 16):
        val, S0 = _ajustement_plan(moyenne, poids, sigma * facteur)
        ok = reste & (S0 > 0.05)
        carte[ok] = val[ok]
        reste &= ~ok
        if not reste.any():
            break
    if reste.any():
        carte[reste] = np.median(moyenne[appui], axis=0)
    # L'extrapolation ne doit pas sortir de la plage du papier observé.
    vu = moyenne[appui]
    carte = np.clip(carte, vu.min(axis=0) * 0.98, np.minimum(vu.max(axis=0) * 1.02, 1.0))
    # Lissage final léger pour éviter les marches entre niveaux de comblement.
    carte = cv2.GaussianBlur(carte, (0, 0), max(1.0, sigma / 4), borderType=cv2.BORDER_REPLICATE)
    return np.clip(agrandir(carte, (h, w)), 1e-3, 1.0).astype(np.float32)


def reference_centre(carte: np.ndarray, masque: np.ndarray, r: Reglages) -> tuple[np.ndarray, float]:
    """Médiane de la carte sur le papier de la zone centrale.

    La zone est élargie (0,5, 0,7, puis toute la planche) si elle contient trop peu
    de papier, ce qui arrive quand l'illustration occupe le centre.
    """
    h, w = masque.shape
    for frac in sorted({r.aplat_zone_centre, 0.5, 0.7, 1.0}):
        if frac < r.aplat_zone_centre:
            continue
        y0, y1 = int(h * (1 - frac) / 2), int(np.ceil(h * (1 + frac) / 2))
        x0, x1 = int(w * (1 - frac) / 2), int(np.ceil(w * (1 + frac) / 2))
        m = masque[y0:y1, x0:x1]
        if m.mean() >= r.aplat_centre_part_min:
            return np.median(carte[y0:y1, x0:x1][m], axis=0).astype(np.float32), frac
    if masque.any():
        return np.median(carte[masque], axis=0).astype(np.float32), 1.0
    return np.median(carte.reshape(-1, 3), axis=0).astype(np.float32), 1.0


def aplatir(img: np.ndarray, carte: np.ndarray, reference) -> np.ndarray:
    ref = np.asarray(reference, np.float32)
    return np.clip(img * (ref / carte), 0.0, 1.0).astype(np.float32)


def _zone(forme: tuple[int, int], frac: float) -> tuple[slice, slice]:
    h, w = forme
    return (slice(int(h * (1 - frac) / 2), int(np.ceil(h * (1 + frac) / 2))),
            slice(int(w * (1 - frac) / 2), int(np.ceil(w * (1 + frac) / 2))))


def couleur_creme(img: np.ndarray, carte: np.ndarray, masque: np.ndarray, papier_srgb, frac: float,
                  r: Reglages) -> tuple[np.ndarray, list[str], str]:
    """Couleur du fond `creme` (décision du 17/11, option B).

    Si un canal du papier sature au centre (rouge à 255 sur 0309/0331/0373), la teinte du
    centre est faussée (trop verte). On reconstruit ce canal à partir du rapport entre
    canaux mesuré sur le papier non écrêté (zones moins éclairées : bords, coins), puis on
    assombrit uniformément pour rester dans le gamut (max = 1). Sans écrêtage : papier aplati.
    """
    p = np.asarray(papier_srgb, np.float64)
    ys, xs = _zone(masque.shape, frac)
    zone = img[ys, xs][masque[ys, xs]]
    if zone.size == 0:
        return p.astype(np.float32), [], ""
    ecretes = [c for c in range(3) if (zone[:, c] >= 254.5 / 255).mean() > r.creme_part_ecretee]
    libres = [c for c in range(3) if c not in ecretes]
    if not ecretes:
        return p.astype(np.float32), [], ""
    if not libres:
        return p.astype(np.float32), [], "tous les canaux écrêtés : teinte non corrigée"
    k = max(libres, key=lambda c: p[c])  # canal de référence non écrêté, le plus fort
    out = p.copy()
    for c in ecretes:
        sel = masque & (carte[..., c] < r.creme_eclairement_max) & (img[..., k] > 0.05)
        if sel.sum() < 1000:
            return p.astype(np.float32), [], "trop peu de papier non écrêté : teinte non corrigée"
        rapport = float(np.median(img[..., c][sel] / img[..., k][sel]))
        out[c] = max(p[c], p[k] * rapport)
    out /= max(1.0, float(out.max()))
    noms = ["RGB"[c] for c in ecretes]
    return out.astype(np.float32), noms, ""


def mettre_a_plat(img: np.ndarray, masque: np.ndarray, r: Reglages) -> Aplat:
    carte = carte_eclairement(img, masque, r)
    ref, frac = reference_centre(carte, masque, r)
    plat = aplatir(img, carte, ref)
    lab = mode_lab(srgb_vers_lab(plat), masque) if masque.any() else tuple(float(v) for v in srgb_vers_lab(ref))
    srgb = tuple(float(v) for v in lab_vers_srgb(np.array(lab, np.float32)))
    creme, canaux, note = couleur_creme(img, carte, masque, srgb, frac, r)
    return Aplat(carte=carte, plat=plat, reference=tuple(float(v) for v in ref), zone_centre=frac,
                 lab=lab, srgb=srgb, creme_srgb=tuple(float(v) for v in creme),
                 creme_lab=tuple(float(v) for v in srgb_vers_lab(creme)), canaux_ecretes=canaux,
                 creme_note=note)  # type: ignore[arg-type]
