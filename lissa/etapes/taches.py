"""Suppression prudente des petites taches isolées du fond (alpha mis à 0).

Une composante d'encre est une tache si :
- son aire est inférieure à taches_aire_max_mm2 ;
- elle est à plus de taches_tampon_mm de toute encre "non tache" (illustration, textes) ;
- elle n'appartient pas à un groupe d'au moins taches_groupe_min petites composantes
  distantes de moins de taches_groupe_mm (motif serré : pointillé détaché, semis).
Une composante est un ensemble connexe de pixels à alpha > taches_alpha_min (0 : tout
pixel non transparent, y compris les points pâles laissés par l'étape 5).
"""

from __future__ import annotations

from dataclasses import dataclass

import cv2
import numpy as np

from lissa.config import Reglages


@dataclass
class ResultatTaches:
    masque: np.ndarray  # bool HxW : pixels mis à alpha 0
    centres: list[tuple[int, int, int]]  # (x, y, rayon) des taches supprimées
    candidates: int  # petites composantes examinées
    protegees: int  # petites composantes conservées (tampon ou groupe)


def detecter(alpha: np.ndarray, r: Reglages) -> ResultatTaches:
    encre = (alpha > r.taches_alpha_min).astype(np.uint8)
    n, lab, stats, cent = cv2.connectedComponentsWithStats(encre, connectivity=8)
    aire_max = r.taches_aire_max_mm2 * (r.ppp_reel / 25.4) ** 2
    aires = stats[:, cv2.CC_STAT_AREA]
    petites = np.zeros(n, bool)
    petites[1:] = aires[1:] <= aire_max

    vide = ResultatTaches(np.zeros(alpha.shape, bool), [], 0, 0)
    if not petites.any():
        return vide

    # Distance à l'encre "non tache".
    grande = (encre > 0) & ~petites[lab]
    dist = cv2.distanceTransform((~grande).astype(np.uint8), cv2.DIST_L2, 5)
    tampon = r.mm_vers_px(r.taches_tampon_mm)
    # Distance minimale de chaque composante : on prend la valeur au minimum sur ses pixels.
    idx = np.flatnonzero(petites[lab.ravel()])
    labels_px = lab.ravel()[idx]
    dmin = np.full(n, np.inf, np.float32)
    np.minimum.at(dmin, labels_px, dist.ravel()[idx])
    loin = petites & (dmin > tampon)

    # Groupes de petites composantes proches : dilatation de rayon groupe/2.
    rg = max(1, int(round(r.mm_vers_px(r.taches_groupe_mm) / 2)))
    pm = petites[lab].astype(np.uint8)
    dil = cv2.dilate(pm, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * rg + 1, 2 * rg + 1)))
    ng, glab = cv2.connectedComponents(dil, connectivity=8)
    # Nombre de petites composantes par groupe.
    groupe_de = np.zeros(n, np.int32)
    groupe_de[labels_px] = glab.ravel()[idx]
    taille_groupe = np.bincount(groupe_de[petites], minlength=ng)
    isolee = np.zeros(n, bool)
    isolee[petites] = taille_groupe[groupe_de[petites]] < r.taches_groupe_min

    taches = loin & isolee
    masque = taches[lab]
    if r.taches_dilatation_px > 0 and masque.any():
        k = 2 * r.taches_dilatation_px + 1
        masque = cv2.dilate(masque.astype(np.uint8), np.ones((k, k), np.uint8)) > 0
        # Ne jamais toucher une encre protégée.
        masque &= ~((encre > 0) & ~taches[lab])

    centres = []
    for i in np.flatnonzero(taches):
        x, y = cent[i]
        ray = int(max(stats[i, cv2.CC_STAT_WIDTH], stats[i, cv2.CC_STAT_HEIGHT]) / 2) + 1
        centres.append((int(x), int(y), ray))
    return ResultatTaches(masque, centres, int(petites.sum()), int(petites.sum() - taches.sum()))


def densite_dm2(n: int, forme: tuple[int, int], ppp: float) -> float:
    """Nombre de taches par dm² de planche (forme = (h, w) en px)."""
    h, w = forme[:2]
    dm2 = (h / ppp * 0.254) * (w / ppp * 0.254)
    return n / dm2 if dm2 > 0 else 0.0


def supprimer(encre: np.ndarray, alpha: np.ndarray, res: ResultatTaches, r: Reglages) -> tuple[np.ndarray, np.ndarray]:
    if not res.masque.any():
        return encre, alpha
    alpha = alpha.copy()
    if r.taches_inpaint:
        m = res.masque.astype(np.uint8)
        u = np.clip(np.rint(encre * 255), 0, 255).astype(np.uint8)
        encre = cv2.inpaint(u, m, 3, cv2.INPAINT_TELEA).astype(np.float32) / 255.0
    alpha[res.masque] = 0.0
    return encre, alpha
