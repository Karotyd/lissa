"""Recadrage : détection du bord de page (fond noir du scan), redressement, crop.

Sur des scans déjà recadrés (cas des échantillons BHL), aucun bord n'est détecté
et l'image est rendue telle quelle.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import cv2
import numpy as np

from lissa.config import Reglages


@dataclass
class Geometrie:
    rotation: float = 0.0  # degrés, sens trigonométrique (cv2)
    crop: list[int] | None = None  # [x, y, w, h] après rotation
    bord_detecte: bool = False
    manuel: bool = False
    avertissements: list[str] = field(default_factory=list)

    def vers_dict(self) -> dict:
        return {
            "rotation": round(self.rotation, 3),
            "crop": self.crop,
            "bord_detecte": self.bord_detecte,
            "manuel": self.manuel,
        }

    @classmethod
    def depuis_dict(cls, d: dict) -> "Geometrie":
        return cls(rotation=d.get("rotation", 0.0), crop=d.get("crop"), bord_detecte=d.get("bord_detecte", False),
                   manuel=d.get("manuel", False))


def normaliser_angle(rect) -> tuple[float, float, float]:
    """Ramène l'angle d'un minAreaRect dans ]-45, 45] et retourne (angle, w, h) cohérents."""
    (_, _), (w, h), ang = rect
    while ang > 45:
        ang -= 90
        w, h = h, w
    while ang <= -45:
        ang += 90
        w, h = h, w
    return ang, w, h


def detecter(img: np.ndarray, r: Reglages) -> Geometrie:
    g = Geometrie()
    if not r.recadrage_auto:
        return g
    gris = img.mean(axis=2)
    h, w = gris.shape
    sombre = gris < r.seuil_fond_scan
    bande = max(2, min(h, w) // 100)
    pourtour = np.concatenate(
        [sombre[:bande].ravel(), sombre[-bande:].ravel(), sombre[:, :bande].ravel(), sombre[:, -bande:].ravel()]
    )
    if pourtour.mean() < r.bord_min_fraction:
        return g  # pas de fond de scan visible : déjà recadré

    page = (~sombre).astype(np.uint8) * 255
    page = cv2.morphologyEx(page, cv2.MORPH_OPEN, np.ones((9, 9), np.uint8))
    cnts, _ = cv2.findContours(page, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if not cnts:
        g.avertissements.append("recadrage : aucune page trouvée")
        return g
    c = max(cnts, key=cv2.contourArea)
    if cv2.contourArea(c) < 0.3 * h * w:
        g.avertissements.append("recadrage douteux : page détectée trop petite, ignorée")
        return g
    rect = cv2.minAreaRect(c)
    ang, rw, rh = normaliser_angle(rect)
    g.bord_detecte = True
    g.rotation = ang if abs(ang) >= r.angle_min else 0.0
    if abs(ang) > 5:
        g.avertissements.append(f"recadrage douteux : angle {ang:.1f}°")

    # Coordonnées du rectangle dans l'image redressée.
    (cx, cy) = rect[0]
    if g.rotation:
        M = cv2.getRotationMatrix2D((w / 2, h / 2), g.rotation, 1.0)
        cx, cy = M @ np.array([cx, cy, 1.0])
    m = r.mm_vers_px(r.marge_interieure_mm)
    x0 = int(round(cx - rw / 2 + m))
    y0 = int(round(cy - rh / 2 + m))
    x1 = int(round(cx + rw / 2 - m))
    y1 = int(round(cy + rh / 2 - m))
    x0, y0 = max(0, x0), max(0, y0)
    x1, y1 = min(w, x1), min(h, y1)
    g.crop = [x0, y0, x1 - x0, y1 - y0]
    return g


def appliquer(img: np.ndarray, g: Geometrie) -> np.ndarray:
    out = img
    if g.rotation:
        h, w = out.shape[:2]
        M = cv2.getRotationMatrix2D((w / 2, h / 2), g.rotation, 1.0)
        out = cv2.warpAffine(out, M, (w, h), flags=cv2.INTER_CUBIC, borderMode=cv2.BORDER_REPLICATE)
    if g.crop:
        x, y, cw, ch = (int(v) for v in g.crop)
        h, w = out.shape[:2]
        if x < 0 or y < 0 or cw <= 0 or ch <= 0 or x + cw > w or y + ch > h:
            raise ValueError(f"crop {g.crop} hors de l'image ({w}×{h} après rotation)")
        out = out[y : y + ch, x : x + cw]
    return np.ascontiguousarray(out)


def recadrer(img: np.ndarray, r: Reglages) -> tuple[np.ndarray, Geometrie]:
    if r.crop is not None or r.rotation is not None:
        g = Geometrie(rotation=float(r.rotation or 0.0), crop=list(r.crop) if r.crop else None, manuel=True)
    else:
        g = detecter(img, r)
    return appliquer(img, g), g
