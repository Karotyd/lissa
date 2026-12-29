"""Conversions de couleur (float32) et parsing des fonds."""

from __future__ import annotations

import re

import cv2
import numpy as np


def srgb_vers_lab(rgb: np.ndarray) -> np.ndarray:
    """RGB sRGB float32 [0,1] (…x3) -> Lab (L 0..100). Accepte un vecteur de 3 valeurs."""
    a = np.asarray(rgb, dtype=np.float32)
    forme = a.shape
    a2 = a.reshape(-1, 1, 3)
    lab = cv2.cvtColor(np.ascontiguousarray(a2), cv2.COLOR_RGB2Lab)
    return lab.reshape(forme)


def lab_vers_srgb(lab: np.ndarray) -> np.ndarray:
    a = np.asarray(lab, dtype=np.float32)
    forme = a.shape
    rgb = cv2.cvtColor(np.ascontiguousarray(a.reshape(-1, 1, 3)), cv2.COLOR_Lab2RGB)
    return np.clip(rgb.reshape(forme), 0.0, 1.0)


def delta_e(lab1: np.ndarray, lab2: np.ndarray) -> np.ndarray:
    """ΔE76."""
    return np.sqrt(np.sum((np.asarray(lab1, np.float32) - np.asarray(lab2, np.float32)) ** 2, axis=-1))


def hex_vers_rgb(h: str) -> tuple[float, float, float]:
    m = re.fullmatch(r"#?([0-9a-fA-F]{6})", h.strip())
    if not m:
        raise ValueError(f"couleur invalide : {h!r} (attendu #RRGGBB)")
    v = m.group(1)
    return tuple(int(v[i : i + 2], 16) / 255.0 for i in (0, 2, 4))  # type: ignore[return-value]


def rgb_vers_hex(rgb) -> str:
    r, g, b = (int(round(float(c) * 255)) for c in rgb)
    return f"#{r:02X}{g:02X}{b:02X}"


def vers_u8(img: np.ndarray) -> np.ndarray:
    return np.clip(np.rint(img * 255.0), 0, 255).astype(np.uint8)


def vers_u16(img: np.ndarray) -> np.ndarray:
    return np.clip(np.rint(img * 65535.0), 0, 65535).astype(np.uint16)
