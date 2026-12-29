"""Export : rendu d'une page (composer → tons → redimensionnement → collage → 8 bits) et fichiers PDF / TIFF."""

from __future__ import annotations

import io
import json
from dataclasses import dataclass, field
from pathlib import Path

import cv2
import img2pdf
import numpy as np
import tifffile
from PIL import Image

from lissa.config import Reglages
from lissa.couleur import vers_u8
from lissa.fond import composer, corriger_tons, couleur_fond
from lissa.io import Master, profil_srgb
from lissa.mise_en_page import MiseEnPage, mettre_en_page


@dataclass
class Page:
    image: np.ndarray  # HxWx3 uint8, sRGB, à r.export_ppp
    mise_en_page: MiseEnPage
    fond: str
    fond_u8: tuple[int, int, int]
    tons: dict = field(default_factory=dict)  # {eclaircir, point_noir} effectifs


def redimensionner(img: np.ndarray, largeur: int, hauteur: int) -> np.ndarray:
    """`INTER_AREA` pour réduire, Lanczos pour agrandir, puis écrêtage à [0, 1]."""
    h, w = img.shape[:2]
    if (w, h) == (largeur, hauteur):
        return img
    reduction = largeur <= w and hauteur <= h
    interp = cv2.INTER_AREA if reduction else cv2.INTER_LANCZOS4
    out = cv2.resize(img, (largeur, hauteur), interpolation=interp)
    return np.clip(out, 0.0, 1.0)


def rendre_page(master: Master, fmt: str, fond: str, r: Reglages) -> Page:
    """Page 8 bits de la planche au format `fmt` (A5/A4/A3) sur le fond `fond`.

    1. `composer(master, fond)` à la résolution native (fonction partagée),
       puis `corriger_tons` (neutre par défaut ; `r.tons_eclaircir`, `r.point_noir`) ;
    2. redimensionnement à la taille donnée par `mettre_en_page` ;
    3. collage sur une page remplie de la couleur du fond (marges crème en `creme`) ;
    4. passage en 8 bits (la crème est déjà arrondie à 8 bits : fond exact).
    """
    h, w = master.alpha.shape
    mp = mettre_en_page(w, h, fmt, r, ppp_reel=master.meta.get("ppp_reel"))

    tons = tons_page(r)
    planche = corriger_tons(composer(master, fond), master, fond, **tons)
    planche = redimensionner(planche, *mp.image_px)
    f = np.asarray(couleur_fond(fond, master), np.float32)
    f8 = vers_u8(f[None, None])[0, 0]

    pw, ph = mp.page_px
    page = np.empty((ph, pw, 3), np.uint8)
    page[...] = f8
    x, y = mp.position_px
    iw, ih = mp.image_px
    page[y : y + ih, x : x + iw] = vers_u8(planche)
    return Page(image=page, mise_en_page=mp, fond=fond, fond_u8=tuple(int(v) for v in f8), tons=tons)


def tons_page(r: Reglages) -> dict:
    """Réglages de tons d'une page, tels qu'écrits dans `rapport.json`."""
    return {"eclaircir": float(r.tons_eclaircir), "point_noir": r.point_noir}


# --- Fichiers -------------------------------------------------------------------

def nom_fond(fond: str) -> str:
    """Suffixe du fond dans le nom de fichier : `blanc`, `creme`, `F2E8D0`."""
    return fond.replace("#", "").upper() if fond.startswith("#") else fond


def chemin_export(sortie: Path, nom: str, fmt: str, fond: str, ext: str) -> Path:
    """`exports/A4/NOM_A4_<fond>.<ext>`."""
    return sortie / fmt / f"{nom}_{fmt}_{nom_fond(fond)}.{ext}"


def _atomique(chemin: Path, donnees: bytes | None = None) -> Path:
    chemin.parent.mkdir(parents=True, exist_ok=True)
    tmp = chemin.with_name(chemin.name + ".tmp")
    if donnees is not None:
        tmp.write_bytes(donnees)
    return tmp


def ecrire_tiff(chemin: Path, page: Page, ppp: float) -> Path:
    """TIFF RGB 8 bits, ICC sRGB, `ppp`, deflate ; écrit en .tmp puis renommé."""
    tmp = _atomique(chemin)
    tifffile.imwrite(
        tmp,
        page.image,
        photometric="rgb",
        compression="zlib",
        predictor=True,
        iccprofile=profil_srgb(),
        resolution=(ppp, ppp),
        resolutionunit="INCH",
        software="lissa",
        metadata=None,
    )
    tmp.replace(chemin)
    return chemin


def pdf_octets(page: Page, ppp: float) -> bytes:
    """PDF d'une page au format exact ; image sans perte (PNG → Flate), ICC sRGB (ICCBased)."""
    tampon = io.BytesIO()
    Image.fromarray(page.image).save(tampon, "PNG", icc_profile=profil_srgb(), dpi=(ppp, ppp), compress_level=6)
    w_mm, h_mm = page.mise_en_page.page_mm
    taille = (img2pdf.mm_to_pt(w_mm), img2pdf.mm_to_pt(h_mm))
    # `exact` : l'image couvre toute la MediaBox (écart de ratio < 1 px à 300 ppp).
    disposition = img2pdf.get_layout_fun(taille, fit=img2pdf.FitMode.exact)
    return img2pdf.convert(tampon.getvalue(), layout_fun=disposition)


def ecrire_pdf(chemin: Path, page: Page, ppp: float) -> Path:
    tmp = _atomique(chemin, pdf_octets(page, ppp))
    tmp.replace(chemin)
    return chemin


TONS_NEUTRES = {"eclaircir": 0.0, "point_noir": None}


def lire_rapport(chemin: Path) -> dict:
    if chemin.is_file():
        try:
            return json.loads(chemin.read_text(encoding="utf-8"))
        except (ValueError, OSError):
            pass
    return {}


def page_du_rapport(rapport: dict, nom: str, fmt: str, fond: str) -> dict:
    """Entrée d'une page dans `rapport.json` (vide si absente). `master_sha256` : empreinte du
    master utilisé (depuis l'étape 22)."""
    return rapport.get(nom, {}).get("pages", {}).get(f"{fmt}_{nom_fond(fond)}") or {}


def tons_du_rapport(rapport: dict, nom: str, fmt: str, fond: str) -> dict | None:
    """Tons d'une page d'après `rapport.json` ; neutres si la page date d'avant l'étape 14b."""
    page = page_du_rapport(rapport, nom, fmt, fond) or None
    if page is None:
        return None
    return page.get("tons", dict(TONS_NEUTRES))


def reglages_page(r: Reglages) -> dict:
    """Réglages de mise en page d'une page, tels qu'écrits dans `rapport.json` (depuis l'étape 24)."""
    return {"marge": float(r.marge), "taille": float(r.taille)}


def reglages_du_rapport(rapport: dict, nom: str, fmt: str, fond: str) -> dict | None:
    """Réglages de mise en page d'une page d'après `rapport.json`, ou None si la page est absente.

    Page d'avant l'étape 24 : `taille` = 1 (seule mise en page possible alors) ; `marge` lue au niveau
    de la planche, absente si elle n'y est pas non plus (non comparée)."""
    page = page_du_rapport(rapport, nom, fmt, fond) or None
    if page is None:
        return None
    marge = page.get("marge", rapport.get(nom, {}).get("marge"))
    d = {"taille": float(page.get("taille", 1.0))}
    if isinstance(marge, (int, float)):
        d["marge"] = float(marge)
    return d


def maj_rapport(chemin: Path, entrees: dict[str, dict]) -> None:
    """Fusionne `entrees` (par planche) dans `exports/rapport.json`."""
    rapport = lire_rapport(chemin)
    for nom, e in entrees.items():
        ancien = rapport.get(nom, {}).get("pages", {})
        # Pages d'avant l'étape 24 gardées : leur marge (notée par planche) reste notée par page.
        marge = rapport.get(nom, {}).get("marge")
        if isinstance(marge, (int, float)):
            ancien = {k: (p if "marge" in p else {**p, "marge": marge}) for k, p in ancien.items()}
        rapport[nom] = {**e, "pages": {**ancien, **e.get("pages", {})}}
    tmp = _atomique(chemin, json.dumps(rapport, ensure_ascii=False, indent=2).encode("utf-8"))
    tmp.replace(chemin)
