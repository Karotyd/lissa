"""Lecture robuste des sources (JP2, JPG, PNG, TIFF) en RGB sRGB float32 [0,1] (étape 15).

- PNG 16 bits : OpenCV (Pillow les ramène à 8 bits) ; TIFF : tifffile (8/16 bits, 1 bit, float,
  palette, plans séparés) ; JP2 et JPG : Pillow.
- Orientation EXIF appliquée ; gris → RGB ; palette → RGB ; alpha ignoré (avertissement).
- Profil ICC non sRGB converti en sRGB (intention colorimétrique relative) : à 8 bits par
  LittleCMS ; à 16 bits, en float, par le calcul exact matrice + courbes du profil (cas des espaces
  de travail et des profils de scanner usuels), sinon par une table 3D de LittleCMS interpolée
  (moins précise près du bord du gamut).
- **Refusés** avec un message clair : CMYK, TIFF multipage, Lab.
- Les fichiers ne sont jamais modifiés.
"""

from __future__ import annotations

import io as _io
import struct
from dataclasses import dataclass, field
from pathlib import Path

import cv2
import numpy as np
import tifffile
from PIL import Image, ImageCms

EXTENSIONS_JP2 = (".jp2", ".j2k", ".jpf", ".jpx")
EXTENSIONS_TIFF = (".tif", ".tiff")
EXTENSIONS_SOURCE = EXTENSIONS_JP2 + EXTENSIONS_TIFF + (".png", ".jpg", ".jpeg")
TAG_ORIENTATION = 274
TAG_ICC = 34675
PAS_LUT = 5  # pas de la table 3D (valeurs 8 bits 0, 5, …, 255 : 52 points par axe)


class ErreurSource(ValueError):
    """Source illisible ou refusée (CMYK, TIFF multipage…)."""


@dataclass
class SourceLue:
    image: np.ndarray  # HxWx3 float32, sRGB [0,1]
    infos: dict = field(default_factory=dict)  # écrit dans NOM.json (`source_infos`)
    avertissements: list[str] = field(default_factory=list)


@dataclass
class _Brut:
    donnees: np.ndarray  # HxW ou HxWxC ; uint8, uint16, uint32, float ou bool
    canaux: str  # "L", "LA", "RGB", "RGBA"
    format: str
    bits: int
    icc: bytes | None = None
    ppp: float | None = None
    orientation: int | None = None


# --- Lecture brute ------------------------------------------------------------------

def _refus(chemin: Path, raison: str) -> ErreurSource:
    return ErreurSource(f"{chemin.name} : {raison}")


def _ppp_pil(info: dict) -> float | None:
    dpi = info.get("dpi")
    if dpi and dpi[0]:
        return float(dpi[0])
    return None


def _png_16_bits(chemin: Path) -> bool:
    with open(chemin, "rb") as f:
        tete = f.read(26)
    return len(tete) == 26 and tete[:8] == b"\x89PNG\r\n\x1a\n" and tete[24] == 16


def _lire_png_16(chemin: Path, im: Image.Image) -> _Brut:
    a = cv2.imdecode(np.fromfile(chemin, np.uint8), cv2.IMREAD_UNCHANGED)
    if a is None:
        raise _refus(chemin, "PNG 16 bits illisible")
    if a.ndim == 2:
        canaux = "L"
    elif a.shape[2] == 2:
        canaux = "LA"
    elif a.shape[2] == 3:
        a, canaux = a[..., ::-1], "RGB"
    else:
        a, canaux = a[..., [2, 1, 0, 3]], "RGBA"
    return _Brut(np.ascontiguousarray(a), canaux, "PNG", 16, im.info.get("icc_profile"), _ppp_pil(im.info))


def _lire_pil(chemin: Path) -> _Brut:
    with Image.open(chemin) as im:
        fmt = im.format or chemin.suffix.lstrip(".").upper()
        if getattr(im, "n_frames", 1) > 1:
            raise _refus(chemin, f"image multipage ({im.n_frames} pages) refusée")
        mode = im.mode
        if mode == "CMYK":
            raise _refus(chemin, "image CMYK refusée (convertir en RGB avant LISSA)")
        if mode == "LAB":
            raise _refus(chemin, "image Lab refusée (convertir en RGB avant LISSA)")
        orientation = im.getexif().get(TAG_ORIENTATION)
        if fmt == "PNG" and _png_16_bits(chemin):
            b = _lire_png_16(chemin, im)
            b.orientation = orientation
            return b
        icc, ppp = im.info.get("icc_profile"), _ppp_pil(im.info)
        if mode in ("I;16", "I;16B", "I;16L", "I"):
            a = np.asarray(im)
            if a.dtype != np.uint16:
                a = np.clip(a, 0, 65535).astype(np.uint16)
            return _Brut(a, "L", fmt, 16, icc, ppp, orientation)
        if mode == "F":
            return _Brut(np.asarray(im, np.float32), "L", fmt, 32, icc, ppp, orientation)
        if mode in ("P", "PA"):
            transparent = mode == "PA" or "transparency" in im.info
            im2 = im.convert("RGBA" if transparent else "RGB")
            return _Brut(np.asarray(im2), im2.mode, fmt, 8, icc, ppp, orientation)
        if mode == "1":
            return _Brut(np.asarray(im.convert("L")), "L", fmt, 1, icc, ppp, orientation)
        if mode in ("L", "LA", "RGB", "RGBA"):
            return _Brut(np.asarray(im), mode, fmt, 8, icc, ppp, orientation)
        im2 = im.convert("RGB")  # YCbCr, RGBX…
        return _Brut(np.asarray(im2), "RGB", fmt, 8, icc, ppp, orientation)


def _lire_tiff(chemin: Path) -> _Brut:
    try:
        tf = tifffile.TiffFile(chemin)
    except Exception as e:  # noqa: BLE001
        raise _refus(chemin, f"TIFF illisible ({e})") from e
    with tf:
        if len(tf.pages) > 1:
            raise _refus(chemin, f"TIFF multipage ({len(tf.pages)} pages) refusé : une planche par fichier")
        p = tf.pages[0]
        ph = tifffile.PHOTOMETRIC
        if p.photometric == ph.SEPARATED:
            raise _refus(chemin, "TIFF CMYK refusé (convertir en RGB avant LISSA)")
        if p.photometric in (ph.CIELAB, ph.ICCLAB, ph.ITULAB):
            raise _refus(chemin, "TIFF Lab refusé (convertir en RGB avant LISSA)")
        a = p.asarray()
        if p.planarconfig == tifffile.PLANARCONFIG.SEPARATE and a.ndim == 3 and a.shape[0] == p.samplesperpixel:
            a = np.moveaxis(a, 0, -1)
        bits = int(p.bitspersample)
        if p.photometric == ph.PALETTE:
            cmap = np.asarray(p.colormap)  # 3 × N, uint16
            a = np.moveaxis(cmap[:, a], 0, -1).astype(np.uint16)
            canaux, bits = "RGB", 16
        elif p.photometric in (ph.MINISBLACK, ph.MINISWHITE):
            canaux = "L" if a.ndim == 2 else ("LA" if a.shape[2] == 2 else "")
            if not canaux:
                raise _refus(chemin, f"TIFF en niveaux de gris à {a.shape[2]} canaux non pris en charge")
            if p.photometric == ph.MINISWHITE:
                g = a[..., 0] if a.ndim == 3 else a
                g = ~g if g.dtype == bool else (np.iinfo(g.dtype).max - g if g.dtype.kind == "u" else 1.0 - g)
                a = np.stack([g, a[..., 1]], -1) if a.ndim == 3 else g
        elif p.photometric in (ph.RGB, ph.YCBCR):
            if a.ndim != 3 or a.shape[2] < 3:
                raise _refus(chemin, "TIFF RGB mal formé")
            canaux = "RGB" if a.shape[2] == 3 else "RGBA"
            a = a[..., :4]
        else:
            raise _refus(chemin, f"TIFF de type {p.photometric.name} non pris en charge")
        icc = p.tags[TAG_ICC].value if TAG_ICC in p.tags else None
        ppp = None
        if "XResolution" in p.tags:
            x = p.tags["XResolution"].value
            v = x[0] / x[1] if isinstance(x, tuple) and x[1] else float(x if not isinstance(x, tuple) else 0)
            unite = p.tags["ResolutionUnit"].value if "ResolutionUnit" in p.tags else 2
            if v and int(unite) in (2, 3):
                ppp = float(v) * (2.54 if int(unite) == 3 else 1.0)
        orientation = int(p.tags[TAG_ORIENTATION].value) if TAG_ORIENTATION in p.tags else None
        return _Brut(np.ascontiguousarray(a), canaux, "TIFF", bits, bytes(icc) if icc else None, ppp, orientation)


# --- Normalisation ------------------------------------------------------------------

def orienter(a: np.ndarray, orientation: int | None) -> np.ndarray:
    """Applique l'orientation EXIF (1 à 8) aux deux premiers axes."""
    o = orientation or 1
    if o == 2:
        a = a[:, ::-1]
    elif o == 3:
        a = a[::-1, ::-1]
    elif o == 4:
        a = a[::-1]
    elif o == 5:
        a = np.swapaxes(a, 0, 1)
    elif o == 6:
        a = np.swapaxes(a, 0, 1)[:, ::-1]
    elif o == 7:
        a = np.swapaxes(a, 0, 1)[::-1, ::-1]
    elif o == 8:
        a = np.swapaxes(a, 0, 1)[::-1]
    return np.ascontiguousarray(a)


def _vers_float(a: np.ndarray) -> np.ndarray:
    if a.dtype == bool:
        return a.astype(np.float32)
    if a.dtype.kind == "u":
        return a.astype(np.float32) / np.float32(np.iinfo(a.dtype).max)
    if a.dtype.kind == "i":
        return np.clip(a.astype(np.float32) / 65535.0, 0.0, 1.0)
    return np.clip(a.astype(np.float32), 0.0, 1.0)


def description_icc(icc: bytes) -> str:
    try:
        return ImageCms.getProfileDescription(ImageCms.ImageCmsProfile(_io.BytesIO(icc))).strip()
    except Exception:  # noqa: BLE001
        return "illisible"


def est_srgb(icc: bytes) -> bool:
    return "srgb" in description_icc(icc).lower()


def _transformation(icc: bytes, mode: str):
    src = ImageCms.ImageCmsProfile(_io.BytesIO(icc))
    dst = ImageCms.createProfile("sRGB")
    return ImageCms.buildTransform(src, dst, mode, "RGB", renderingIntent=ImageCms.Intent.RELATIVE_COLORIMETRIC)


# Colorants sRGB adaptés à D50 (profil sRGB de LittleCMS), pour XYZ D50 → sRGB linéaire.
_SRGB_D50 = np.array([[0.4360747, 0.3850649, 0.1430804],
                      [0.2225045, 0.7168786, 0.0606169],
                      [0.0139322, 0.0971045, 0.7141733]])


def _balises(icc: bytes) -> dict[bytes, bytes]:
    n = struct.unpack(">I", icc[128:132])[0]
    out = {}
    for k in range(n):
        sig, off, taille = struct.unpack(">4sII", icc[132 + 12 * k : 144 + 12 * k])
        out[sig] = icc[off : off + taille]
    return out


def _courbe(b: bytes):
    """Fonction de linéarisation d'une balise `curv` ou `para` (float [0,1] → [0,1])."""
    typ = b[:4]
    if typ == b"curv":
        n = struct.unpack(">I", b[8:12])[0]
        if n == 0:
            return lambda x: x
        if n == 1:
            g = struct.unpack(">H", b[12:14])[0] / 256.0
            return lambda x: np.power(x, g)
        t = np.frombuffer(b[12 : 12 + 2 * n], ">u2").astype(np.float64) / 65535.0
        xs = np.linspace(0.0, 1.0, n)
        return lambda x: np.interp(x, xs, t)
    if typ == b"para":
        fn = struct.unpack(">H", b[8:10])[0]
        nb = {0: 1, 1: 3, 2: 4, 3: 5, 4: 7}[fn]
        p = [v / 65536.0 for v in struct.unpack(f">{nb}i", b[12 : 12 + 4 * nb])]
        g = p[0]
        if fn == 0:
            return lambda x: np.power(x, g)
        if fn == 1:
            a, bb = p[1], p[2]
            return lambda x: np.where(x >= -bb / a, np.power(np.maximum(a * x + bb, 0), g), 0.0)
        if fn == 2:
            a, bb, c = p[1], p[2], p[3]
            return lambda x: np.where(x >= -bb / a, np.power(np.maximum(a * x + bb, 0), g) + c, c)
        if fn == 3:
            a, bb, c, d = p[1:5]
            return lambda x: np.where(x >= d, np.power(np.maximum(a * x + bb, 0), g), c * x)
        a, bb, c, d, e, f = p[1:7]
        return lambda x: np.where(x >= d, np.power(np.maximum(a * x + bb, 0), g) + e, c * x + f)
    raise ValueError(f"courbe ICC de type {typ!r} non prise en charge")


def matrice_courbes(icc: bytes):
    """(matrice RGB→XYZ D50, 3 courbes) d'un profil RGB matrice + courbes, sinon None."""
    try:
        if icc[16:20] != b"RGB ":
            return None
        t = _balises(icc)
        if not all(k in t for k in (b"rXYZ", b"gXYZ", b"bXYZ", b"rTRC", b"gTRC", b"bTRC")):
            return None
        cols = [np.array(struct.unpack(">3i", t[k][8:20]), np.float64) / 65536.0 for k in (b"rXYZ", b"gXYZ", b"bXYZ")]
        return np.stack(cols, 1), [_courbe(t[k]) for k in (b"rTRC", b"gTRC", b"bTRC")]
    except (struct.error, ValueError, KeyError):
        return None


def _encoder_srgb(lin: np.ndarray) -> np.ndarray:
    lin = np.clip(lin, 0.0, 1.0)
    return np.where(lin <= 0.0031308, 12.92 * lin, 1.055 * np.power(lin, 1 / 2.4) - 0.055)


def _convertir_matrice(rgb: np.ndarray, m: np.ndarray, courbes, bande: int = 512) -> np.ndarray:
    passage = np.linalg.inv(_SRGB_D50) @ m  # RGB linéaire source → sRGB linéaire
    out = np.empty_like(rgb)
    for y0 in range(0, rgb.shape[0], bande):
        x = rgb[y0 : y0 + bande].astype(np.float64)
        lin = np.stack([courbes[k](x[..., k]) for k in range(3)], -1)
        out[y0 : y0 + bande] = _encoder_srgb(lin @ passage.T)
    return out


def _table_3d(transfo) -> np.ndarray:
    v = np.arange(0, 256, PAS_LUT, dtype=np.uint8)
    n = len(v)
    r, g, b = np.meshgrid(v, v, v, indexing="ij")
    grille = np.stack([r, g, b], -1).reshape(n * n, n, 3)
    sortie = ImageCms.applyTransform(Image.fromarray(grille, "RGB"), transfo)
    return np.asarray(sortie, np.float32).reshape(n, n, n, 3) / 255.0


def _interpoler_3d(img: np.ndarray, lut: np.ndarray, bande: int = 256) -> np.ndarray:
    """Interpolation trilinéaire de `lut` (n×n×n×3) pour `img` float [0,1], par bandes de lignes."""
    n = lut.shape[0]
    pas = PAS_LUT / 255.0
    out = np.empty_like(img)
    for y0 in range(0, img.shape[0], bande):
        x = img[y0 : y0 + bande] / pas
        i = np.clip(np.floor(x).astype(np.int32), 0, n - 2)
        t = np.clip(x - i, 0.0, 1.0)
        ir, ig, ib = i[..., 0], i[..., 1], i[..., 2]
        tr, tg, tb = (t[..., k : k + 1] for k in range(3))
        acc = np.zeros(x.shape, np.float32)
        for dr in (0, 1):
            wr = tr if dr else 1 - tr
            for dg in (0, 1):
                wg = tg if dg else 1 - tg
                for db in (0, 1):
                    wb = tb if db else 1 - tb
                    acc += wr * wg * wb * lut[ir + dr, ig + dg, ib + db]
        out[y0 : y0 + bande] = acc
    return out


def convertir_srgb(rgb: np.ndarray, icc: bytes, huit_bits: bool, gris: np.ndarray | None = None) -> np.ndarray:
    """RGB float [0,1] dans l'espace `icc` → sRGB. `gris` : canal unique d'un profil de gris."""
    if gris is not None:
        rampe = np.arange(256, dtype=np.uint8)[None, :]
        t = ImageCms.applyTransform(Image.fromarray(rampe, "L"), _transformation(icc, "L"))
        table = np.asarray(t, np.float32)[0] / 255.0  # 256 × 3
        x = gris * 255.0
        return np.stack([np.interp(x, np.arange(256), table[:, k]) for k in range(3)], -1).astype(np.float32)
    transfo = _transformation(icc, "RGB")
    if huit_bits:
        im = Image.fromarray(np.clip(np.rint(rgb * 255), 0, 255).astype(np.uint8), "RGB")
        return np.asarray(ImageCms.applyTransform(im, transfo), np.float32) / 255.0
    mc = matrice_courbes(icc)
    if mc is not None:
        return _convertir_matrice(rgb, *mc)
    return _interpoler_3d(rgb, _table_3d(transfo))


def ouvrir_source(chemin: Path) -> SourceLue:
    """Charge une source en RGB sRGB float32 [0,1], avec ses infos. Ne modifie jamais le fichier."""
    chemin = Path(chemin)
    b = _lire_tiff(chemin) if chemin.suffix.lower() in EXTENSIONS_TIFF else _lire_pil(chemin)
    av: list[str] = []
    a = orienter(b.donnees, b.orientation)
    alpha_ignore = b.canaux in ("LA", "RGBA")
    if alpha_ignore:
        a = a[..., :-1] if b.canaux == "RGBA" else a[..., 0]
        av.append("canal alpha de la source ignoré")
    gris = b.canaux in ("L", "LA")
    f = _vers_float(a)
    huit_bits = a.dtype == np.uint8 or a.dtype == bool
    icc_desc = description_icc(b.icc) if b.icc else None
    converti = False
    if b.icc and not est_srgb(b.icc):
        try:
            f = convertir_srgb(f, b.icc, huit_bits, gris=f if gris else None)
            converti = True
        except (ImageCms.PyCMSError, OSError, ValueError) as e:
            av.append(f"profil ICC « {icc_desc} » non converti ({e}) : image lue comme sRGB")
    if f.ndim == 2:
        f = np.repeat(f[..., None], 3, axis=2)
    infos = {
        "format": b.format,
        "bits": b.bits,
        "canaux": b.canaux,
        "icc": icc_desc,
        "icc_converti_srgb": converti,
        "ppp_declare": round(b.ppp, 3) if b.ppp else None,
        "orientation_exif": b.orientation,
        "alpha_ignore": alpha_ignore,
        "dimensions": [int(f.shape[1]), int(f.shape[0])],
    }
    return SourceLue(np.ascontiguousarray(f, dtype=np.float32), infos, av)
