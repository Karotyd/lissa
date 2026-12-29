"""Liste et lecture des sources (détails dans `lissa.sources`), écriture/relecture des masters RGBA 16 bits."""

from __future__ import annotations

import hashlib
import json
import os
import re
from functools import cache
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import tifffile
from PIL import Image, ImageCms

from lissa.config import TOLERANCE_RETOUCHE_S
from lissa.couleur import vers_u16
from lissa.sources import EXTENSIONS_SOURCE, ouvrir_source  # noqa: F401  (réexporté)


@dataclass
class Master:
    rgb: np.ndarray  # HxWx3 float32 [0,1], couleur d'encre (non prémultipliée)
    alpha: np.ndarray  # HxW float32 [0,1]
    meta: dict = field(default_factory=dict)  # contenu de NOM.json
    avertissements: list[str] = field(default_factory=list)  # relecture (ex. taille ≠ `dimensions`)

    @property
    def nom(self) -> str:
        return self.meta.get("nom", "")

    @property
    def papier_srgb(self) -> tuple[float, float, float]:
        return tuple(self.meta["papier"]["srgb"])  # type: ignore[return-value]

    @property
    def creme_srgb(self) -> tuple[float, float, float]:
        """Couleur du fond `creme` ; repli sur la couleur papier pour les anciens masters."""
        creme = self.meta.get("papier", {}).get("creme")
        return tuple(creme["srgb"]) if creme else self.papier_srgb  # type: ignore[return-value]


def lister_sources(dossier: Path) -> list[Path]:
    if dossier.is_file():
        return [dossier]
    return sorted(p for p in dossier.iterdir() if p.is_file() and p.suffix.lower() in EXTENSIONS_SOURCE)


def lire_source(chemin: Path) -> np.ndarray:
    """Charge une image source en RGB sRGB float32 [0,1] (voir `ouvrir_source`). Ne modifie jamais le fichier."""
    return ouvrir_source(chemin).image


def collisions_sources(sources: list[Path]) -> dict[str, list[Path]]:
    """Noms portés par plusieurs sources (ex. `0259.jp2` et `0259.jpg`) : un master par nom."""
    par_nom: dict[str, list[Path]] = {}
    for p in sources:
        par_nom.setdefault(p.stem, []).append(p)
    return {n: ps for n, ps in par_nom.items() if len(ps) > 1}


def chemin_relatif(cible: Path, base: Path) -> str | None:
    """Chemin de `cible` relatif au dossier `base` (barres obliques), None si autre disque.

    Écrit dans les fichiers à la place d'un chemin absolu (étape 27) : l'ensemble reste
    lisible après le déplacement du projet ou des données.
    """
    try:
        return Path(os.path.relpath(Path(cible).resolve(), Path(base).resolve())).as_posix()
    except ValueError:  # Windows : autre lecteur
        return None


def nom_source(meta: dict) -> str | None:
    """Nom du fichier source d'un master (`source_nom`, sinon dernier élément de l'ancien `source`)."""
    if meta.get("source_nom"):
        return meta["source_nom"]
    s = meta.get("source")
    return Path(str(s).replace("\\", "/")).name if s else None


def numero_page(nom: str) -> int | None:
    m = re.search(r"_(\d+)$", nom)
    return int(m.group(1)) if m else None


@cache
def profil_srgb() -> bytes:
    """Profil sRGB (LittleCMS). Mis en cache : son en-tête contient la date de création."""
    return ImageCms.ImageCmsProfile(ImageCms.createProfile("sRGB")).tobytes()


def chemins_master(dossier: Path, nom: str) -> tuple[Path, Path]:
    return dossier / f"{nom}.tif", dossier / f"{nom}.json"


def ecrire_master(dossier: Path, master: Master) -> tuple[Path, Path]:
    dossier.mkdir(parents=True, exist_ok=True)
    tif, js = chemins_master(dossier, master.nom)
    rgba = np.concatenate([master.rgb, master.alpha[..., None]], axis=2)
    ppp = float(master.meta.get("ppp_reel", 300))
    description = json.dumps(
        {
            "logiciel": "lissa",
            "version": master.meta.get("version"),
            "source": nom_source(master.meta),
            "page": master.meta.get("page"),
            "papier_srgb": master.meta.get("papier", {}).get("hex"),
            "alpha": "non premultiplie",
            "reglages": master.meta.get("reglages"),
        },
        ensure_ascii=False,
    )
    tmp = tif.with_suffix(".tif.tmp")
    tifffile.imwrite(
        tmp,
        vers_u16(rgba),
        photometric="rgb",
        extrasamples=["unassalpha"],
        compression="zlib",
        predictor=True,
        iccprofile=profil_srgb(),
        description=description,
        resolution=(ppp, ppp),
        resolutionunit="INCH",
        software="lissa",
        metadata=None,
    )
    # Les deux fichiers sont écrits en .tmp, puis renommés : un master
    # interrompu ne laisse jamais un .tif neuf à côté d'un ancien .json.
    # Empreinte du .tif écrit par LISSA : un .tif qui en diffère a été retouché (étape 22).
    master.meta["tif_sha256"] = empreinte(tmp)
    tmp_js = js.with_suffix(".json.tmp")
    tmp_js.write_text(json.dumps(master.meta, ensure_ascii=False, indent=2), encoding="utf-8")
    tmp.replace(tif)
    tmp_js.replace(js)
    # Empreinte gardée pour le .tif renommé (la liste de l'interface le relit aussitôt, étape 29).
    st = tif.stat()
    _empreintes[(str(tif.resolve()), st.st_size, st.st_mtime_ns)] = master.meta["tif_sha256"]
    return tif, js


def master_existe(dossier: Path, nom: str) -> bool:
    """Un master n'est complet que si le .tif et le .json existent tous deux."""
    return all(p.is_file() for p in chemins_master(dossier, nom))


_empreintes: dict[tuple[str, int, int], str] = {}


def empreinte(chemin: Path) -> str:
    """SHA-256 d'un fichier (gardé en mémoire tant que sa taille et sa date ne changent pas)."""
    st = chemin.stat()
    cle = (str(chemin.resolve()), st.st_size, st.st_mtime_ns)
    if cle not in _empreintes:
        h = hashlib.sha256()
        with open(chemin, "rb") as f:
            while bloc := f.read(1 << 20):
                h.update(bloc)
        _empreintes[cle] = h.hexdigest()
    return _empreintes[cle]


def etat_master(dossier: Path, nom: str) -> str:
    """`absent` | `incomplet` (.tif ou .json seul, ou .json illisible) | `lissa` | `retouche`.

    Retouché : empreinte du .tif différente de `tif_sha256` (NOM.json). Ancien master sans
    empreinte : .tif plus récent que le .json de plus de `TOLERANCE_RETOUCHE_S`. Lecture seule.
    """
    tif, js = chemins_master(dossier, nom)
    presents = tif.is_file(), js.is_file()
    if not any(presents):
        return "absent"
    if not all(presents):
        return "incomplet"
    try:
        note = json.loads(js.read_text(encoding="utf-8")).get("tif_sha256")
    except (OSError, ValueError, AttributeError):
        return "incomplet"
    if note:
        return "lissa" if empreinte(tif) == note else "retouche"
    ecart = tif.stat().st_mtime - js.stat().st_mtime
    return "retouche" if ecart > TOLERANCE_RETOUCHE_S else "lissa"


def lire_master(dossier_ou_tif: Path, nom: str | None = None) -> Master:
    if nom is None:
        tif = dossier_ou_tif
        js = tif.with_suffix(".json")
    else:
        tif, js = chemins_master(dossier_ou_tif, nom)
    # Première page seulement : GIMP ajoute une vignette 8 bits en 2e page.
    with tifffile.TiffFile(tif) as t:
        page = t.pages[0]
        try:
            a = page.asarray()
        except ValueError as e:
            raise ValueError(
                f"{tif} : compression {page.compression.name} non lisible ({e}). "
                "Réenregistrer le TIFF sans compression ou en Deflate."
            ) from None
        associe = tifffile.EXTRASAMPLE.ASSOCALPHA in tuple(page.extrasamples or ())
    if a.ndim != 3 or a.shape[2] != 4:
        raise ValueError(f"{tif} : master RGBA attendu, forme {a.shape}")
    a = a.astype(np.float32) / (65535.0 if a.dtype == np.uint16 else 255.0)
    rgb, alpha = a[..., :3], a[..., 3]
    if associe:
        # Alpha prémultiplié (GIMP, « Enregistrer les valeurs de couleur des pixels transparents » décoché).
        rgb = np.divide(rgb, alpha[..., None], out=np.zeros_like(rgb), where=alpha[..., None] > 0)
        rgb = np.clip(rgb, 0.0, 1.0)
    meta = json.loads(js.read_text(encoding="utf-8")) if js.is_file() else {"nom": tif.stem}
    av = [msg] if (msg := avertissement_dimensions(meta, alpha.shape)) else []
    return Master(rgb=np.ascontiguousarray(rgb), alpha=np.ascontiguousarray(alpha), meta=meta, avertissements=av)


def avertissement_dimensions(meta: dict, forme: tuple[int, ...]) -> str | None:
    """Master retouché à une autre taille que celle notée dans NOM.json (`dimensions` = [w, h]).

    Avertissement seul (décision 3 du 22/11) : `ppp_reel` reste celui de NOM.json. La taille
    imprimée n'en dépend pas (la planche remplit la zone utile) ; l'échelle notée (rapport.json,
    planche-contact) est fausse si l'image a été redimensionnée, juste si elle a seulement été recadrée.
    """
    dims = meta.get("dimensions")
    if not dims or len(dims) != 2:
        return None
    h, w = forme[:2]
    w0, h0 = (int(v) for v in dims)
    if (w, h) == (w0, h0):
        return None
    return (f"master de {w} × {h} px au lieu de {w0} × {h0} px (NOM.json) : redimensionné ou recadré ? "
            f"ppp_reel {meta.get('ppp_reel')} gardé : l'échelle notée est fausse si l'image a été redimensionnée, "
            "juste si elle a seulement été recadrée (la taille imprimée n'en dépend pas)")


def lister_masters(dossier: Path) -> list[Path]:
    return sorted(p for p in dossier.glob("*.tif") if p.with_suffix(".json").is_file())


def ecrire_png(chemin: Path, img: np.ndarray, max_cote: int | None = None) -> None:
    """Image de contrôle (RGB ou niveaux de gris, float [0,1] ou uint8)."""
    chemin.parent.mkdir(parents=True, exist_ok=True)
    if img.dtype != np.uint8:
        img = np.clip(np.rint(img * 255), 0, 255).astype(np.uint8)
    im = Image.fromarray(img)
    if max_cote and max(im.size) > max_cote:
        im.thumbnail((max_cote, max_cote), Image.Resampling.LANCZOS)
    im.save(chemin, optimize=False, compress_level=3)
