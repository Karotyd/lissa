"""Planche-contact avant/après, zooms 1:1 des zones témoins, métriques.

Tout ce qui est montré ou mesuré passe par `composer(...)`, jamais par le master brut.
"""

from __future__ import annotations

import json
from functools import lru_cache
from pathlib import Path

import numpy as np
import yaml
from PIL import Image, ImageDraw, ImageFont

from lissa.couleur import vers_u8
from lissa.etapes import recadrage
from lissa.fond import composer, couleur_fond
from lissa.io import Master, lire_source, lister_sources
from lissa.config import Reglages
from lissa.metriques import controle
from lissa.mise_en_page import MiseEnPage, mettre_en_page

HAUTEUR_VIGNETTE = 760
COULEUR_TEXTE = (20, 20, 20)
COULEUR_ALERTE = (200, 0, 0)
FOND_PLANCHE = (128, 128, 128)
GRIS_CADRE = (235, 235, 235)
GAIN_ECARTS = 8.0  # contraste exagéré des écarts au fond
ZONES_DEFAUT = Path("tests/zones_temoins.yaml")

# Polices TrueType avec Δ, → et — ; sinon police par défaut et texte ramené à l'ASCII.
POLICES = ("DejaVuSans.ttf", "arial.ttf", "segoeui.ttf")
_ASCII = str.maketrans({"Δ": "d", "→": "->", "—": "-", "·": "|", "≈": "~", "×": "x"})


@lru_cache(maxsize=None)
def _police(taille: int) -> tuple[ImageFont.ImageFont | ImageFont.FreeTypeFont, bool]:
    """(police, unicode) : unicode = False si l'on a dû prendre la police par défaut."""
    for nom in POLICES:
        try:
            return ImageFont.truetype(nom, taille), True
        except OSError:
            continue
    try:
        return ImageFont.load_default(size=taille), False
    except TypeError:  # Pillow ancien
        return ImageFont.load_default(), False


def _ecrire(d: ImageDraw.ImageDraw, xy, s: str, taille: int, fill=COULEUR_TEXTE) -> float:
    p, unicode = _police(taille)
    if not unicode:
        s = s.translate(_ASCII)
    d.text(xy, s, fill=fill, font=p)
    return d.textlength(s, font=p)


def _point_noir(master: Master) -> float | None:
    return (master.meta.get("reglages") or {}).get("point_noir")


def composition(master: Master, fond: str) -> np.ndarray:
    """La composition affichée et mesurée (point noir du master compris)."""
    return composer(master, fond, _point_noir(master))


def _vignette(img: np.ndarray, hauteur: int) -> Image.Image:
    im = Image.fromarray(vers_u8(img) if img.dtype != np.uint8 else img)
    w, h = im.size
    return im.resize((max(1, round(w * hauteur / h)), hauteur), Image.Resampling.LANCZOS)


def carte_ecarts(compo: np.ndarray, fond_rgb, hauteur: int) -> Image.Image:
    """Écart au fond, contraste ×8, réduit par **maximum** (un pixel isolé reste visible).

    Blanc = pixel exactement égal au fond ; tout reste (liseré, voile, tache) apparaît en gris.
    """
    ecart = np.abs(vers_u8(compo).astype(np.int16) - vers_u8(np.asarray(fond_rgb, np.float32)).astype(np.int16))
    e = ecart.max(axis=2).astype(np.float32) / 255.0
    h, w = e.shape
    k = max(1, int(np.ceil(h / hauteur)))
    hh, ww = -(-h // k) * k, -(-w // k) * k
    p = np.zeros((hh, ww), np.float32)
    p[:h, :w] = e
    p = p.reshape(hh // k, k, ww // k, k).max(axis=(1, 3))
    g = 1.0 - np.clip(p * GAIN_ECARTS, 0, 1)
    return _vignette(np.repeat(g[..., None], 3, 2), hauteur)


def trouver_source(master: Master, dossier_source: Path | None,
                   dossier_masters: Path | None = None) -> Path | None:
    """Source d'un master : par son nom dans `dossier_source`, puis `source_rel` (relatif au dossier
    des masters), puis l'ancien `source` absolu (masters d'avant l'étape 27, lu, jamais réécrit)."""
    if dossier_source is not None and dossier_source.is_dir():
        for p in lister_sources(dossier_source):  # images seulement (pas un .xml homonyme)
            if p.stem == master.nom:
                return p
    rel = master.meta.get("source_rel")
    if rel and dossier_masters is not None and (p := dossier_masters / rel).is_file():
        return p
    s = master.meta.get("source")
    if s and Path(s).is_file():
        return Path(s)
    return None


def source_alignee(master: Master, dossier_source: Path | None,
                   dossier_masters: Path | None = None) -> np.ndarray | None:
    p = trouver_source(master, dossier_source, dossier_masters)
    if p is None:
        return None
    geo = recadrage.Geometrie.depuis_dict(master.meta.get("geometrie", {}))
    return recadrage.appliquer(lire_source(p), geo)


def avertissements_controle(ctrl: dict) -> list[str]:
    av = []
    if ctrl["fond_exact_strict"] < 1.0:
        av.append(f"fond {ctrl['fond']} non uniforme")
    if ctrl["bord_px_non_fond"] > 200:
        av.append(f"liseré possible ({ctrl['fond']}) : {ctrl['bord_px_non_fond']} px de bord")
    return av


def mise_en_page_a3(master: Master, r: Reglages) -> MiseEnPage:
    """Mise en page A3, le plus grand format : s'il n'y a pas d'agrandissement excessif en A3, il n'y en a nulle part."""
    h, w = master.alpha.shape
    return mettre_en_page(w, h, "A3", r, ppp_reel=master.meta.get("ppp_reel"))


def _pastille(d: ImageDraw.ImageDraw, x: float, y: int, hexa: str, libelle: str) -> float:
    d.rectangle((x, y, x + 26, y + 24), fill=hexa, outline=(60, 60, 60))
    return x + 34 + _ecrire(d, (x + 34, y + 3), f"{libelle} {hexa}", 16) + 18


def ligne_planche(master: Master, source: np.ndarray | None, fonds: list[str], ctrls: dict[str, dict],
                  compos: dict[str, np.ndarray] | None = None, avertissements: list[str] | None = None,
                  a3: MiseEnPage | None = None) -> Image.Image:
    """Une ligne : source | fonds… | écarts au premier fond (×8)."""
    H = HAUTEUR_VIGNETTE
    compos = compos or {f: composition(master, f) for f in fonds}
    vignettes: list[tuple[str, Image.Image]] = []
    if source is not None:
        vignettes.append(("source", _vignette(source, H)))
    for f in fonds:
        vignettes.append((f"fond {f}", _vignette(compos[f], H)))
    if fonds:
        f0 = fonds[0]
        vignettes.append((f"écarts au fond {f0} ×{GAIN_ECARTS:g}",
                          carte_ecarts(compos[f0], couleur_fond(f0, master), H)))
    marge, entete, pied = 16, 92, 30
    largeur = sum(v.width for _, v in vignettes) + marge * (len(vignettes) + 1)
    im = Image.new("RGB", (largeur, entete + H + pied + marge), GRIS_CADRE)
    d = ImageDraw.Draw(im)

    # Ligne 1 : nom + pastilles (cible du Couleur-vers-alpha, fond crème).
    x = marge + _ecrire(d, (marge, 8), master.nom, 22) + 24
    pap = master.meta.get("papier", {})
    if pap.get("hex"):
        x = _pastille(d, x, 8, pap["hex"], "papier (cible C2A)")
    creme = (pap.get("creme") or {}).get("hex")
    if creme:
        _pastille(d, x, 8, creme, "crème")

    # Ligne 2 : stats du master et contrôles des compositions.
    st = master.meta.get("stats", {})
    info = (f"aplat ΔL grille {st.get('aplat_ecart_grille_L_avant', '?')} → {st.get('aplat_ecart_grille_L_apres', '?')}"
            f"   ·   taches {st.get('taches_supprimees', '?')} ({st.get('taches_par_dm2', '?')}/dm²)"
            f"   ·   couverture papier {st.get('couverture_papier', 0):.0%}")
    if a3 is not None:
        info += f"   ·   A3 ×{a3.agrandissement:.2f} (échelle {a3.echelle:.2f})"
    for f in fonds:
        c = ctrls[f]
        info += f"   ·   {f} : fond exact {c['fond_exact_hors_encre']:.2%}, bord {c['bord_px_non_fond']} px"
    _ecrire(d, (marge, 40), info, 16)

    # Ligne 3 : avertissements.
    av = avertissements if avertissements is not None else list(master.meta.get("avertissements", []))
    _ecrire(d, (marge, 64), " · ".join(av) if av else "aucun avertissement", 16,
            COULEUR_ALERTE if av else (0, 120, 0))

    x = marge
    for libelle, v in vignettes:
        im.paste(v, (x, entete))
        _ecrire(d, (x, entete + H + 6), libelle, 16)
        x += v.width + marge
    return im


def assembler(lignes: list[Image.Image]) -> Image.Image:
    w = max(l.width for l in lignes)
    h = sum(l.height for l in lignes) + 4 * (len(lignes) - 1)
    out = Image.new("RGB", (w, h), FOND_PLANCHE)
    y = 0
    for l in lignes:
        out.paste(l, (0, y))
        y += l.height + 4
    return out


def zones_pour(master: Master, zones: dict) -> list[dict]:
    for cle, liste in zones.items():
        if master.nom == str(cle) or master.nom.endswith(f"_{cle}"):
            return liste or []
    return []


def zooms(master: Master, source: np.ndarray | None, fonds: list[str], zones: list[dict], dossier: Path,
          compos: dict[str, np.ndarray] | None = None, max_cote: int | None = None) -> list[Path]:
    """Zooms 1:1 (sauf `max_cote`) : source | fonds… | alpha, un fichier par zone."""
    sorties = []
    h, w = master.alpha.shape
    compos = compos or {f: composition(master, f) for f in fonds}
    for z in zones:
        x0, y0, x1, y1 = z["boite"]
        X0, Y0, X1, Y1 = int(x0 * w), int(y0 * h), int(x1 * w), int(y1 * h)
        s = min(1.0, max_cote / max(X1 - X0, Y1 - Y0)) if max_cote else 1.0
        panneaux = []
        if source is not None:
            panneaux.append(("source", source[Y0:Y1, X0:X1]))
        for f in fonds:
            panneaux.append((f, compos[f][Y0:Y1, X0:X1]))
        panneaux.append(("alpha (noir = opaque)", np.repeat((1 - master.alpha[Y0:Y1, X0:X1])[..., None], 3, 2)))
        ims = [(l, _vignette(p, max(1, round((Y1 - Y0) * s)))) for l, p in panneaux]
        largeur = sum(i.width for _, i in ims) + 8 * (len(ims) + 1)
        haut = 58
        out = Image.new("RGB", (largeur, ims[0][1].height + haut + 8), GRIS_CADRE)
        d = ImageDraw.Draw(out)
        echelle = "1:1" if s == 1.0 else f"×{s:.2f}"
        _ecrire(d, (8, 6), f"{master.nom} — {z['nom']} ({echelle})", 18)
        x = 8
        for l, i in ims:
            out.paste(i, (x, haut))
            _ecrire(d, (x, 34), l, 16)
            x += i.width + 8
        p = dossier / f"{master.nom}__{z['nom']}.png"
        p.parent.mkdir(parents=True, exist_ok=True)
        out.save(p)
        sorties.append(p)
    return sorties


def charger_zones(chemin: Path | None) -> dict:
    """Zones témoins ; sans chemin, `tests/zones_temoins.yaml` s'il existe."""
    if chemin is None:
        chemin = ZONES_DEFAUT
    if not chemin.is_file():
        return {}
    return yaml.safe_load(chemin.read_text(encoding="utf-8")) or {}


def ecrire_metriques(chemin: Path, donnees: dict) -> None:
    """Fusionne dans `metriques.json` (une entrée par planche, les autres sont gardées)."""
    chemin.parent.mkdir(parents=True, exist_ok=True)
    ancien = {}
    if chemin.is_file():
        try:
            ancien = json.loads(chemin.read_text(encoding="utf-8"))
        except json.JSONDecodeError:
            ancien = {}
    ancien.update(donnees)
    chemin.write_text(json.dumps(ancien, ensure_ascii=False, indent=2), encoding="utf-8")


def controles(master: Master, fonds: list[str], compos: dict[str, np.ndarray] | None = None) -> dict[str, dict]:
    compos = compos or {}
    return {f: controle(master, f, compos.get(f)) for f in fonds}
