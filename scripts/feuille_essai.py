"""Feuille d'essai A4 des tons d'export (étape 14c).

Zones témoins (par défaut 0403 `fig3_WM_81` et 0331 `pollen_fig9`) **à l'échelle du tirage A4**,
en plusieurs variantes de tons côte à côte, chacune étiquetée, sur une seule page A4 portrait.

Chaque vignette passe par le même chemin que l'export : `composer` → `corriger_tons` (sur toute la
planche : le percentile du point noir est celui de la planche) → redimensionnement à la taille A4
de `mettre_en_page` → 8 bits, puis recadrage de la zone. La vignette neutre est donc identique,
pixel pour pixel, au même recadrage de l'export A4. Les zones trop grandes pour une case sont
recadrées autour de leur centre.

    uv run python scripts/feuille_essai.py [--fond blanc] [--variante "eclaircir=0.26,noir=0.1" ...]
        [--zone 0403:fig3_WM_81 ...] [-o exports/essais]

Sorties : `essai_tons_A4_<fond>.pdf`, `.tif` et `.json` (disposition, variantes, contrôles).
"""

from __future__ import annotations

import argparse
import json
import math
import sys
from dataclasses import dataclass, field
from datetime import date
from pathlib import Path
from types import SimpleNamespace

import cv2
import numpy as np
import tifffile
from PIL import Image, ImageDraw, ImageFont

from lissa.couleur import vers_u8
from lissa.export import chemin_export, ecrire_pdf, ecrire_tiff, nom_fond, redimensionner
from lissa.fond import composer, corriger_tons, couleur_fond, valider_fond, valider_tons
from lissa.io import Master, lire_master  # noqa: F401
from lissa.mise_en_page import FORMATS_MM, mettre_en_page, mm_vers_px
from lissa.preview import charger_zones
from lissa.rapport import console  # stdout en UTF-8 (console Windows)
from lissa.reglages import charger

RACINE = Path(__file__).resolve().parent.parent
MASTERS = RACINE / "masters"
REGLAGES = RACINE / "reglages"
EXPORTS = RACINE / "exports"
PPP = 300.0

# Variantes validées le 20/11 : (éclaircissement, point noir en %).
VARIANTES_DEFAUT = [(0.0, None), (0.26, None), (0.4, None), (0.0, 0.1), (0.26, 0.1), (0.4, 0.1)]
ZONES_DEFAUT = ["0403:fig3_WM_81", "0331:pollen_fig9"]

# Disposition (mm).
MARGE_MM = 10.0
GOUTTIERE_MM = 5.0
TITRE_MM = 9.0  # en-tête de la page
BLOC_TITRE_MM = 7.0  # nom de la planche et de la zone
ETIQUETTE_MM = 6.0  # réglages sous chaque vignette
ESPACE_BLOC_MM = 6.0
COLONNES = 3
ENCRE_TEXTE = (40, 40, 40)


@dataclass
class Variante:
    eclaircir: float = 0.0
    point_noir: float | None = None

    @property
    def etiquette(self) -> str:
        morceaux = []
        if self.eclaircir:
            morceaux.append(f"éclaircie {_fr(self.eclaircir)}")
        if self.point_noir is not None:
            morceaux.append(f"noir {_fr(self.point_noir)} %")
        return " + ".join(morceaux) or "neutre (tirage 1)"

    def vers_dict(self) -> dict:
        return {"eclaircir": self.eclaircir, "point_noir": self.point_noir, "etiquette": self.etiquette}


@dataclass
class Vignette:
    image: np.ndarray  # uint8, recadrage de la page A4 rendue
    rect_page: tuple[int, int, int, int]  # x, y, w, h dans la page A4 de l'export
    variante: Variante


@dataclass
class Bloc:
    nom: str
    zone: str
    echelle: float  # px de page / px natifs
    fond_u8: tuple[int, int, int]  # fond de la planche (la crème varie d'une planche à l'autre)
    case_h: int = 0
    vignettes: list[Vignette] = field(default_factory=list)


def _fr(v: float) -> str:
    return f"{v:g}".replace(".", ",")


def lire_variante(texte: str) -> Variante:
    """`eclaircir=0.26,noir=0.1` ; `neutre` ; clés `eclaircir` / `e`, `noir` / `point_noir`."""
    v = Variante()
    t = texte.strip().lower()
    if t in ("", "neutre"):
        return v
    for morceau in t.split(","):
        cle, _, val = morceau.partition("=")
        cle = cle.strip()
        if cle in ("eclaircir", "e"):
            v.eclaircir = float(val)
        elif cle in ("noir", "point_noir"):
            v.point_noir = float(val)
        else:
            raise ValueError(f"variante « {texte} » : clé inconnue « {cle} »")
    valider_tons(v.eclaircir, v.point_noir)
    return v


def trouver_master(masters: Path, suffixe: str) -> Path:
    trouves = sorted(p for p in masters.glob("*.tif") if p.stem.endswith(suffixe))
    if len(trouves) != 1:
        raise ValueError(f"master « *{suffixe} » : {len(trouves)} trouvé(s) dans {masters}")
    return trouves[0]


def cases(nb_variantes: int, hauteurs_zones: list[int]) -> tuple[int, int, list[int]]:
    """Colonnes, largeur des cases et hauteur des cases de chaque bloc (px), pour une page A4.

    Chaque bloc reçoit la hauteur de sa zone si tout tient ; sinon la hauteur disponible est
    répartie au prorata des zones (les plus grandes seront recadrées).
    """
    pw, ph = (mm_vers_px(v, PPP) for v in FORMATS_MM["A4"])
    col = min(COLONNES, nb_variantes)
    lignes = math.ceil(nb_variantes / col)
    nb = len(hauteurs_zones)
    px = lambda mm: mm_vers_px(mm, PPP)  # noqa: E731
    w = (pw - 2 * px(MARGE_MM) - (col - 1) * px(GOUTTIERE_MM)) // col
    reste = (ph - 2 * px(MARGE_MM) - px(TITRE_MM) - nb * (px(BLOC_TITRE_MM) + px(ESPACE_BLOC_MM))
             - nb * lignes * (px(ETIQUETTE_MM) + px(GOUTTIERE_MM))) // lignes
    if w <= 0 or reste <= 0 or nb == 0:
        raise ValueError("trop de variantes ou de zones pour une page A4")
    total = sum(hauteurs_zones)
    hs = list(hauteurs_zones) if total <= reste else [int(h * reste / total) for h in hauteurs_zones]
    if min(hs) <= 0:
        raise ValueError("zone vide")
    return col, w, hs


def taille_zone_a4(chemin: Path, zone: dict, reglages: Path | None) -> tuple[int, int]:
    """Taille (px) de la zone à l'échelle du tirage A4, sans charger le master."""
    with tifffile.TiffFile(chemin) as t:
        h, w = t.pages[0].shape[:2]
    meta = json.loads(chemin.with_suffix(".json").read_text(encoding="utf-8"))
    r, _ = charger(chemin.stem, reglages)
    iw, ih = mettre_en_page(w, h, "A4", r, ppp_reel=meta.get("ppp_reel")).image_px
    x0, y0, x1, y1 = zone["boite"]
    return round(x1 * iw) - round(x0 * iw), round(y1 * ih) - round(y0 * ih)


def _decalage(profil: np.ndarray, n: int) -> int:
    """Début de la fenêtre de longueur `n` qui contient le plus d'encre (profil 1D d'alpha)."""
    if n >= len(profil):
        return 0
    c = np.concatenate([[0.0], np.cumsum(profil, dtype=np.float64)])
    sommes = c[n:] - c[:-n]
    meilleurs = np.flatnonzero(sommes >= sommes.max() - 1e-9)
    return int(meilleurs[len(meilleurs) // 2])  # à égalité, la fenêtre du milieu


def rect_zone(boite, image_px, case_w, case_h, alpha: np.ndarray | None = None) -> tuple[int, int, int, int]:
    """Zone (fractions de la planche) en px de la planche A4. Si elle dépasse la case, elle est
    recadrée là où il y a le plus d'encre (`alpha` natif de la planche), sinon autour de son centre."""
    iw, ih = image_px
    x0, y0, x1, y1 = boite
    zx0, zy0, zx1, zy1 = round(x0 * iw), round(y0 * ih), round(x1 * iw), round(y1 * ih)
    zw, zh = zx1 - zx0, zy1 - zy0
    w, h = min(zw, case_w), min(zh, case_h)
    if alpha is not None and (w < zw or h < zh):
        ah, aw = alpha.shape
        za = alpha[round(y0 * ah) : round(y1 * ah), round(x0 * aw) : round(x1 * aw)]
        za = cv2.resize(za, (zw, zh), interpolation=cv2.INTER_AREA)
        return zx0 + _decalage(za.sum(0), w), zy0 + _decalage(za.sum(1), h), w, h
    cx, cy = (zx0 + zx1) / 2, (zy0 + zy1) / 2
    x = int(min(max(round(cx - w / 2), 0), iw - w))
    y = int(min(max(round(cy - h / 2), 0), ih - h))
    return x, y, w, h


def rendre_bloc(m: Master, nom: str, zone: dict, fond: str, variantes: list[Variante], reglages: Path | None,
                case_w: int, case_h: int) -> Bloc:
    h, w = m.alpha.shape
    r, _ = charger(nom, reglages)
    mp = mettre_en_page(w, h, "A4", r, ppp_reel=m.meta.get("ppp_reel"))
    x, y, zw, zh = rect_zone(zone["boite"], mp.image_px, case_w, case_h, m.alpha)
    base = composer(m, fond)
    f8 = tuple(int(c) for c in vers_u8(np.asarray(couleur_fond(fond, m), np.float32)[None, None])[0, 0])
    bloc = Bloc(nom=nom, zone=zone["nom"], echelle=mp.agrandissement, fond_u8=f8, case_h=case_h)
    for v in variantes:
        planche = vers_u8(redimensionner(corriger_tons(base, m, fond, v.eclaircir, v.point_noir), *mp.image_px))
        px0, py0 = mp.position_px
        bloc.vignettes.append(Vignette(planche[y : y + zh, x : x + zw].copy(), (px0 + x, py0 + y, zw, zh), v))
        del planche
    return bloc


def _police(taille_px: int):
    """Police TrueType avec accents (Arial sous Windows, DejaVu ailleurs), sinon celle de Pillow."""
    for nom in ("arial.ttf", "DejaVuSans.ttf", "LiberationSans-Regular.ttf"):
        try:
            return ImageFont.truetype(nom, taille_px)
        except OSError:
            continue
    return ImageFont.load_default(size=taille_px)


def assembler(blocs: list[Bloc], fond_u8, col: int, case_w: int, titre: str) -> tuple[np.ndarray, list[tuple[int, int, int, int]], list[tuple[int, int, int, int]]]:
    """Page A4 au fond exact ; renvoie l'image, les rectangles des vignettes et ceux des textes."""
    pw, ph = (mm_vers_px(v, PPP) for v in FORMATS_MM["A4"])
    page = Image.new("RGB", (pw, ph), tuple(fond_u8))
    d = ImageDraw.Draw(page)
    px = lambda mm: mm_vers_px(mm, PPP)  # noqa: E731
    textes, rects = [], []

    def ecrire(xy, texte, taille):
        police = _police(taille)
        d.text(xy, texte, fill=ENCRE_TEXTE, font=police)
        x0, y0, x1, y1 = d.textbbox(xy, texte, font=police)
        textes.append((x0 - 2, y0 - 2, x1 - x0 + 4, y1 - y0 + 4))

    m = px(MARGE_MM)
    ecrire((m, m), titre, px(4.2))
    y = m + px(TITRE_MM)
    for b in blocs:
        case_h = b.case_h
        ecrire((m, y), f"{b.nom}  ·  zone {b.zone}  ·  échelle du tirage A4 (×{_fr(round(b.echelle, 3))})", px(3.4))
        y += px(BLOC_TITRE_MM)
        lignes = math.ceil(len(b.vignettes) / col)
        for i, vg in enumerate(b.vignettes):
            li, co = divmod(i, col)
            cx = m + co * (case_w + px(GOUTTIERE_MM))
            cy = y + li * (case_h + px(ETIQUETTE_MM) + px(GOUTTIERE_MM))
            vh, vw = vg.image.shape[:2]
            ox, oy = cx + (case_w - vw) // 2, cy + case_h - vh  # en bas de case, au-dessus de l'étiquette
            page.paste(Image.fromarray(vg.image), (ox, oy))
            rects.append((ox, oy, vw, vh))
            ecrire((cx, cy + case_h + px(1.0)), vg.variante.etiquette, px(3.0))
        y += lignes * (case_h + px(ETIQUETTE_MM) + px(GOUTTIERE_MM)) + px(ESPACE_BLOC_MM)
    return np.asarray(page), rects, textes


def controler(page: np.ndarray, fond_u8, rects, textes, blocs: list[Bloc], fond: str,
              exports: Path | None) -> dict:
    """Format A4 exact, fond exact hors vignettes et textes, neutre = recadrage de l'export A4."""
    pw, ph = (mm_vers_px(v, PPP) for v in FORMATS_MM["A4"])
    hors = np.ones(page.shape[:2], bool)
    for x, y, w, h in [*rects, *textes]:
        hors[max(y, 0) : y + h, max(x, 0) : x + w] = False
    c = {"page_a4_px": page.shape[:2] == (ph, pw),
         "fond_exact_hors_vignettes": bool(np.all(page[hors] == np.asarray(fond_u8, np.uint8)))}
    for b in blocs:
        for vg in b.vignettes:
            if vg.variante.eclaircir == 0.0 and vg.variante.point_noir is None and exports is not None:
                tif = chemin_export(exports, b.nom, "A4", fond, "tif")
                if tif.is_file():
                    x, y, w, h = vg.rect_page
                    c[f"{b.nom[-4:]}_neutre_identique_export_A4"] = bool(
                        np.array_equal(tifffile.imread(tif)[y : y + h, x : x + w], vg.image))
    return c


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    p.add_argument("--fond", default="blanc")
    p.add_argument("--variante", action="append", help="ex. « eclaircir=0.26,noir=0.1 » ou « neutre » (répétable)")
    p.add_argument("--zone", action="append", help="SUFFIXE:zone, ex. 0403:fig3_WM_81 (répétable)")
    p.add_argument("--masters", type=Path, default=MASTERS)
    p.add_argument("--reglages", type=Path, default=REGLAGES)
    p.add_argument("--exports", type=Path, default=EXPORTS, help="exports A4 pour le contrôle du neutre")
    p.add_argument("-o", "--sortie", type=Path, default=EXPORTS / "essais")
    a = p.parse_args(argv)

    try:
        fond = valider_fond(a.fond)
        variantes = [lire_variante(t) for t in a.variante] if a.variante else [Variante(e, n) for e, n in VARIANTES_DEFAUT]
        zdef = charger_zones(None)
        demandes = []
        for t in a.zone or ZONES_DEFAUT:
            suffixe, _, nom_zone = t.partition(":")
            zone = next((z for z in zdef.get(suffixe, []) if z["nom"] == nom_zone), None)
            if zone is None:
                raise ValueError(f"zone témoin inconnue : {t}")
            demandes.append((trouver_master(a.masters, suffixe), zone))
        col, case_w, hauteurs = cases(len(variantes), [taille_zone_a4(c, z, a.reglages)[1] for c, z in demandes])
    except ValueError as e:
        console.print(f"[red]{e}[/]")
        return 2

    blocs = []
    for (chemin, zone), case_h in zip(demandes, hauteurs):
        console.print(f"{chemin.stem} · {zone['nom']} …")
        m = lire_master(chemin)
        blocs.append(rendre_bloc(m, chemin.stem, zone, fond, variantes, a.reglages, case_w, case_h))
        del m
    f8 = blocs[0].fond_u8
    if any(b.fond_u8 != f8 for b in blocs):
        console.print(f"[yellow]Fonds différents selon la planche ({fond}) : la page prend celui de "
                      f"{blocs[0].nom}, les vignettes gardent le leur.[/]")

    titre = f"LISSA · essai de tons · A4 · fond {fond} · {date.today().strftime('%d/%m/%Y')}"
    image, rects, textes = assembler(blocs, f8, col, case_w, titre)
    controles = controler(image, f8, rects, textes, blocs, fond, a.exports)

    base = a.sortie / f"essai_tons_A4_{nom_fond(fond)}"
    page = SimpleNamespace(image=image, mise_en_page=SimpleNamespace(page_mm=FORMATS_MM["A4"]))
    ecrire_pdf(base.with_suffix(".pdf"), page, PPP)
    ecrire_tiff(base.with_suffix(".tif"), page, PPP)
    resume = {"fond": fond, "ppp": PPP, "variantes": [v.vers_dict() for v in variantes],
              "case_px": [[case_w, h] for h in hauteurs],
              "blocs": [{"planche": b.nom, "zone": b.zone, "echelle_A4": b.echelle,
                         "zone_page_A4_px": list(b.vignettes[0].rect_page)} for b in blocs],
              "controles": controles}
    base.with_suffix(".json").write_text(json.dumps(resume, ensure_ascii=False, indent=2), encoding="utf-8")

    for k, v in controles.items():
        console.print(f"  {'[green]OK[/]' if v else '[red]ÉCHEC[/]'}  {k}")
    console.print(f"Feuille d'essai : {base.with_suffix('.pdf')}")
    return 0 if all(controles.values()) else 1


if __name__ == "__main__":
    sys.exit(main())
