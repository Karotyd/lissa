"""Traite les échantillons de bout en bout : master, preview `blanc,creme`, export, puis contrôles.

    uv run python scripts/echantillons.py [--force] [--debug] [--only 0259 ...]

Étapes :
1. empreintes SHA-256 de `Echantillon-test/` (lecture seule, vérifiées à la fin) ;
2. `lissa master Echantillon-test -o masters` ;
3. `lissa preview masters --source Echantillon-test --fond blanc,creme` (écrit `previews/metriques.json`) ;
4. `lissa export masters --formats a5,a4,a3 --fond blanc,creme -o exports` (`--force` transmis) ;
5. critères du plan ajoutés à chaque planche de `metriques.json` (`criteres`) : ceux des compositions
   (section 3 de docs/archive/PLAN-v1.md) et ceux des exports (étape 14 : dimensions exactes, marges au fond exact,
   aucun avertissement d'agrandissement, exports plus récents que le master ; étape 14b : tons
   des pages conformes aux réglages) ;
   tableau des métriques clés avec l'écart à l'exécution précédente (détection des régressions).

Code de sortie 1 si une commande échoue, si une source a changé ou si un critère n'est pas tenu.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import subprocess
import sys
from pathlib import Path

import numpy as np
import pikepdf
import tifffile

from lissa.export import TONS_NEUTRES, chemin_export, tons_page
from lissa.io import chemins_master
from lissa.mise_en_page import FORMATS_MM, mm_vers_px
from lissa.reglages import charger
from lissa.rapport import console  # stdout en UTF-8 (console Windows)
from rich.table import Table

RACINE = Path(__file__).resolve().parent.parent
SOURCES = RACINE / "Echantillon-test"
MASTERS = RACINE / "masters"
PREVIEWS = RACINE / "previews"
METRIQUES = PREVIEWS / "metriques.json"
EXPORTS = RACINE / "exports"
REGLAGES = RACINE / "reglages"
FORMATS = ["A5", "A4", "A3"]
FONDS = ["blanc", "creme"]
PT_PAR_MM = 72 / 25.4

# Critères du plan (section 3), sur les compositions.
FOND_BLANC_EXACT_MIN = 0.995  # part du fond (hors encre dilatée) à 255 exact
GRILLE_L_MAX = 0.5  # écart de L du fond sur la grille 5×5

# Métriques suivies d'une exécution à l'autre : (libellé, chemin dans l'entrée de la planche).
SUIVIES = [
    ("papier α=0", ("stats_master", "papier_alpha_nul")),
    ("taches", ("stats_master", "taches_supprimees")),
    ("aplat ΔL", ("stats_master", "aplat_ecart_grille_L_apres")),
    ("blanc exact", ("controles", "blanc", "fond_exact_hors_encre")),
    ("crème exact", ("controles", "creme", "fond_exact_hors_encre")),
    ("A3 ×", ("a3", "agrandissement")),
]



def empreintes(dossier: Path) -> dict[str, str]:
    return {p.name: hashlib.sha256(p.read_bytes()).hexdigest() for p in sorted(dossier.iterdir()) if p.is_file()}


def evaluer(entree: dict) -> dict[str, bool]:
    """Critères du plan pour une planche de `metriques.json` (fonds absents : critère non évalué)."""
    c = entree.get("controles", {})
    crit: dict[str, bool] = {}
    for f, ctrl in c.items():
        crit[f"{f}_fond_strict_exact"] = ctrl["fond_exact_strict"] == 1.0
        crit[f"{f}_bords_sans_lisere"] = ctrl["bord_px_non_fond"] == 0
        crit[f"{f}_grille_L"] = ctrl["ecart_L_grille_fond"] < GRILLE_L_MAX
    if "blanc" in c:
        crit["blanc_fond_exact_995"] = c["blanc"]["fond_exact_hors_encre"] > FOND_BLANC_EXACT_MIN
    crit["sans_avertissement"] = not entree.get("avertissements")
    return crit


def controler_tiff(chemin: Path, mp: dict, fond_u8, ppp: float) -> dict[str, bool]:
    """TIFF d'export : 8 bits RGB, `ppp`, ICC, page au format exact, marges exactement au fond."""
    with tifffile.TiffFile(chemin) as tf:
        pg = tf.pages[0]
        img = pg.asarray()
        xr = pg.tags["XResolution"].value
        icc = "InterColorProfile" in pg.tags
    w_mm, h_mm = mp["page_mm"]
    attendu = (mm_vers_px(h_mm, ppp), mm_vers_px(w_mm, ppp))
    x, y = mp["position_px"]
    iw, ih = mp["image_px"]
    hors = np.ones(img.shape[:2], bool)
    hors[y : y + ih, x : x + iw] = False
    marges_ok = img.ndim == 3 and bool((img[hors] == np.asarray(fond_u8, np.uint8)).all())
    return {
        "tiff_8bits_rgb_icc": img.dtype == np.uint8 and img.ndim == 3 and img.shape[2] == 3 and icc,
        "tiff_ppp": abs(xr[0] / xr[1] - ppp) < 1e-6,
        "tiff_dimensions": img.shape[:2] == attendu and list(attendu[::-1]) == list(mp["page_px"]),
        "tiff_marges_fond": marges_ok,
    }


def controler_pdf(chemin: Path, mp: dict) -> dict[str, bool]:
    """PDF d'export : une page, MediaBox au format exact (en points), une image de la taille de la page."""
    with pikepdf.open(chemin) as pdf:
        n = len(pdf.pages)
        pg = pdf.pages[0]
        boite = [float(v) for v in pg.MediaBox]
        images = list((pg.get_images() if hasattr(pg, "get_images") else pg.images).values())
        dims = [[int(i.Width), int(i.Height)] for i in images]
    w_mm, h_mm = mp["page_mm"]
    return {
        "pdf_mediabox": n == 1 and np.allclose(boite, [0, 0, w_mm * PT_PAR_MM, h_mm * PT_PAR_MM], atol=0.01),
        "pdf_image_page": dims == [list(mp["page_px"])],
    }


def evaluer_export(nom: str, rapport: dict, sortie: Path = EXPORTS, masters: Path = MASTERS,
                   formats=FORMATS, fonds=FONDS, reglages: Path | None = REGLAGES) -> dict[str, bool]:
    """Critères des exports d'une planche (formats × fonds × PDF + TIFF), d'après `rapport.json` et les fichiers."""
    e = rapport.get(nom)
    if e is None:
        return {"export_present": False}
    ppp = float(e.get("export_ppp", 300))
    # Tons attendus : ceux des réglages de la planche (config < NOM.yaml), le script n'en passe pas.
    tons = tons_page(charger(nom, reglages)[0])
    tif_master, _ = chemins_master(masters, nom)
    t_master = tif_master.stat().st_mtime if tif_master.is_file() else 0.0
    crit: dict[str, bool] = {"export_present": True,
                             "export_sans_agrandissement": not e.get("avertissements")}
    for f in formats:
        if FORMATS_MM.get(f) is None:
            continue
        for fd in fonds:
            cle = f"{f}_{fd}"
            page = e.get("pages", {}).get(cle)
            pdf, tif = (chemin_export(sortie, nom, f, fd, t) for t in ("pdf", "tif"))
            ok = page is not None and pdf.is_file() and tif.is_file()
            crit[f"{cle}_present"] = ok
            if not ok:
                continue
            mp = page["mise_en_page"]
            crit[f"{cle}_a_jour"] = min(pdf.stat().st_mtime, tif.stat().st_mtime) >= t_master
            crit[f"{cle}_sans_agrandissement"] = mp.get("avertissement") is None
            crit[f"{cle}_tons"] = page.get("tons", dict(TONS_NEUTRES)) == tons
            for k, v in {**controler_tiff(tif, mp, page["fond_u8"], ppp), **controler_pdf(pdf, mp)}.items():
                crit[f"{cle}_{k}"] = v
    return crit


def _valeur(entree: dict, chemin: tuple[str, ...]):
    v = entree
    for k in chemin:
        if not isinstance(v, dict) or k not in v:
            return None
        v = v[k]
    return v


def _cellule(v, ancien) -> str:
    if v is None:
        return "—"
    s = f"{v:.4g}" if isinstance(v, float) else str(v)
    if ancien is None or ancien == v:
        return s
    d = v - ancien
    signe = "+" if d > 0 else ""
    return f"{s} [yellow]({signe}{d:.3g})[/]"


def lancer(args: list[str]) -> int:
    console.print(f"[bold]$ lissa {' '.join(args)}[/]")
    return subprocess.call([sys.executable, "-m", "lissa.cli", *args], cwd=RACINE)


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--force", action="store_true", help="refaire les masters existants")
    ap.add_argument("--debug", action="store_true", help="images intermédiaires dans previews/debug/")
    ap.add_argument("--only", action="append", default=[], help="ne traiter que ce NOM (répétable)")
    a = ap.parse_args(argv)
    only = [x for o in a.only for x in ("--only", o)]

    ancien = json.loads(METRIQUES.read_text(encoding="utf-8")) if METRIQUES.is_file() else {}
    sha_avant = empreintes(SOURCES)

    code = lancer(["master", str(SOURCES), "-o", str(MASTERS), "--previews", str(PREVIEWS), *only,
                   *(["--force"] if a.force else []), *(["--debug"] if a.debug else [])])
    if code == 0:
        code = lancer(["preview", str(MASTERS), "--source", str(SOURCES), "--fond", "blanc,creme",
                       "-o", str(PREVIEWS), *only])
    if code == 0:
        code = lancer(["export", str(MASTERS), "--formats", ",".join(FORMATS).lower(), "--fond", ",".join(FONDS),
                       "-o", str(EXPORTS), *only, *(["--force"] if a.force else [])])

    ok = code == 0
    if empreintes(SOURCES) != sha_avant:
        console.print("[red bold]Echantillon-test/ a changé : les sources doivent rester en lecture seule ![/]")
        ok = False
    else:
        console.print("SHA-256 de Echantillon-test/ inchangées.")
    if code != 0:
        console.print(f"[red]Commande en échec (code {code}).[/]")
        return 1

    met = json.loads(METRIQUES.read_text(encoding="utf-8"))
    rapport = json.loads((EXPORTS / "rapport.json").read_text(encoding="utf-8"))
    t = Table(title="Échantillons : métriques clés (entre parenthèses : écart à l'exécution précédente)")
    t.add_column("planche")
    for lib, _ in SUIVIES:
        t.add_column(lib, justify="right")
    t.add_column("compo.")
    t.add_column("exports")
    for nom in sorted(met):
        if a.only and not any(nom == o or nom.endswith(f"_{o}") for o in a.only):
            continue
        e = met[nom]
        crit = evaluer(e)
        crit_ex = evaluer_export(nom, rapport)
        e["criteres"] = crit
        e["criteres_export"] = crit_ex
        rates = [k for k, v in crit.items() if not v]
        rates_ex = [k for k, v in crit_ex.items() if not v]
        ok &= not rates and not rates_ex
        t.add_row(nom[-4:] if "_" in nom else nom,
                  *[_cellule(_valeur(e, ch), _valeur(ancien.get(nom, {}), ch)) for _, ch in SUIVIES],
                  "[green]OK[/]" if not rates else "[red]" + ", ".join(rates) + "[/]",
                  f"[green]OK ({len(crit_ex)})[/]" if not rates_ex else "[red]" + ", ".join(rates_ex) + "[/]")
    METRIQUES.write_text(json.dumps(met, ensure_ascii=False, indent=2), encoding="utf-8")
    console.print(t)
    console.print(f"Métriques : {METRIQUES.relative_to(RACINE)}")
    console.print("[green bold]Tous les critères sont tenus.[/]" if ok else "[red bold]Critère(s) non tenu(s).[/]")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
