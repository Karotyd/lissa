"""Étape 16 : validation des formats d'entrée sur les échantillons convertis.

    uv run python scripts/formats.py [--force] [--only 0259 ...] [--formats png8,jpg85]

1. Convertit les JP2 de `Echantillon-test/` (lecture seule, SHA-256 vérifiées à la fin) dans
   `previews/formats/sources/<format>/NOM.<ext>` : PNG 8 bits, TIFF 8 et 16 bits (sans perte),
   JPG q95 et q85 (Pillow, sous-échantillonnage 4:2:0 par défaut). ppp déclaré : 325.
2. `lissa master` sur chaque format -> `previews/formats/masters/<format>/`.
3. Compare chaque master au master JP2 de `masters/` (à jour : `scripts/echantillons.py`) :
   - sans perte (PNG, TIFF) : TIFF 16 bits identique pixel pour pixel, mêmes couleurs papier et stats ;
   - JPG : écarts mesurés (papier ΔE, papier à α = 0, taches, fond exact, alpha, ΔE des compositions),
     critères de composition de `echantillons.py`, planche-contact `previews/formats/planche-contact_jpg.png`
     et zooms 1:1 des zones témoins dans `previews/formats/zooms/`.
Résultats : `previews/formats/comparaison.json`. Aucun réglage n'est changé.
Code de sortie 1 si une commande échoue, si une source a changé ou si un format sans perte diffère.
"""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
from pathlib import Path

import numpy as np
import tifffile
from PIL import Image, ImageDraw
from rich.table import Table

sys.path.insert(0, str(Path(__file__).resolve().parent))
from echantillons import MASTERS, RACINE, SOURCES, empreintes, evaluer  # noqa: E402

from lissa.couleur import delta_e, srgb_vers_lab  # noqa: E402
from lissa.fond import couleur_fond  # noqa: E402
from lissa.io import Master, lire_master  # noqa: E402
from lissa.metriques import controle  # noqa: E402
from lissa.preview import (GRIS_CADRE, _ecrire, _vignette, assembler, carte_ecarts, charger_zones,  # noqa: E402
                           composition, zones_pour)
from lissa.rapport import console  # noqa: E402

DOSSIER = RACINE / "previews" / "formats"
PPP = 325
SANS_PERTE = ("png8", "tif8", "tif16")
FORMATS = {  # nom -> extension
    "png8": ".png", "tif8": ".tif", "tif16": ".tif", "jpg95": ".jpg", "jpg85": ".jpg",
}
FONDS = ("blanc", "creme")
HAUTEUR = 600
ZOOM_MAX = 900  # côté max d'un panneau de zoom (au-delà : réduit)


def convertir(src: Path, fmt: str, dest: Path) -> None:
    """Écrit la source `src` (JP2 8 bits, jamais modifiée) au format `fmt` dans `dest`."""
    with Image.open(src) as im:
        a = np.asarray(im.convert("RGB"))
    dest.parent.mkdir(parents=True, exist_ok=True)
    if fmt == "png8":
        Image.fromarray(a).save(dest, dpi=(PPP, PPP), compress_level=3)
    elif fmt in ("tif8", "tif16"):
        b = a if fmt == "tif8" else a.astype(np.uint16) * 257
        tifffile.imwrite(dest, b, photometric="rgb", compression="zlib",
                         resolution=(PPP, PPP), resolutionunit="INCH")
    else:
        Image.fromarray(a).save(dest, quality=int(fmt[3:]), dpi=(PPP, PPP))


def lancer(args: list[str]) -> int:
    console.print(f"[bold]$ lissa {' '.join(args)}[/]")
    return subprocess.call([sys.executable, "-m", "lissa.cli", *args], cwd=RACINE)


def _brut(dossier: Path, nom: str) -> np.ndarray:
    return tifffile.imread(dossier / f"{nom}.tif")


def comparer_sans_perte(ref_dir: Path, test_dir: Path, nom: str) -> dict:
    a, b = _brut(ref_dir, nom), _brut(test_dir, nom)
    ja = json.loads((ref_dir / f"{nom}.json").read_text(encoding="utf-8"))
    jb = json.loads((test_dir / f"{nom}.json").read_text(encoding="utf-8"))
    identique = a.shape == b.shape and bool(np.array_equal(a, b))
    diff = int(np.abs(a.astype(np.int32) - b.astype(np.int32)).max()) if a.shape == b.shape else None
    return {
        "identique": identique,
        "ecart_max_u16": diff,
        "px_differents": int((a != b).any(axis=2).sum()) if a.shape == b.shape else None,
        "papier_identique": ja["papier"] == jb["papier"],
        "stats_identiques": ja["stats"] == jb["stats"],
        "avertissements": jb.get("avertissements", []),
    }


def _r(v: float, n: int = 4) -> float:
    return round(float(v), n)


def comparer_jpg(ref: Master, test: Master, compos_ref: dict, compos_test: dict) -> dict:
    pr, pt = ref.meta["papier"], test.meta["papier"]
    sr, st = ref.meta["stats"], test.meta["stats"]
    da = np.abs(ref.alpha - test.alpha)
    nul_r, nul_t = ref.alpha <= 0, test.alpha <= 0
    encre = ref.alpha > 0.1
    out = {
        "papier_dE": _r(delta_e(pr["lab"], pt["lab"]), 3),
        "creme_dE": _r(delta_e(pr["creme"]["lab"], pt["creme"]["lab"]), 3),
        "papier_alpha_nul": [sr["papier_alpha_nul"], st["papier_alpha_nul"]],
        "taches": [sr["taches_supprimees"], st["taches_supprimees"]],
        "aplat_dL": [sr["aplat_ecart_grille_L_apres"], st["aplat_ecart_grille_L_apres"]],
        "alpha_ecart_moyen": _r(da.mean(), 5),
        "alpha_ecart_p99": _r(np.percentile(da, 99)),
        "alpha_nul_bascule": _r((nul_r != nul_t).mean(), 5),  # part des px qui changent de statut α = 0
        "alpha_nul_perdu": _r((nul_r & ~nul_t).mean(), 5),  # fond devenu non transparent
        "avertissements": test.meta.get("avertissements", []),
    }
    for f in FONDS:
        de = delta_e(srgb_vers_lab(compos_ref[f]), srgb_vers_lab(compos_test[f]))
        c = controle(test, f, compos_test[f])
        out[f] = {
            "dE_p50_encre": _r(np.percentile(de[encre], 50), 3),
            "dE_p99_encre": _r(np.percentile(de[encre], 99), 3),
            "dE_p99_tout": _r(np.percentile(de, 99), 3),
            "dE_max": _r(de.max(), 2),
            "controle": c,
            "controle_ref": controle(ref, f, compos_ref[f]),
        }
    out["criteres"] = evaluer({"controles": {f: out[f]["controle"] for f in FONDS},
                               "avertissements": out["avertissements"]})
    return out


def _panneau(img: np.ndarray, titre: str, hauteur: int) -> Image.Image:
    v = _vignette(img, hauteur) if isinstance(img, np.ndarray) else img
    out = Image.new("RGB", (v.width, v.height + 28), GRIS_CADRE)
    out.paste(v, (0, 28))
    _ecrire(ImageDraw.Draw(out), (4, 4), titre, 16)
    return out


def _ligne(panneaux: list[Image.Image], titre: str) -> Image.Image:
    w = sum(p.width for p in panneaux) + 8 * (len(panneaux) + 1)
    h = max(p.height for p in panneaux) + 40
    out = Image.new("RGB", (w, h), GRIS_CADRE)
    _ecrire(ImageDraw.Draw(out), (8, 6), titre, 18)
    x = 8
    for p in panneaux:
        out.paste(p, (x, 34))
        x += p.width + 8
    return out


def ligne_contact(nom: str, compos: dict[str, dict], masters: dict[str, Master], jpgs: list[str]) -> Image.Image:
    """JP2 blanc | JPG blanc… | écarts au fond (×8) : JP2 puis chaque JPG."""
    p = [_panneau(compos["jp2"]["blanc"], "JP2 blanc", HAUTEUR)]
    p += [_panneau(compos[j]["blanc"], f"{j} blanc", HAUTEUR) for j in jpgs]
    for k in ["jp2", *jpgs]:
        fr = couleur_fond("blanc", masters[k])
        p.append(_panneau(carte_ecarts(compos[k]["blanc"], fr, HAUTEUR), f"{k} écart fond ×8", HAUTEUR))
    return _ligne(p, nom)


def zooms_jpg(nom: str, compos: dict[str, dict], masters: dict[str, Master], jpgs: list[str], zones: dict) -> list[Path]:
    sorties = []
    ref = masters["jp2"]
    h, w = ref.alpha.shape
    for z in zones_pour(ref, zones):
        x0, y0, x1, y1 = z["boite"]
        X0, Y0, X1, Y1 = int(x0 * w), int(y0 * h), int(x1 * w), int(y1 * h)
        hz = min(Y1 - Y0, round((Y1 - Y0) * ZOOM_MAX / max(X1 - X0, Y1 - Y0)))
        for f in FONDS:
            p = [_panneau(compos[k][f][Y0:Y1, X0:X1], f"{k} {f}", hz) for k in ["jp2", *jpgs]]
            alpha = [np.repeat((1 - masters[k].alpha[Y0:Y1, X0:X1])[..., None], 3, 2) for k in ["jp2", *jpgs]]
            p += [_panneau(a, f"{k} alpha", hz) for k, a in zip(["jp2", *jpgs], alpha)] if f == "blanc" else []
            echelle = "1:1" if hz == Y1 - Y0 else f"×{hz / (Y1 - Y0):.2f}"
            chemin = DOSSIER / "zooms" / f"{nom}__{z['nom']}__{f}.png"
            chemin.parent.mkdir(parents=True, exist_ok=True)
            _ligne(p, f"{nom} — {z['nom']} ({echelle})").save(chemin)
            sorties.append(chemin)
    return sorties


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--force", action="store_true", help="refaire conversions et masters existants")
    ap.add_argument("--only", action="append", default=[], help="ne traiter que ce NOM (répétable)")
    ap.add_argument("--formats", default=",".join(FORMATS), help="formats, séparés par des virgules")
    a = ap.parse_args(argv)
    formats = [f.strip() for f in a.formats.split(",") if f.strip()]
    inconnus = [f for f in formats if f not in FORMATS]
    if inconnus:
        ap.error(f"format(s) inconnu(s) : {', '.join(inconnus)}")

    sha_avant = empreintes(SOURCES)
    jp2 = sorted(p for p in SOURCES.glob("*.jp2")
                 if not a.only or any(p.stem == o or p.stem.endswith(f"_{o}") for o in a.only))
    code = 0
    for fmt in formats:
        dsrc = DOSSIER / "sources" / fmt
        for s in jp2:
            dest = dsrc / f"{s.stem}{FORMATS[fmt]}"
            if a.force or not dest.is_file():
                convertir(s, fmt, dest)
        only = [x for s in jp2 for x in ("--only", s.stem)]
        c = lancer(["master", str(dsrc), "-o", str(DOSSIER / "masters" / fmt),
                    "--previews", str(DOSSIER / "previews" / fmt), *only, *(["--force"] if a.force else [])])
        code = code or c

    ok = code == 0
    if empreintes(SOURCES) != sha_avant:
        console.print("[red bold]Echantillon-test/ a changé : les sources doivent rester en lecture seule ![/]")
        ok = False
    else:
        console.print("SHA-256 de Echantillon-test/ inchangées.")
    if code != 0:
        console.print(f"[red]Commande en échec (code {code}).[/]")
        return 1

    resultats: dict[str, dict] = {}
    zones = charger_zones(RACINE / "tests" / "zones_temoins.yaml")
    jpgs = [f for f in formats if f not in SANS_PERTE]
    lignes = []
    for s in jp2:
        nom = s.stem
        r = resultats.setdefault(nom, {})
        for fmt in formats:
            if fmt in SANS_PERTE:
                r[fmt] = comparer_sans_perte(MASTERS, DOSSIER / "masters" / fmt, nom)
                ok &= r[fmt]["identique"] and r[fmt]["papier_identique"] and r[fmt]["stats_identiques"]
        if jpgs:
            masters = {"jp2": lire_master(MASTERS, nom)}
            compos = {"jp2": {f: composition(masters["jp2"], f) for f in FONDS}}
            for j in jpgs:
                masters[j] = lire_master(DOSSIER / "masters" / j, nom)
                compos[j] = {f: composition(masters[j], f) for f in FONDS}
                r[j] = comparer_jpg(masters["jp2"], masters[j], compos["jp2"], compos[j])
            lignes.append(ligne_contact(nom, compos, masters, jpgs))
            zooms_jpg(nom, compos, masters, jpgs, zones)
            del masters, compos

    DOSSIER.mkdir(parents=True, exist_ok=True)
    (DOSSIER / "comparaison.json").write_text(json.dumps(resultats, ensure_ascii=False, indent=2), encoding="utf-8")
    if lignes:
        assembler(lignes).save(DOSSIER / "planche-contact_jpg.png")

    if any(f in SANS_PERTE for f in formats):
        t = Table(title="Formats sans perte : master identique au master JP2 ?")
        t.add_column("planche")
        for f in formats:
            if f in SANS_PERTE:
                t.add_column(f)
        for nom, r in resultats.items():
            cel = []
            for f in formats:
                if f in SANS_PERTE:
                    x = r[f]
                    bon = x["identique"] and x["papier_identique"] and x["stats_identiques"]
                    cel.append("[green]identique[/]" if bon else
                               f"[red]{x['px_differents']} px (max {x['ecart_max_u16']})[/]")
            t.add_row(nom[-4:], *cel)
        console.print(t)
    for j in jpgs:
        t = Table(title=f"{j} : écarts au master JP2 (valeurs JP2 → {j})")
        for col in ("planche", "papier ΔE", "papier α=0", "taches", "α=0 perdu", "ΔE p99 encre (blanc)",
                    "blanc exact", "crème exact", "critères"):
            t.add_column(col, justify="right")
        for nom, r in resultats.items():
            x = r[j]
            rates = [k for k, v in x["criteres"].items() if not v]
            t.add_row(nom[-4:], f"{x['papier_dE']:.2f}",
                      f"{x['papier_alpha_nul'][0]:.4f} → {x['papier_alpha_nul'][1]:.4f}",
                      f"{x['taches'][0]} → {x['taches'][1]}", f"{x['alpha_nul_perdu']:.2%}",
                      f"{x['blanc']['dE_p99_encre']:.2f}",
                      f"{x['blanc']['controle_ref']['fond_exact_hors_encre']:.4f} → "
                      f"{x['blanc']['controle']['fond_exact_hors_encre']:.4f}",
                      f"{x['creme']['controle_ref']['fond_exact_hors_encre']:.4f} → "
                      f"{x['creme']['controle']['fond_exact_hors_encre']:.4f}",
                      "[green]OK[/]" if not rates else "[red]" + ", ".join(rates) + "[/]")
        console.print(t)
    console.print(f"Résultats : {(DOSSIER / 'comparaison.json').relative_to(RACINE)}")
    console.print("[green bold]Formats sans perte identiques au JP2.[/]" if ok else "[red bold]Écart(s) constaté(s).[/]")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
