"""Interface en ligne de commande : `lissa master`, `lissa preview`, `lissa export`, `lissa ui`.

Les boucles des masters et des exports sont dans `lissa.lot` (partagées avec l'interface)."""

from __future__ import annotations

import time
import traceback
from pathlib import Path
from typing import Annotated, Optional

import typer
from rich.progress import Progress

from lissa import lot
from lissa.fond import valider_fond
from lissa.io import lire_master, lister_masters
from lissa.master import Resultat
from lissa.rapport import console, resume
from lissa.reglages import charger

app = typer.Typer(help="LISSA — planches botaniques anciennes prêtes à imprimer.", no_args_is_help=True,
                  add_completion=False)

OptOnly = Annotated[Optional[list[str]], typer.Option("--only", help="Ne traiter que ce NOM (répétable).")]
OptVerbose = Annotated[bool, typer.Option("--verbose", "-v", help="Détails des erreurs.")]


def _lancer(fonction, titre: str, **kw) -> lot.Bilan:
    """Lance un traitement de `lissa.lot` avec une barre de progression ; erreurs de paramètres -> CLI."""
    try:
        with Progress(console=console, transient=True) as prog:
            tache = prog.add_task(titre, total=None)

            def suivre(fait: int, total: int, nom: str) -> None:
                prog.update(tache, completed=fait, total=total, description=nom or titre)

            return fonction(progression=suivre, **kw)
    except lot.AucunePlanche as e:
        console.print(f"[yellow]{e}[/]")
        raise typer.Exit(1) from e
    except lot.ErreurLot as e:
        raise typer.BadParameter(str(e)) from e


@app.command()
def master(
    source: Annotated[Path, typer.Argument(help="Dossier (ou fichier) des sources .jp2, en lecture seule.")] = Path("source"),
    sortie: Annotated[Path, typer.Option("-o", "--sortie", help="Dossier des masters.")] = Path("masters"),
    previews: Annotated[Path, typer.Option(help="Dossier des images de contrôle.")] = Path("previews"),
    reglages: Annotated[Path, typer.Option(help="Dossier des surcharges NOM.yaml.")] = Path("reglages"),
    only: OptOnly = None,
    force: Annotated[bool, typer.Option("--force", help="Refaire les masters existants (sauf les retouchés).")] = False,
    ecraser_retouches: Annotated[bool, typer.Option("--ecraser-retouches", help="Avec --force : refaire aussi les masters retouchés (copie gardée dans <sortie>/_retouches/).")] = False,
    no_taches: Annotated[bool, typer.Option("--no-taches", help="Désactiver le nettoyage des taches.")] = False,
    ppp: Annotated[Optional[float], typer.Option("--ppp", help="ppp réel du lot (sinon _defaut.yaml, puis config) ; NOM.yaml l'emporte.")] = None,
    debug: Annotated[bool, typer.Option("--debug", help="Écrire les images intermédiaires dans previews/debug/.")] = False,
    verbose: OptVerbose = False,
) -> None:
    """Étape 1 : nettoyage -> masters TIFF RGBA 16 bits + NOM.json.

    Sources : JP2, JPG, PNG, TIFF (CMYK et TIFF multipage refusés). Réglages : config.py
    < `<reglages>/_defaut.yaml` (lot) < `--ppp` < `<reglages>/NOM.yaml`. Un master retouché
    (dans GIMP) n'est jamais refait sans `--ecraser-retouches`.
    """
    bilan = _lancer(lot.masters, "masters", source=source, sortie=sortie, previews=previews, reglages=reglages,
                    only=only, force=force, ecraser_retouches=ecraser_retouches, no_taches=no_taches, ppp=ppp, debug=debug, details=verbose)
    resume(bilan.resultats, "lissa master")
    if bilan.erreurs:
        raise typer.Exit(1)


@app.command()
def preview(
    masters: Annotated[Path, typer.Argument(help="Dossier des masters.")] = Path("masters"),
    source: Annotated[Optional[Path], typer.Option(help="Dossier des sources (sinon : chemin noté dans NOM.json).")] = None,
    fond: Annotated[str, typer.Option(help="blanc | creme | #RRGGBB, ou une liste : blanc,creme.")] = "blanc",
    sortie: Annotated[Path, typer.Option("-o", "--sortie", help="Dossier des previews.")] = Path("previews"),
    zones: Annotated[Optional[Path], typer.Option(help="YAML des zones témoins (zooms 1:1) ; défaut : tests/zones_temoins.yaml.")] = None,
    reglages: Annotated[Path, typer.Option(help="Dossier des surcharges NOM.yaml (agrandissement max, marge).")] = Path("reglages"),
    only: OptOnly = None,
    verbose: OptVerbose = False,
) -> None:
    """Planche-contact avant/après (+ zooms des zones témoins et métriques).

    Signale l'agrandissement excessif en A3 (le plus grand format d'export).
    """
    from lissa import preview as pv

    try:
        fonds = [valider_fond(f) for f in fond.split(",") if f.strip()]
    except ValueError as e:
        raise typer.BadParameter(str(e)) from e
    if source is not None and lot.dans(sortie, source):
        raise typer.BadParameter(f"{sortie} est dans le dossier source : écriture interdite")

    chemins = lot.filtrer(lister_masters(masters), only)
    if not chemins:
        console.print("[yellow]Aucun master trouvé.[/]")
        raise typer.Exit(1)
    zdef = pv.charger_zones(zones)

    lignes, resultats, metriques = [], [], {}
    with Progress(console=console, transient=True) as prog:
        tache = prog.add_task("preview", total=len(chemins))
        for c in chemins:
            prog.update(tache, description=c.stem)
            t0 = time.perf_counter()
            try:
                m = lire_master(c)
                src = pv.source_alignee(m, source, c.parent)
                compos = {f: pv.composition(m, f) for f in fonds}
                ctrls = pv.controles(m, fonds, compos)
                av = list(m.meta.get("avertissements", []))
                for ct in ctrls.values():
                    av += pv.avertissements_controle(ct)
                if src is None:
                    av.append("source introuvable")
                r, _ = charger(m.nom, reglages)
                a3 = pv.mise_en_page_a3(m, r)
                if a3.avertissement:
                    av.append(a3.avertissement)
                lignes.append(pv.ligne_planche(m, src, fonds, ctrls, compos, av, a3))
                if zdef:
                    pv.zooms(m, src, fonds, pv.zones_pour(m, zdef), sortie / "zones", compos)
                metriques[m.nom] = {"stats_master": m.meta.get("stats", {}), "controles": ctrls,
                                    "papier": m.meta.get("papier"), "avertissements": av,
                                    "a3": {"agrandissement": round(a3.agrandissement, 4),
                                           "echelle": round(a3.echelle, 4)}}
                resultats.append(Resultat(m.nom, "traite", av, duree=time.perf_counter() - t0))
            except Exception as e:  # noqa: BLE001
                msg = f"{type(e).__name__}: {e}"
                if verbose:
                    msg += "\n" + traceback.format_exc()
                resultats.append(Resultat(c.stem, "erreur", message=msg))
            prog.advance(tache)

    if lignes:
        nom_fichier = "planche-contact_" + "-".join(f.replace("#", "") for f in fonds) + ".png"
        sortie.mkdir(parents=True, exist_ok=True)
        pv.assembler(lignes).save(sortie / nom_fichier)
        pv.ecrire_metriques(sortie / "metriques.json", metriques)
        console.print(f"Planche-contact : {sortie / nom_fichier}")
    resume(resultats, "lissa preview")
    if any(r.statut == "erreur" for r in resultats):
        raise typer.Exit(1)


@app.command()
def export(
    masters: Annotated[Path, typer.Argument(help="Dossier des masters (lecture seule).")] = Path("masters"),
    formats: Annotated[str, typer.Option(help="Formats : a5,a4,a3.")] = "a4",
    fond: Annotated[str, typer.Option(help="blanc | creme | #RRGGBB, ou une liste : blanc,creme.")] = "blanc",
    marge: Annotated[Optional[float], typer.Option(help="Marge minimale (fraction du petit côté) ; défaut : config / NOM.yaml.")] = None,
    taille: Annotated[Optional[float], typer.Option(min=0.1, max=1.0, help="Taille de la planche en fraction de la zone utile, 0,1 à 1 (0,75 = 75 %) ; défaut : config / NOM.yaml (1).")] = None,
    eclaircir: Annotated[Optional[float], typer.Option(help="Éclaircissement des tons moyens, 0 à 0,4 (0,26 ≈ γ 1,10) ; défaut : config / NOM.yaml (0 = neutre).")] = None,
    point_noir: Annotated[Optional[float], typer.Option("--point-noir", help="Point noir : percentile des encres envoyé au noir (ex. 0,5) ; défaut : désactivé.")] = None,
    pdf: Annotated[bool, typer.Option("--pdf", help="Écrire le PDF.")] = False,
    tiff: Annotated[bool, typer.Option("--tiff", help="Écrire le TIFF.")] = False,
    sortie: Annotated[Path, typer.Option("-o", "--sortie", help="Dossier des exports.")] = Path("exports"),
    reglages: Annotated[Path, typer.Option(help="Dossier des surcharges NOM.yaml.")] = Path("reglages"),
    only: OptOnly = None,
    force: Annotated[bool, typer.Option("--force", help="Refaire les fichiers existants.")] = False,
    verbose: OptVerbose = False,
) -> None:
    """Pages A5/A4/A3 prêtes à imprimer : PDF et/ou TIFF RGB 8 bits, 300 ppp, ICC sRGB.

    Un export existant est refait si son master a changé depuis (empreinte notée dans rapport.json).

    Planches traitées l'une après l'autre (rendu A3 ≈ 2 Go de mémoire par planche).
    """
    from lissa.mise_en_page import normaliser_format

    try:
        fonds = list(dict.fromkeys(valider_fond(f) for f in fond.split(",") if f.strip()))
        fmts = list(dict.fromkeys(normaliser_format(f) for f in formats.split(",") if f.strip()))
    except ValueError as e:
        raise typer.BadParameter(str(e)) from e
    types = [t for t, oui in (("pdf", pdf), ("tif", tiff)) if oui] or ["pdf", "tif"]

    bilan = _lancer(lot.exports, "export", masters_dir=masters, sortie=sortie, formats=fmts, fonds=fonds,
                    types=types, reglages=reglages, only=only, force=force, marge=marge, taille=taille,
                    eclaircir=eclaircir, point_noir=point_noir, details=verbose)
    if bilan.rapport:
        console.print(f"Exports : {sortie}  (rapport : {bilan.rapport})")
    resume(bilan.resultats, "lissa export")
    if bilan.erreurs:
        raise typer.Exit(1)


@app.command()
def ui() -> None:
    """Interface graphique (PySide6) : dossiers, liste des planches et leur état."""
    from lissa.ui import lancer

    raise typer.Exit(lancer())


if __name__ == "__main__":
    app()
