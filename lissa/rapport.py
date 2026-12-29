"""Résumé de fin de commande."""

from __future__ import annotations

import sys

from rich.console import Console
from rich.table import Table

from lissa.master import Resultat

# Windows : la sortie redirigée est en cp1252 par défaut, ce qui casse les accents.
for _flux in (sys.stdout, sys.stderr):
    if (getattr(_flux, "encoding", "") or "").lower().replace("-", "") != "utf8":
        try:
            _flux.reconfigure(encoding="utf-8", errors="replace")
        except (AttributeError, ValueError):
            pass

console = Console()


def resume(resultats: list[Resultat], titre: str) -> None:
    t = Table(title=titre, show_lines=False)
    t.add_column("planche")
    t.add_column("statut")
    t.add_column("durée", justify="right")
    t.add_column("avertissements / message")
    couleurs = {"traite": "green", "ignore": "yellow", "erreur": "red"}
    for r in resultats:
        detail = " · ".join(r.avertissements) if r.avertissements else r.message
        t.add_row(r.nom, f"[{couleurs.get(r.statut, 'white')}]{r.statut}[/]", f"{r.duree:.1f}s" if r.duree else "",
                  detail)
    console.print(t)
    n = {s: sum(1 for r in resultats if r.statut == s) for s in ("traite", "ignore", "erreur")}
    nav = sum(len(r.avertissements) for r in resultats)
    console.print(f"Traités : {n['traite']}   ignorés : {n['ignore']}   erreurs : {n['erreur']}   avertissements : {nav}")
