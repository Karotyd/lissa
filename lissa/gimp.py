"""Recherche de GIMP 3 (sans Qt) : interface (« Ouvrir le master dans GIMP ») et tests.

Ordre : chemin choisi dans l'interface (`lissa-ui.ini`), variable d'environnement (`LISSA_GIMP`,
ou `LISSA_GIMP_CONSOLE` pour la version console), `PATH`, puis `C:\\Program Files\\GIMP 3\\bin`.
"""

from __future__ import annotations

import os
import re
import shutil
from pathlib import Path

DOSSIERS_WINDOWS = (Path(r"C:\Program Files\GIMP 3\bin"),)
# gimp-3.exe, gimp-3.2.exe… (pas gimp-debug-tool, gimptool…) ; console : gimp-console-3[.N].exe.
MOTIF = re.compile(r"^gimp-3(\.\d+)?(\.exe)?$", re.IGNORECASE)
MOTIF_CONSOLE = re.compile(r"^gimp-console-3(\.\d+)?(\.exe)?$", re.IGNORECASE)

RAPPEL_ENREGISTREMENT = (
    "Retouche dans GIMP (fond blanc) :\n"
    "• à l'ouverture : conserver le profil intégré ;\n"
    "• ne changer ni la précision (16 bits) ni le mode (RVB) ; ne pas redimensionner ;\n"
    "• gommer sur le calque ; plusieurs calques : Fusionner les calques visibles (jamais Aplatir) ;\n"
    "• Fichier > Écraser NOM.tif (ou Exporter sous… NOM.tif au même endroit) ;\n"
    "• TIFF : compression Aucune ou Deflate (pas LZW ni JPEG), « Enregistrer les valeurs de couleur\n"
    "  des pixels transparents » cochée, CMJN et BigTIFF décochés ;\n"
    "• puis « Actualiser » et « Exporter cette planche »."
)


def _executable(p: Path | str | None) -> Path | None:
    if not p:
        return None
    p = Path(p)
    return p if p.is_file() else None


def _dans_dossier(dossier: Path, motif: re.Pattern) -> Path | None:
    """Exécutable du dossier qui suit `motif` ; `gimp-3.exe` avant `gimp-3.2.exe` (nom le plus court)."""
    try:
        noms = sorted((p for p in dossier.iterdir() if p.is_file() and motif.match(p.name)),
                      key=lambda p: (len(p.name), p.name))
    except OSError:
        return None
    return noms[0] if noms else None


def trouver_gimp(choisi: Path | str | None = None, console: bool = False,
                 dossiers: tuple[Path, ...] = DOSSIERS_WINDOWS) -> Path | None:
    """Exécutable de GIMP 3 (interface, ou console avec `console=True`), ou None s'il est introuvable."""
    if (p := _executable(choisi)) is not None:
        return p
    if (p := _executable(os.environ.get("LISSA_GIMP_CONSOLE" if console else "LISSA_GIMP"))) is not None:
        return p
    for nom in (("gimp-console-3",) if console else ("gimp-3",)):
        if (p := _executable(shutil.which(nom))) is not None:
            return p
    for d in dossiers:
        if (p := _dans_dossier(d, MOTIF_CONSOLE if console else MOTIF)) is not None:
            return p
    return None


def commande_ouvrir(gimp: Path, tif: Path) -> tuple[str, list[str]]:
    """Programme et arguments pour ouvrir `tif` dans GIMP (nouvelle fenêtre ou instance déjà ouverte)."""
    return str(gimp), [str(Path(tif).resolve())]
