"""Fusion des réglages : config.py < _defaut.yaml du lot < --ppp < NOM.yaml < options par commande."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import yaml

from lissa.config import Reglages
from lissa.fond import valider_tons


class ErreurReglages(ValueError):
    pass


NOM_DEFAUT_LOT = "_defaut"
PAR_PLANCHE = ("crop", "rotation")  # interdits dans `_defaut.yaml` : propres à une planche


def _lire_yaml(dossier: Path, nom: str) -> tuple[dict[str, Any], Path | None]:
    for ext in (".yaml", ".yml"):
        p = dossier / f"{nom}{ext}"
        if p.is_file():
            contenu = yaml.safe_load(p.read_text(encoding="utf-8")) or {}
            if not isinstance(contenu, dict):
                raise ErreurReglages(f"{p} : le YAML doit être un dictionnaire")
            return contenu, p
    return {}, None


def chemin_defaut(dossier: Path | None) -> Path | None:
    """`_defaut.yaml` du lot (dossier `--reglages`), s'il existe."""
    return _lire_yaml(dossier, NOM_DEFAUT_LOT)[1] if dossier is not None else None


def charger(nom: str, dossier: Path | None, surcharges: dict[str, Any] | None = None,
            lot: dict[str, Any] | None = None) -> tuple[Reglages, Path | None]:
    """Retourne les réglages effectifs et le chemin du `NOM.yaml` utilisé (ou None).

    Priorité croissante : `config.py` < `_defaut.yaml` du lot < `lot` (options du lot, ex. `--ppp`)
    < `NOM.yaml` (la planche l'emporte sur le lot) < `surcharges` (options par commande, ex. `--marge`).
    """
    valeurs: dict[str, Any] = {}
    chemin = None
    if dossier is not None:
        defaut, chemin_d = _lire_yaml(dossier, NOM_DEFAUT_LOT)
        interdits = sorted(set(defaut) & set(PAR_PLANCHE))
        if interdits:
            raise ErreurReglages(f"{chemin_d} : {', '.join(interdits)} se règle par planche (NOM.yaml), pas pour le lot")
        valeurs.update(defaut)
    if lot:
        valeurs.update({k: v for k, v in lot.items() if v is not None})
    if dossier is not None:
        planche, chemin = _lire_yaml(dossier, nom)
        valeurs.update(planche)
    if surcharges:
        valeurs.update({k: v for k, v in surcharges.items() if v is not None})

    inconnus = set(valeurs) - Reglages.noms_champs()
    if inconnus:
        raise ErreurReglages(f"réglages inconnus pour {nom} : {', '.join(sorted(inconnus))}")
    r = Reglages(**valeurs)
    if r.crop is not None and len(r.crop) != 4:
        raise ErreurReglages(f"{nom} : crop doit être [x, y, w, h]")
    if not (isinstance(r.ppp_reel, (int, float)) and 30 <= r.ppp_reel <= 10000):
        raise ErreurReglages(f"{nom} : ppp_reel invalide ({r.ppp_reel}), attendu entre 30 et 10000")
    try:
        valider_tons(r.tons_eclaircir, r.point_noir)
    except ValueError as e:
        raise ErreurReglages(f"{nom} : {e}") from e
    return r, chemin


# --- ppp du lot (interface, étape 19) ----------------------------------------------

def ppp_du_lot(dossier: Path | None) -> float | None:
    """`ppp_reel` de `_defaut.yaml` du lot, ou None s'il n'y en a pas."""
    if dossier is None:
        return None
    valeur = _lire_yaml(dossier, NOM_DEFAUT_LOT)[0].get("ppp_reel")
    return float(valeur) if isinstance(valeur, (int, float)) else None


def ecrire_ppp_lot(dossier: Path, ppp: float) -> Path:
    """Écrit `ppp_reel` dans `_defaut.yaml` du lot (créé si besoin) ; les autres lignes sont gardées."""
    import re

    if not (30 <= ppp <= 10000):
        raise ErreurReglages(f"ppp_reel invalide ({ppp}), attendu entre 30 et 10000")
    _, chemin = _lire_yaml(dossier, NOM_DEFAUT_LOT)
    valeur = f"{ppp:g}"
    if chemin is None:
        dossier.mkdir(parents=True, exist_ok=True)
        chemin = dossier / f"{NOM_DEFAUT_LOT}.yaml"
        texte = f"# Réglages du lot (toutes les planches de ce dossier ; NOM.yaml l'emporte).\nppp_reel: {valeur}\n"
    else:
        texte = chemin.read_text(encoding="utf-8")
        motif = re.compile(r"^ppp_reel\s*:.*$", re.MULTILINE)
        if motif.search(texte):
            texte = motif.sub(f"ppp_reel: {valeur}", texte, count=1)
        else:
            texte = texte + ("" if texte.endswith("\n") or not texte else "\n") + f"ppp_reel: {valeur}\n"
    chemin.write_text(texte, encoding="utf-8")
    if ppp_du_lot(dossier) != float(valeur):  # YAML relu : la ligne a bien pris
        raise ErreurReglages(f"{chemin} : ppp_reel non relu après écriture")
    return chemin
