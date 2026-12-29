"""Traitements par lot (`masters`, `exports`), partagés par la CLI et l'interface.

Progression : `progression(fait, total, nom)` est appelé avant chaque planche, puis une fois
à la fin (`fait == total`, nom vide). Annulation : `annuler()` est consulté entre deux planches
(et entre deux pages à l'export) ; une planche commencée va jusqu'au bout de sa page en cours.
Les planches sont toujours traitées l'une après l'autre (rendu A3 ≈ 2 Go par planche).
"""

from __future__ import annotations

import shutil
import json
import time
import traceback
from dataclasses import dataclass, field
from pathlib import Path
from typing import Callable

from lissa.io import (chemin_relatif, chemins_master, collisions_sources, empreinte, etat_master, lire_master,
                      lister_masters, lister_sources)
from lissa.master import Resultat, traiter
from lissa.reglages import ErreurReglages, charger, chemin_defaut
from lissa.sources import ErreurSource

Progression = Callable[[int, int, str], None]
Annulation = Callable[[], bool]


class ErreurLot(ValueError):
    """Paramètres du lot invalides (rien n'a été traité)."""


class AucunePlanche(ErreurLot):
    """Aucune source ou aucun master à traiter."""


@dataclass
class Bilan:
    resultats: list[Resultat] = field(default_factory=list)
    annule: bool = False
    rapport: Path | None = None  # export : rapport.json mis à jour

    @property
    def erreurs(self) -> bool:
        return any(r.statut == "erreur" for r in self.resultats)


def filtrer(chemins: list[Path], only: list[str] | None) -> list[Path]:
    if not only:
        return chemins
    # Nom complet, ou fin de nom (`0259`) ; un nom qui existe tel quel ne désigne que cette planche.
    stems = {p.stem for p in chemins}
    exacts = {o for o in only if o in stems}
    suffixes = set(only) - exacts
    return [p for p in chemins if p.stem in exacts or any(p.stem.endswith(f"_{o}") for o in suffixes)]


def dans(enfant: Path, parent: Path) -> bool:
    try:
        enfant.resolve().relative_to(parent.resolve())
        return True
    except ValueError:
        return False


def _message(e: Exception, details: bool) -> str:
    msg = f"{type(e).__name__}: {e}"
    return msg + "\n" + traceback.format_exc() if details else msg


def _rien(*_a) -> None:
    return None


def _jamais() -> bool:
    return False


# --- Masters -------------------------------------------------------------------

def dossier_source(source: Path) -> Path:
    return source if source.is_dir() else source.parent


def controler_masters(source: Path, sortie: Path, previews: Path | None = None) -> None:
    """Aucune écriture dans le dossier source (masters, previews)."""
    if not source.exists():
        raise ErreurLot(f"source introuvable : {source}")
    for d in (sortie, previews):
        if d is not None and dans(d, dossier_source(source)):
            raise ErreurLot(f"{d} est dans le dossier source : écriture interdite")


RETOUCHE_NON_REFAIT = "master retouché, non refait (--ecraser-retouches pour le refaire, copie gardée)"


def garder_retouche(sortie: Path, nom: str) -> Path:
    """Copie d'un master retouché (.tif + .json) dans `<sortie>/_retouches/NOM_AAAAMMJJ-HHMMSS.*`."""
    dest = sortie / "_retouches"
    dest.mkdir(parents=True, exist_ok=True)
    base = f"{nom}_{time.strftime('%Y%m%d-%H%M%S')}"
    i = 1
    while (dest / f"{base}.tif").exists():
        i += 1
        base = f"{nom}_{time.strftime('%Y%m%d-%H%M%S')}-{i}"
    tif, js = chemins_master(sortie, nom)
    shutil.copy2(tif, dest / f"{base}.tif")
    shutil.copy2(js, dest / f"{base}.json")
    return dest / f"{base}.tif"


def masters(source: Path, sortie: Path, *, previews: Path, reglages: Path, only: list[str] | None = None,
            force: bool = False, ecraser_retouches: bool = False, no_taches: bool = False,
            ppp: float | None = None, debug: bool = False, details: bool = False,
            progression: Progression | None = None, annuler: Annulation | None = None) -> Bilan:
    """Sources -> masters TIFF RGBA 16 bits + NOM.json (voir `lissa master`).

    `force` refait les masters existants, sauf les masters retouchés (`io.etat_master`) :
    ceux-là ne sont refaits qu'avec `ecraser_retouches` (qui suppose `force`), après une copie
    dans `<sortie>/_retouches/`."""
    progression, annuler = progression or _rien, annuler or _jamais
    if ecraser_retouches and not force:
        raise ErreurLot("--ecraser-retouches s'utilise avec --force")
    controler_masters(source, sortie, previews)
    fichiers = filtrer(lister_sources(source), only)
    if not fichiers:
        raise AucunePlanche("Aucune source à traiter.")
    doublons = collisions_sources(fichiers)
    if doublons:
        liste = "; ".join(", ".join(p.name for p in ps) for ps in doublons.values())
        raise ErreurLot(f"plusieurs sources pour le même nom ({liste}) : un seul fichier par planche")
    try:
        lot = chemin_defaut(reglages)
    except ErreurReglages as e:
        raise ErreurLot(str(e)) from e

    bilan = Bilan()
    for i, f in enumerate(fichiers):
        if annuler():
            bilan.annule = True
            break
        nom = f.stem
        progression(i, len(fichiers), nom)
        t0 = time.perf_counter()
        try:
            etat = etat_master(sortie, nom)
            if etat in ("lissa", "retouche") and not force:
                bilan.resultats.append(Resultat(nom, "ignore", message="master existant (--force pour refaire)"))
                continue
            if etat == "incomplet" and all(p.is_file() for p in chemins_master(sortie, nom)):
                bilan.resultats.append(Resultat(nom, "erreur", message=f"{nom}.json illisible : master non refait"))
                continue
            av_copie = []
            if etat == "retouche":
                if not ecraser_retouches:
                    bilan.resultats.append(Resultat(nom, "ignore", message=RETOUCHE_NON_REFAIT))
                    continue
                copie = garder_retouche(sortie, nom)
                av_copie.append(f"master retouché écrasé, copie gardée : {copie.as_posix()}")
            r, chemin_r = charger(nom, reglages, {"taches": False} if no_taches else None, lot={"ppp_reel": ppp})
            m = traiter(f, sortie, r, previews, debug=debug, chemin_reglages=chemin_r, chemin_lot=lot)
            bilan.resultats.append(Resultat(nom, "traite", av_copie + m.meta["avertissements"],
                                            duree=time.perf_counter() - t0))
        except (ErreurReglages, ErreurSource) as e:
            bilan.resultats.append(Resultat(nom, "erreur", message=str(e)))
        except Exception as e:  # noqa: BLE001
            bilan.resultats.append(Resultat(nom, "erreur", message=_message(e, details), duree=time.perf_counter() - t0))
    progression(len(bilan.resultats), len(fichiers), "")
    return bilan


# --- Exports -------------------------------------------------------------------

def controler_exports(masters_dir: Path, sortie: Path) -> None:
    if not masters_dir.is_dir():
        raise ErreurLot(f"dossier des masters introuvable : {masters_dir}")
    if dans(sortie, masters_dir):
        raise ErreurLot(f"{sortie} est dans le dossier des masters : écriture interdite")


def exports(masters_dir: Path, sortie: Path, *, formats: list[str], fonds: list[str], types: list[str],
            reglages: Path, only: list[str] | None = None, force: bool = False, marge: float | None = None,
            taille: float | None = None, eclaircir: float | None = None, point_noir: float | None = None, details: bool = False,
            progression: Progression | None = None, annuler: Annulation | None = None,
            forcer: set[str] | None = None) -> Bilan:
    """Masters -> pages PDF / TIFF (voir `lissa export`). `formats` et `fonds` déjà validés.

    `forcer` : planches dont les exports sont refaits même sans `force` (masters refaits)."""
    from lissa import export as ex
    from lissa.mise_en_page import ErreurMiseEnPage

    progression, annuler = progression or _rien, annuler or _jamais
    if not fonds or not formats:
        raise ErreurLot("au moins un format et un fond")
    controler_exports(masters_dir, sortie)
    chemins = filtrer(lister_masters(masters_dir), only)
    if not chemins:
        raise AucunePlanche("Aucun master trouvé.")

    ancien = ex.lire_rapport(sortie / "rapport.json")
    bilan, rapport = Bilan(), {}
    for i, c in enumerate(chemins):
        if annuler():
            bilan.annule = True
            break
        nom = c.stem
        progression(i, len(chemins), nom)
        t0 = time.perf_counter()
        refaire = force or (forcer is not None and nom in forcer)
        try:
            r, _ = charger(nom, reglages, {"marge": marge, "taille": taille, "tons_eclaircir": eclaircir,
                                           "point_noir": point_noir})
            tons, mep = ex.tons_page(r), ex.reglages_page(r)
            sha = empreinte(c)
            a_faire, ecraser, perimes, sans_empreinte, autres_tons, autre_mep = [], set(), [], [], [], []
            for f in formats:
                for fd in fonds:
                    cle = f"{f}_{ex.nom_fond(fd)}"
                    existe = all(ex.chemin_export(sortie, nom, f, fd, t).is_file() for t in types)
                    if refaire or not existe:
                        a_faire.append((f, fd))
                        continue
                    # Export existant : refait si son master a changé (empreinte notée), jamais d'après les dates.
                    note = ex.page_du_rapport(ancien, nom, f, fd).get("master_sha256")
                    if note is None:
                        sans_empreinte.append(cle)
                    elif note != sha:
                        a_faire.append((f, fd))
                        ecraser.add((f, fd))
                        perimes.append(cle)
                        continue
                    if (t_ancien := ex.tons_du_rapport(ancien, nom, f, fd)) is not None and t_ancien != tons:
                        autres_tons.append(cle)
                    if (m_ancien := ex.reglages_du_rapport(ancien, nom, f, fd)) is not None and any(
                            abs(v - mep[k]) > 1e-9 for k, v in m_ancien.items()):
                        autre_mep.append(cle)
            signal = []
            if sans_empreinte:
                signal.append(f"exports sans empreinte du master ({', '.join(sans_empreinte)}) : "
                              "master non vérifiable, --force pour refaire")
            if autres_tons:
                signal.append(f"exports existants faits avec d'autres tons ({', '.join(autres_tons)}) : "
                              "--force pour refaire")
            if autre_mep:
                signal.append(f"exports existants faits avec une autre mise en page ({', '.join(autre_mep)}) : "
                              "--force pour refaire")
            if not a_faire:
                msg = " · ".join(signal) if signal else "exports existants (--force pour refaire)"
                bilan.resultats.append(Resultat(nom, "ignore", message=msg))
                continue
            m = lire_master(c)
            pages, av = {}, list(m.avertissements) + signal
            if perimes:
                av.insert(0, f"master modifié depuis l'export : refait ({', '.join(perimes)})")
            for f, fd in a_faire:
                if annuler():
                    bilan.annule = True
                    break
                page = ex.rendre_page(m, f, fd, r)
                fichiers = []
                for t in types:
                    dest = ex.chemin_export(sortie, nom, f, fd, t)
                    if dest.is_file() and not refaire and (f, fd) not in ecraser:
                        continue
                    (ex.ecrire_pdf if t == "pdf" else ex.ecrire_tiff)(dest, page, r.export_ppp)
                    fichiers.append(chemin_relatif(dest, sortie) or dest.name)  # relatif aux exports
                mp = page.mise_en_page
                if mp.avertissement and mp.avertissement not in av:
                    av.append(mp.avertissement)
                pages[f"{f}_{ex.nom_fond(fd)}"] = {"fond": fd, "fond_u8": list(page.fond_u8),
                                                    "tons": page.tons, **mep, "mise_en_page": mp.vers_dict(),
                                                    "master_sha256": sha, "fichiers": fichiers}
                del page
            if pages:
                rapport[nom] = {"master": chemin_relatif(c, sortie) or c.name, "ppp_reel": m.meta.get("ppp_reel"),
                                "export_ppp": r.export_ppp, "marge": r.marge, "taille": r.taille,
                                "centrage_optique": r.centrage_optique, "avertissements": av, "pages": pages}
            del m
            if bilan.annule:
                av = av + [f"annulé après {len(pages)} page(s) sur {len(a_faire)}"]
            bilan.resultats.append(Resultat(nom, "traite", av, duree=time.perf_counter() - t0))
        except (ErreurReglages, ErreurMiseEnPage) as e:
            bilan.resultats.append(Resultat(nom, "erreur", message=str(e)))
        except Exception as e:  # noqa: BLE001
            bilan.resultats.append(Resultat(nom, "erreur", message=_message(e, details), duree=time.perf_counter() - t0))
        if bilan.annule:
            break
    progression(len(bilan.resultats), len(chemins), "")

    if rapport:
        ex.maj_rapport(sortie / "rapport.json", rapport)
        bilan.rapport = sortie / "rapport.json"
    return bilan


# --- Masters puis exports (interface) ----------------------------------------------

PhaseProgression = Callable[[str, int, int, str], None]  # (phase, fait, total, nom)


@dataclass
class BilanTout:
    masters: Bilan | None = None  # None : phase sautée (pas de source, rien à faire)
    exports: Bilan | None = None
    notes: list[str] = field(default_factory=list)  # phases sautées…

    @property
    def annule(self) -> bool:
        return any(b is not None and b.annule for b in (self.masters, self.exports))

    @property
    def erreurs(self) -> bool:
        return any(b is not None and b.erreurs for b in (self.masters, self.exports))


def tout(source: Path | None, masters_dir: Path, sortie: Path, *, previews: Path, reglages: Path,
         formats: list[str], fonds: list[str], types: list[str], refaire_masters: bool = False,
         ecraser_retouches: bool = False, refaire_exports: bool = False, marge: float | None = None,
         taille: float | None = None, ppp: float | None = None,
         progression: PhaseProgression | None = None, annuler: Annulation | None = None) -> BilanTout:
    """Masters manquants (ou tous si `refaire_masters`, sauf les retouchés sans `ecraser_retouches`),
    puis exports de tous les masters du dossier.

    Les exports d'une planche dont le master vient d'être (re)fait sont refaits. Toujours une
    planche à la fois. Paramètres invalides : `ErreurLot`, avant toute écriture.
    """
    suivre = progression or (lambda *_a: None)
    annuler = annuler or _jamais
    if not fonds or not formats or not types:
        raise ErreurLot("au moins un format, un type de fichier (PDF / TIFF) et un fond")
    if source is not None:
        controler_masters(source, masters_dir, previews)
        for libelle, d in (("exports", sortie), ("réglages", reglages)):
            if dans(d, dossier_source(source)):
                raise ErreurLot(f"le dossier des {libelle} est dans le dossier source : écriture interdite")
    if dans(sortie, masters_dir):
        raise ErreurLot(f"{sortie} est dans le dossier des masters : écriture interdite")

    bilan = BilanTout()
    if source is None:
        bilan.notes.append("Pas de dossier source : masters non faits.")
    else:
        try:
            bilan.masters = masters(source, masters_dir, previews=previews, reglages=reglages,
                                    force=refaire_masters, ecraser_retouches=ecraser_retouches, ppp=ppp,
                                    progression=lambda f, t, n: suivre("masters", f, t, n), annuler=annuler)
        except AucunePlanche as e:
            bilan.notes.append(f"Masters : {e}")
    if bilan.annule:
        return bilan
    faits = {r.nom for r in bilan.masters.resultats if r.statut == "traite"} if bilan.masters else set()
    if not masters_dir.is_dir():
        bilan.notes.append("Exports : aucun master.")
        return bilan
    try:
        bilan.exports = exports(masters_dir, sortie, formats=formats, fonds=fonds, types=types, reglages=reglages,
                                force=refaire_exports, forcer=faits, marge=marge, taille=taille,
                                progression=lambda f, t, n: suivre("exports", f, t, n), annuler=annuler)
    except AucunePlanche as e:
        bilan.notes.append(f"Exports : {e}")
    return bilan


# --- État des planches (interface) ------------------------------------------------

@dataclass
class EtatPlanche:
    nom: str
    source: Path | None  # None : master sans source dans le dossier choisi
    master: bool
    exports: list[str] = field(default_factory=list)  # ex. ["A4_blanc", "A4_creme"] (PDF ou TIFF présent)
    etat_master: str = "absent"  # voir `io.etat_master` : absent | incomplet | lissa | retouche


ORDRE_FORMATS = {"A5": 0, "A4": 1, "A3": 2}


def _cle_export(p: Path, fmt: str) -> tuple[str, str] | None:
    """(nom, "A4_blanc") d'un fichier `exports/<FMT>/NOM_<FMT>_<fond>.(pdf|tif)`, sinon None."""
    if p.suffix.lower() not in (".pdf", ".tif") or f"_{fmt}_" not in p.stem:
        return None
    nom, _, fond = p.stem.rpartition(f"_{fmt}_")
    return (nom, f"{fmt}_{fond}") if nom and fond else None


def _trier_cles(cles) -> list[str]:
    return sorted(cles, key=lambda k: (ORDRE_FORMATS.get(k.split("_")[0], 9), k))


def _exports_de(sortie: Path | None, seul: str | None = None) -> dict[str, set[str]]:
    """{nom: {"A4_blanc", ...}} d'après les fichiers `exports/<FMT>/NOM_<FMT>_<fond>.(pdf|tif)`
    (`seul` : cette planche seulement)."""
    trouves: dict[str, set[str]] = {}
    if sortie is None or not sortie.is_dir():
        return trouves
    for d in sortie.iterdir():
        if not d.is_dir():
            continue
        for p in d.iterdir():
            if seul is not None and not p.name.startswith(f"{seul}_"):
                continue
            if (c := _cle_export(p, d.name)) is not None and (seul is None or c[0] == seul):
                trouves.setdefault(c[0], set()).add(c[1])
    return trouves


def etat_planches(source: Path | None, masters_dir: Path | None, sortie: Path | None) -> list[EtatPlanche]:
    """Planches du lot : sources du dossier choisi, plus les masters sans source. Lecture seule."""
    sources = {p.stem: p for p in lister_sources(source)} if source is not None and source.exists() else {}
    noms_masters = ({p.stem for p in lister_masters(masters_dir)}
                    if masters_dir is not None and masters_dir.is_dir() else set())
    exp = _exports_de(sortie)
    etats = []
    for nom in sorted(set(sources) | noms_masters):
        em = etat_master(masters_dir, nom) if nom in noms_masters else "absent"
        etats.append(EtatPlanche(nom, sources.get(nom), em in ("lissa", "retouche"), _trier_cles(exp.get(nom, ())), em))
    return etats


def etat_planche(nom: str, source: Path | None, masters_dir: Path | None, sortie: Path | None) -> EtatPlanche:
    """État d'une seule planche (ligne relue pendant « Traiter »), sans relire tout le dossier. Lecture seule."""
    em = etat_master(masters_dir, nom) if masters_dir is not None and masters_dir.is_dir() else "absent"
    cles = _trier_cles(_exports_de(sortie, seul=nom).get(nom, ()))
    return EtatPlanche(nom, source, em in ("lissa", "retouche"), cles, em)


def infos_planche(nom: str, masters_dir: Path | None, sortie: Path | None, reglages: Path | None,
                  cles: list[str], marge: float | None = None, taille: float | None = None
                  ) -> tuple[dict[str, str], list[str]]:
    """Cadre « Planche choisie » de l'interface : état de chaque export présent et alertes notées.

    État (mêmes règles que `exports`) : `à jour`, `périmé` (master modifié), `master non vérifiable`
    (pas d'empreinte notée), `autre mise en page`, `autres tons`, `hors rapport`. Alertes :
    `avertissements` de NOM.json et de rapport.json. Lecture seule ; aucune erreur levée."""
    from lissa import export as ex

    alertes: list[str] = []
    sha = None
    if masters_dir is not None:
        tif, js = chemins_master(masters_dir, nom)
        try:
            alertes += json.loads(js.read_text(encoding="utf-8")).get("avertissements") or []
        except (OSError, ValueError, AttributeError):
            pass
        try:
            sha = empreinte(tif) if tif.is_file() else None
        except OSError:
            pass
    rapport = ex.lire_rapport(sortie / "rapport.json") if sortie is not None else {}
    alertes += [a for a in rapport.get(nom, {}).get("avertissements") or [] if a not in alertes]
    try:
        r, _ = charger(nom, reglages, {"marge": marge, "taille": taille, "tons_eclaircir": None,
                                       "point_noir": None})
        tons, mep = ex.tons_page(r), ex.reglages_page(r)
    except (ErreurReglages, OSError, ValueError):
        tons = mep = None
    etats = {}
    for cle in cles:
        fmt, _, suffixe = cle.partition("_")
        fond = suffixe if suffixe in ("blanc", "creme") else f"#{suffixe}"
        page = ex.page_du_rapport(rapport, nom, fmt, fond)
        if not page:
            etats[cle] = "hors rapport"
        elif page.get("master_sha256") is None:
            etats[cle] = "master non vérifiable"
        elif sha is not None and page["master_sha256"] != sha:
            etats[cle] = "périmé (master modifié)"
        elif mep is not None and (m := ex.reglages_du_rapport(rapport, nom, fmt, fond)) is not None and any(
                abs(v - mep[k]) > 1e-9 for k, v in m.items()):
            etats[cle] = "autre mise en page"
        elif tons is not None and ex.tons_du_rapport(rapport, nom, fmt, fond) not in (None, tons):
            etats[cle] = "autres tons"
        else:
            etats[cle] = "à jour"
    return etats, alertes


def problemes_dossiers(source: Path | None, masters_dir: Path | None, sortie: Path | None,
                       reglages: Path | None = None) -> list[str]:
    """Contrôles d'écriture avant traitement (mêmes règles que la CLI)."""
    pbs = []
    if source is not None and source.exists():
        base = dossier_source(source)
        for libelle, d in (("masters", masters_dir), ("exports", sortie), ("réglages", reglages)):
            if d is not None and dans(d, base):
                pbs.append(f"Le dossier des {libelle} est dans le dossier source : écriture interdite.")
    if masters_dir is not None and sortie is not None and dans(sortie, masters_dir):
        pbs.append("Le dossier des exports est dans le dossier des masters : écriture interdite.")
    return pbs
