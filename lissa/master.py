"""Orchestration de l'étape 1 : source -> master RGBA 16 bits + NOM.json."""

from __future__ import annotations

import time
from dataclasses import dataclass, field
from pathlib import Path

import cv2
import numpy as np
from PIL import Image, ImageDraw

from lissa import config
from lissa.config import Reglages
from lissa.couleur import rgb_vers_hex, srgb_vers_lab, vers_u16
from lissa.etapes import alpha as etape_alpha
from lissa.etapes import aplat, papier, recadrage, taches
from lissa.fond import composer
from lissa.io import Master, chemin_relatif, ecrire_master, ecrire_png, numero_page
from lissa.sources import EXTENSIONS_JP2, ouvrir_source
from lissa.metriques import ecart_grille, grille_L

DEBUG_MAX = 1600  # côté max des images de debug


@dataclass
class Resultat:
    nom: str
    statut: str  # "traite" | "ignore" | "erreur"
    avertissements: list[str] = field(default_factory=list)
    message: str = ""
    duree: float = 0.0


def _rel(chemin: Path | None, base: Path) -> str | None:
    """Fichier de réglages noté relativement au dossier des masters (son nom seul si autre disque)."""
    return None if chemin is None else (chemin_relatif(chemin, base) or Path(chemin).name)


def _gris_rgb(m: np.ndarray) -> np.ndarray:
    return np.repeat(m[..., None], 3, axis=2)


def _surimpression(img: np.ndarray, masque: np.ndarray, couleur=(1.0, 0.0, 0.0), opacite=0.45) -> np.ndarray:
    out = img.copy()
    out[masque] = out[masque] * (1 - opacite) + np.asarray(couleur, np.float32) * opacite
    return out


def image_taches(img: np.ndarray, res: taches.ResultatTaches, chemin: Path, max_cote: int = 2000) -> None:
    """Vignette de la planche avec un cercle rouge autour de chaque tache supprimée."""
    h, w = img.shape[:2]
    s = min(1.0, max_cote / max(h, w))
    im = Image.fromarray(np.clip(np.rint(img * 255), 0, 255).astype(np.uint8))
    if s < 1:
        im = im.resize((int(w * s), int(h * s)), Image.Resampling.LANCZOS)
    d = ImageDraw.Draw(im)
    for x, y, r in res.centres:
        rr = max(6, r * s + 5)
        d.ellipse((x * s - rr, y * s - rr, x * s + rr, y * s + rr), outline=(230, 0, 0), width=2)
    d.text((10, 10), f"{len(res.centres)} taches supprimées", fill=(230, 0, 0))
    chemin.parent.mkdir(parents=True, exist_ok=True)
    im.save(chemin)


ECART_PPP_MAX = 0.15  # avertir si le ppp déclaré s'écarte de plus de 15 % de ppp_reel


def avertissement_ppp(source: Path, ppp_declare: float | None, ppp_reel: float) -> str | None:
    """Le ppp déclaré n'est qu'indicatif (seul `ppp_reel` compte) ; les JP2 BHL (800) sont connus faux."""
    if not ppp_declare or source.suffix.lower() in EXTENSIONS_JP2:
        return None
    if abs(ppp_declare - ppp_reel) / ppp_reel > ECART_PPP_MAX:
        return (f"ppp déclaré {ppp_declare:g} ≠ ppp_reel {ppp_reel:g} (écart > 15 %) : "
                f"vérifier --ppp, _defaut.yaml ou NOM.yaml")
    return None


def traiter(source: Path, sortie: Path, r: Reglages, previews: Path, debug: bool = False,
            chemin_reglages: Path | None = None, chemin_lot: Path | None = None) -> Master:
    nom = source.stem
    dbg = previews / "debug" / nom
    av: list[str] = []

    src = ouvrir_source(source)
    img0 = src.image
    av += src.avertissements
    a_ppp = avertissement_ppp(source, src.infos.get("ppp_declare"), r.ppp_reel)
    if a_ppp:
        av.append(a_ppp)
    img, geo = recadrage.recadrer(img0, r)
    av += geo.avertissements
    if debug:
        ecrire_png(dbg / "01_recadre.png", img, DEBUG_MAX)

    # Papier + mise à plat.
    pap = papier.estimer(img, r)
    if pap.couverture < 0.30:
        av.append(f"papier peu fiable : couverture {pap.couverture:.0%}")
    # Mise à plat, normalisée sur le papier du centre ; la couleur papier retenue
    # est celle du papier aplati (pap.lab/srgb = mode avant aplat, pour trace).
    apl = aplat.mettre_a_plat(img, pap.masque, r)
    carte, plat = apl.carte, apl.plat

    L_avant = srgb_vers_lab(img)[..., 0]
    L_apres = srgb_vers_lab(plat)[..., 0]
    g_av, g_ap = grille_L(L_avant, pap.masque), grille_L(L_apres, pap.masque)
    std_av = float(L_avant[pap.masque].std())
    std_ap = float(L_apres[pap.masque].std())
    if ecart_grille(g_ap) > 1.5:
        av.append(f"vignettage résiduel : ΔL papier {ecart_grille(g_ap):.1f}")
    if apl.creme_note:
        av.append(f"crème : {apl.creme_note}")
    if debug:
        ecrire_png(dbg / "02_masque_papier.png", _surimpression(img, ~pap.masque), DEBUG_MAX)
        ecrire_png(dbg / "03_carte_eclairement.png", carte, DEBUG_MAX)
        ecrire_png(dbg / "04_aplati.png", plat, DEBUG_MAX)
        # Contraste exagéré du papier aplati : révèle dégradés et liserés.
        ref = np.asarray(apl.srgb, np.float32)
        ex = np.clip(0.5 + (plat - ref) * 8.0, 0, 1)
        ecrire_png(dbg / "04b_aplati_contraste_x8.png", ex, DEBUG_MAX)

    # Couleur vers alpha.
    encre, alpha = etape_alpha.couleur_vers_alpha(plat, apl.srgb, r)
    if debug:
        ecrire_png(dbg / "05_alpha.png", _gris_rgb(1.0 - alpha), DEBUG_MAX)

    # Taches.
    res_t = taches.ResultatTaches(np.zeros(alpha.shape, bool), [], 0, 0)
    if r.taches:
        res_t = taches.detecter(alpha, r)
        encre, alpha = taches.supprimer(encre, alpha, res_t, r)
        dens = taches.densite_dm2(len(res_t.centres), alpha.shape, r.ppp_reel)
        if dens > r.taches_alerte_dm2:
            av.append(f"taches nombreuses : {len(res_t.centres)} ({dens:.0f}/dm²)")
    image_taches(img, res_t, previews / f"{nom}_taches.png")

    # Contrat : là où alpha = 0 *dans le TIFF 16 bits*, la couleur stockée est la
    # couleur papier. On quantifie l'alpha d'abord : un alpha < 1/131070 tomberait
    # à 0 à l'écriture sans que sa couleur soit remplacée.
    if not (np.isfinite(encre).all() and np.isfinite(alpha).all()):
        raise ValueError("NaN ou infini dans le résultat du Couleur-vers-alpha")
    alpha = vers_u16(alpha).astype(np.float32) / 65535.0
    encre = np.clip(encre, 0.0, 1.0)
    encre[alpha <= 0] = np.asarray(apl.srgb, np.float32)

    h, w = alpha.shape
    meta = {
        "nom": nom,
        "version": config.VERSION,
        "date": time.strftime("%Y-%m-%dT%H:%M:%S"),
        # Pas de chemin absolu (étape 27) : nom de la source, et chemin relatif au dossier des
        # masters (None si autre disque) ; la source est d'abord cherchée par son nom (--source).
        "source_nom": source.name,
        "source_rel": chemin_relatif(source, sortie),
        "page": numero_page(nom),
        "dimensions": [w, h],
        "ppp_reel": r.ppp_reel,
        "alpha": "non premultiplie",
        "papier": {
            "srgb": [round(v, 6) for v in apl.srgb],
            "lab": [round(v, 3) for v in apl.lab],
            "hex": rgb_vers_hex(apl.srgb),
            "reference": "papier aplati, centre de la planche",
            "zone_centre": apl.zone_centre,
            "avant_aplat_lab": [round(v, 3) for v in pap.lab],
            # Fond `creme` : papier aplati, canaux écrêtés reconstruits (option B du 17/11).
            "creme": {
                "srgb": [round(v, 6) for v in apl.creme_srgb],
                "lab": [round(v, 3) for v in apl.creme_lab],
                "hex": rgb_vers_hex(apl.creme_srgb),
                "canaux_reconstruits": apl.canaux_ecretes,
            },
        },
        "geometrie": geo.vers_dict(),
        "reglages": r.vers_dict(),
        "reglages_fichier": _rel(chemin_reglages, sortie),
        "reglages_lot": _rel(chemin_lot, sortie),
        "source_infos": src.infos,
        "stats": {
            "couverture_papier": round(pap.couverture, 4),
            "aplat_ecart_grille_L_avant": round(ecart_grille(g_av), 3),
            "aplat_ecart_grille_L_apres": round(ecart_grille(g_ap), 3),
            "aplat_std_L_avant": round(std_av, 3),
            "aplat_std_L_apres": round(std_ap, 3),
            "papier_alpha_nul": round(float((alpha[pap.masque] <= 0).mean()), 4),
            "taches_supprimees": len(res_t.centres),
            "taches_par_dm2": round(taches.densite_dm2(len(res_t.centres), alpha.shape, r.ppp_reel), 1),
            "taches_candidates": res_t.candidates,
            "taches_protegees": res_t.protegees,
        },
        "avertissements": av,
    }
    m = Master(rgb=encre, alpha=alpha, meta=meta)
    if debug:
        ecrire_png(dbg / "06_blanc.png", composer(m, "blanc"), DEBUG_MAX)
        ecrire_png(dbg / "07_creme.png", composer(m, "creme"), DEBUG_MAX)
    ecrire_master(sortie, m)
    return m
