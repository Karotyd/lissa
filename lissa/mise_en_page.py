"""Mise en page d'une planche sur une feuille A5/A4/A3 (calcul pur, sans E/S).

Conventions (pixels de la page, à `export_ppp`) :
- marge minimale m = round(marge × petit côté de la feuille), sur les 4 côtés ;
- la planche est mise à l'échelle pour tenir dans `taille` × la zone utile (page − 2m),
  proportion linéaire (1 = elle remplit la zone utile) ;
- centrée en largeur ; en hauteur, le reste de la zone utile est partagé
  `centrage_optique` en haut, le complément en bas (marge du bas ≥ marge du haut) ;
- paysage si la planche est plus large que haute ;
- agrandissement = px de sortie / px natifs du master (× > 1 : on invente des pixels).
"""

from __future__ import annotations

from dataclasses import dataclass

from lissa.config import Reglages

# Formats ISO 216 en mm (portrait : largeur, hauteur).
FORMATS_MM: dict[str, tuple[float, float]] = {
    "A5": (148.0, 210.0),
    "A4": (210.0, 297.0),
    "A3": (297.0, 420.0),
}


TAILLE_MIN = 0.1  # borne basse de `taille` (fraction de la zone utile)


class ErreurMiseEnPage(ValueError):
    pass


@dataclass(frozen=True)
class MiseEnPage:
    format: str  # "A4"
    orientation: str  # "portrait" | "paysage"
    page_mm: tuple[float, float]  # largeur, hauteur
    page_px: tuple[int, int]  # largeur, hauteur
    image_px: tuple[int, int]  # taille de la planche sur la page
    position_px: tuple[int, int]  # coin haut-gauche (x, y)
    marge_px: int  # marge minimale demandée
    agrandissement: float  # px sortie / px natifs
    echelle: float  # taille imprimée / taille réelle de la planche
    avertissement: str | None

    @property
    def marges_px(self) -> dict[str, int]:
        x, y = self.position_px
        w, h = self.image_px
        pw, ph = self.page_px
        return {"haut": y, "bas": ph - y - h, "gauche": x, "droite": pw - x - w}

    def vers_dict(self) -> dict:
        return {
            "format": self.format,
            "orientation": self.orientation,
            "page_mm": list(self.page_mm),
            "page_px": list(self.page_px),
            "image_px": list(self.image_px),
            "position_px": list(self.position_px),
            "marges_px": self.marges_px,
            "agrandissement": round(self.agrandissement, 4),
            "echelle": round(self.echelle, 4),
            "avertissement": self.avertissement,
        }


def normaliser_format(fmt: str) -> str:
    f = fmt.strip().upper()
    if f not in FORMATS_MM:
        raise ErreurMiseEnPage(f"format inconnu : {fmt!r} (attendu : {', '.join(f.lower() for f in FORMATS_MM)})")
    return f


def mm_vers_px(mm: float, ppp: float) -> int:
    return int(round(mm * ppp / 25.4))


def mettre_en_page(largeur: int, hauteur: int, fmt: str, r: Reglages, ppp_reel: float | None = None) -> MiseEnPage:
    """Place une planche de `largeur` × `hauteur` px natifs (à `ppp_reel`) sur la feuille `fmt`."""
    f = normaliser_format(fmt)
    if largeur <= 0 or hauteur <= 0:
        raise ErreurMiseEnPage(f"dimensions invalides : {largeur} × {hauteur}")
    if not 0.0 <= r.marge < 0.5:
        raise ErreurMiseEnPage(f"marge invalide : {r.marge} (attendu 0 ≤ marge < 0,5)")
    if not (isinstance(r.taille, (int, float)) and TAILLE_MIN <= r.taille <= 1.0):
        raise ErreurMiseEnPage(f"taille invalide : {r.taille} (attendu {TAILLE_MIN:g} ≤ taille ≤ 1)")
    if not 0.0 <= r.centrage_optique <= 1.0:
        raise ErreurMiseEnPage(f"centrage_optique invalide : {r.centrage_optique}")
    ppp_reel = float(ppp_reel if ppp_reel is not None else r.ppp_reel)
    ppp = float(r.export_ppp)

    w_mm, h_mm = FORMATS_MM[f]
    orientation = "portrait"
    if largeur > hauteur:
        w_mm, h_mm = h_mm, w_mm
        orientation = "paysage"
    pw, ph = mm_vers_px(w_mm, ppp), mm_vers_px(h_mm, ppp)

    m = int(round(r.marge * min(pw, ph)))
    zw, zh = pw - 2 * m, ph - 2 * m
    facteur = float(r.taille) * min(zw / largeur, zh / hauteur)
    # Arrondi, puis borné à la zone utile (la marge minimale est toujours tenue).
    iw = min(zw, max(1, int(round(largeur * facteur))))
    ih = min(zh, max(1, int(round(hauteur * facteur))))

    x = m + (zw - iw) // 2
    y = m + int(round(r.centrage_optique * (zh - ih)))

    echelle = facteur * ppp_reel / ppp
    avert = None
    if facteur > r.agrandissement_max:
        avert = f"agrandissement ×{facteur:.2f} en {f} (au-delà de ×{r.agrandissement_max:g})"

    return MiseEnPage(
        format=f,
        orientation=orientation,
        page_mm=(w_mm, h_mm),
        page_px=(pw, ph),
        image_px=(iw, ih),
        position_px=(x, y),
        marge_px=m,
        agrandissement=facteur,
        echelle=echelle,
        avertissement=avert,
    )
