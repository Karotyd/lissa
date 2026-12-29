"""Paramètres par défaut. Surchargeables par planche dans reglages/NOM.yaml."""

from __future__ import annotations

from dataclasses import asdict, dataclass, field, fields

VERSION = "0.3.0"

# Ancien master (sans `tif_sha256` dans NOM.json) : retouché si son .tif est plus récent
# que son .json de plus de tant de secondes (étape 22 ; mesuré le 22/11 sur 314 masters
# Köhler : .tif plus ancien que le .json de 1 à 10 ms).
TOLERANCE_RETOUCHE_S = 60.0


@dataclass
class Reglages:
    # --- Général ---------------------------------------------------------------
    # Résolution réelle du scan. Le ppp écrit dans les JP2 BHL (800) est faux.
    ppp_reel: float = 325.0

    # --- Recadrage -------------------------------------------------------------
    recadrage_auto: bool = True
    # Surcharges manuelles : crop = [x, y, w, h] (après rotation), rotation en degrés.
    crop: list[int] | None = None
    rotation: float | None = None
    # Un pixel est "fond de scan" s'il est plus sombre que ce seuil (0..1).
    seuil_fond_scan: float = 0.15
    # Part minimale de fond de scan sur le pourtour pour considérer qu'un bord existe.
    bord_min_fraction: float = 0.02
    # En dessous de cet angle (degrés), on ne redresse pas.
    angle_min: float = 0.15
    # Marge intérieure retirée après détection d'un bord (mm).
    marge_interieure_mm: float = 1.0

    # --- Papier ----------------------------------------------------------------
    # Réduction pour les estimations à grande échelle.
    reduction: int = 8
    # Taille du noyau de fermeture pour estimer le fond local (mm).
    papier_fermeture_mm: float = 6.0
    # Un pixel est papier si sa clarté L est à moins de dL du fond local...
    papier_dL: float = 5.0
    # ... et si sa chromie diffère de moins de dC de celle du papier.
    papier_dC: float = 8.0
    # Exclusion autour des encres (mm), pour éviter les bords antialiasés.
    papier_marge_encre_mm: float = 0.4

    # --- Mise à plat -----------------------------------------------------------
    # Échelle de lissage de la carte d'éclairement (mm).
    aplat_sigma_mm: float = 8.0
    # Part minimale de papier dans une cellule réduite pour qu'elle serve d'appui.
    aplat_part_papier: float = 0.8
    # Zone centrale (fraction de chaque côté) donnant la teinte de référence du papier.
    aplat_zone_centre: float = 0.3
    # Part minimale de papier dans la zone centrale ; sinon la zone est élargie.
    aplat_centre_part_min: float = 0.05

    # --- Couleur crème (fond `creme`) ---------------------------------------------
    # Un canal est jugé écrêté si plus de cette part du papier central est à 255.
    creme_part_ecretee: float = 0.05
    # Pixels "non écrêtés" servant à estimer la teinte : éclairement de ce canal sous ce seuil.
    creme_eclairement_max: float = 0.93

    # --- Couleur vers alpha ----------------------------------------------------
    # Distance (0..1, mesure de GIMP), mesurée après le flou ci-dessous, sous laquelle un
    # pixel est transparent. Grain du papier aplati (flou 0,12 mm) : p99,9 = 0,055 à 0,082.
    seuil_transparence: float = 0.06
    # Flou (mm) appliqué au seul critère de transparence ; 0 = désactivé. 0,12 mm ≈ 1,5 px.
    alpha_flou_mm: float = 0.12
    # Second critère, sur la distance brute : garde traits fins et bords nets que le flou
    # affaiblit. Au-dessus du grain brut (p99,9 = 0,09 à 0,14) ; ajoute < 0,05 % de voile.
    seuil_transparence_brut: float = 0.15
    # Largeur de la rampe douce au-dessus du seuil de transparence.
    largeur_transition: float = 0.04
    # Distance au-delà de laquelle un pixel est totalement opaque (1.0 = comme GIMP).
    seuil_opacite: float = 1.0
    # Ignorer les écarts "plus clair que le papier" (physiquement : une encre ne fait qu'absorber).
    ignorer_plus_clair: bool = True

    # --- Taches ----------------------------------------------------------------
    taches: bool = True
    # Seuil d'alpha définissant une composante (0 : tout pixel non transparent).
    taches_alpha_min: float = 0.0
    # Aire maximale d'une tache (mm²).
    taches_aire_max_mm2: float = 0.5
    # Distance minimale à une encre "non tache" (mm) : zone tampon.
    # 1,5 mm : sur les 5 échantillons, 3 mm laissait des rousseurs près des figures sans
    # rien protéger de plus (point de « 81. », sores, pointillés sont à < 0,5 mm).
    taches_tampon_mm: float = 1.5
    # Petites composantes à moins de cette distance : même groupe.
    taches_groupe_mm: float = 1.5
    # Un groupe d'au moins ce nombre de petites composantes est protégé (motif serré).
    # Les groupes plus petits sont des rousseurs (vérifié sur les 5 échantillons).
    taches_groupe_min: int = 10
    # Dilatation du masque de suppression (px).
    taches_dilatation_px: int = 1
    # Secours : inpaint de la couleur et de l'alpha avant mise à 0.
    taches_inpaint: bool = False
    # Avertir au-delà de cette densité de taches supprimées (par dm² de planche recadrée).
    # Échantillons : 126 (0403) à 708 (0259) ; seuil juste au-dessus du maximum.
    taches_alerte_dm2: float = 800.0

    # --- Composition et tons d'export -----------------------------------------
    # Percentile de clarté des encres utilisé comme point noir (None = désactivé).
    # Appliqué à l'export (`fond.corriger_tons`), comme `tons_eclaircir`.
    point_noir: float | None = None
    # Éclaircissement des tons moyens à l'export (0 = neutre, borné à [0, 0.4]) :
    # courbe x + a·x·(1−x)² sur le rapport au fond, de pente 1 au fond (encres pâles
    # protégées). 0.26 ≈ γ 1,10 sur les tons moyens ; 0.4 ≈ γ 1,16.
    tons_eclaircir: float = 0.0

    # --- Export (mise en page) -------------------------------------------------
    # Résolution des pages exportées.
    export_ppp: float = 300.0
    # Marge minimale, en fraction du petit côté de la feuille (identique sur les 4 côtés).
    marge: float = 0.12
    # Taille de la planche en fraction de la zone utile (page − 2 marges), linéaire, entre 0,1 et 1
    # (0,75 = 75 % de la largeur ou de la hauteur disponible). 1 = la planche remplit la zone utile.
    taille: float = 1.0
    # Centrage optique : part du reste vertical (zone utile − planche) placée en haut.
    centrage_optique: float = 0.45
    # Avertir si la planche est agrandie au-delà de ce facteur (px sortie / px natifs).
    agrandissement_max: float = 1.5

    # Champs libres (non utilisés par le traitement) : nom lisible, notes…
    nom: str | None = None
    notes: str | None = None

    extra: dict = field(default_factory=dict, repr=False)

    def vers_dict(self) -> dict:
        d = asdict(self)
        d.pop("extra", None)
        return d

    @classmethod
    def noms_champs(cls) -> set[str]:
        return {f.name for f in fields(cls)} - {"extra"}

    def mm_vers_px(self, mm: float) -> float:
        return mm * self.ppp_reel / 25.4
