"""Interface graphique (PySide6) : `lissa ui` ou `lissa-ui` (sans terminal).

Étape 17 : choix des dossiers et liste des planches avec leur état.
Étape 18 : aperçu avant / après de la planche choisie (source | `composer(master, fond)`),
vue ajustée ou 1:1 synchronisée, fond blanc / crème / couleur.
Étape 19 : bouton « Traiter » (masters manquants puis exports, via `lissa.lot.tout`) dans un
`QThread`, avec progression, annulation et bilan ; ppp du lot écrit dans `<réglages>/_defaut.yaml` ;
derniers dossiers mémorisés (QSettings, seulement depuis `lancer`).
Étape 25 : « Ouvrir le master dans GIMP » (`lissa.gimp`, chemin de GIMP mémorisé), « Exporter cette
planche » (`lot.exports` sur la planche choisie, refait), champ « Taille », case « Écraser aussi les
masters retouchés ».
Étape 29 : refonte d'après la maquette (`docs/maquette-interface.md`) : deux colonnes, blocs 1. Dossiers
et 2. Réglages d'export repliables (état dans lissa-ui.ini), 3. Traiter ; liste relue planche par
planche pendant « Traiter » ; cadre « Planche choisie » (état des exports, alertes, actions) ;
ligne de résumé en couleur en tête du bilan.
"""

from __future__ import annotations

import json
import sys
import threading
from pathlib import Path

import numpy as np
from PySide6.QtCore import QObject, QPointF, QProcess, QRunnable, QSettings, Qt, QThread, QThreadPool, Signal
from PySide6.QtGui import QColor, QFont, QImage, QPainter, QPixmap, QTextCharFormat, QTextCursor
from PySide6.QtWidgets import (QApplication, QCheckBox, QColorDialog, QComboBox, QDoubleSpinBox, QFileDialog,
                               QFrame, QGraphicsPixmapItem, QGraphicsScene, QGraphicsView, QGridLayout, QGroupBox,
                               QHBoxLayout, QHeaderView, QLabel, QLineEdit, QMainWindow, QProgressBar,
                               QPushButton, QSizePolicy, QSpinBox, QSplitter, QTableWidget, QTableWidgetItem,
                               QTextEdit, QToolButton, QVBoxLayout, QWidget)

from lissa import __version__, lot
from lissa.apercu import CacheApercu, image_composee
from lissa.config import Reglages
from lissa.couleur import rgb_vers_hex
from lissa.fond import couleur_fond, valider_fond
from lissa.gimp import RAPPEL_ENREGISTREMENT, commande_ouvrir, trouver_gimp
from lissa.lot import etat_planche, etat_planches, infos_planche, problemes_dossiers
from lissa.reglages import ErreurReglages, ecrire_ppp_lot, ppp_du_lot

COLONNES = ("Planche", "Source", "Master", "Exports")
FONDS_MENU = (("Blanc", "blanc"), ("Crème", "creme"), ("Couleur…", None))
DOSSIERS = ("source", "masters", "exports", "reglages")
FORMATS_UI = ("A5", "A4", "A3")
COULEUR_DEFAUT = "#F2E8D0"
PHASES = {"masters": "Masters", "exports": "Exports"}
REFAIRE = "cocher « Refaire » pour refaire"
# Messages d'une planche ignorée qui ne sont pas répétés dans le bilan (le compte suffit).
EVIDENTS = ("master existant (--force pour refaire)", "exports existants (--force pour refaire)")
ETAT_MASTER = {"lissa": "présent", "retouche": "retouché", "incomplet": "incomplet", "absent": "à faire"}
TAILLE_DEFAUT_UI = 9  # valeur spéciale du champ « Taille » : « défaut » (config / NOM.yaml)
# Bouton « Traiter » large et coloré (maquette de l'étape 28).
STYLE_TRAITER = ("QPushButton { background-color: #1f5fbf; color: white; font-weight: bold; font-size: 15px;"
                 " border: none; border-radius: 4px; padding: 6px; }"
                 " QPushButton:hover { background-color: #2a6fd6; }"
                 " QPushButton:pressed { background-color: #184c99; }"
                 " QPushButton:disabled { background-color: #a9b4c4; color: #eef1f5; }")
COULEURS_RESUME = {"ok": "#1b7f2a", "alerte": "#c26a00", "erreur": "#b00020"}


def bilan_texte(b: lot.BilanTout) -> str:
    """Bilan lisible d'un traitement : comptes par phase, puis avertissements et erreurs par planche."""
    lignes = []
    for phase, bl in (("masters", b.masters), ("exports", b.exports)):
        if bl is None:
            continue
        n = {s: sum(1 for r in bl.resultats if r.statut == s) for s in ("traite", "ignore", "erreur")}
        lignes.append(f"{PHASES[phase]} : {n['traite']} fait(s), {n['ignore']} déjà présent(s), "
                      f"{n['erreur']} erreur(s)")
        for r in bl.resultats:
            details = list(r.avertissements)
            if r.statut == "erreur" or (r.statut == "ignore" and r.message not in EVIDENTS):
                details.append(r.message)
            for d in details:
                prefixe = "ERREUR " if r.statut == "erreur" else ""
                lignes.append(f"  • {r.nom} : {prefixe}{d.replace('--force pour refaire', REFAIRE)}")
    lignes += b.notes
    if b.annule:
        lignes.append("Annulé : les fichiers déjà faits sont gardés, « Traiter » reprend la suite.")
    return "\n".join(lignes) if lignes else "Rien à faire."


def resume_bilan(b: lot.BilanTout) -> tuple[str, str]:
    """Ligne de résumé en tête du bilan, et sa couleur : `ok`, `alerte` ou `erreur`."""
    def compte(bl, statut):
        return sum(1 for r in bl.resultats if r.statut == statut) if bl is not None else 0

    n_err = compte(b.masters, "erreur") + compte(b.exports, "erreur")
    n_al = sum(len(r.avertissements) for bl in (b.masters, b.exports) if bl is not None for r in bl.resultats)
    debut = "Annulé" if b.annule else "Fini"
    texte = (f"{debut} : {compte(b.masters, 'traite')} master(s) fait(s), {compte(b.exports, 'traite')} "
             f"planche(s) exportée(s), {n_err} erreur(s), {n_al} alerte(s)")
    return texte, "erreur" if n_err else "alerte" if (n_al or b.annule) else "ok"


def exporter_planche(nom: str, *, progression: lot.PhaseProgression | None = None,
                     annuler: lot.Annulation | None = None, **kw) -> lot.BilanTout:
    """Exports d'une seule planche, refaits (bouton « Exporter cette planche »)."""
    suivre = progression or (lambda *_a: None)
    b = lot.exports(only=[nom], force=True, progression=lambda f, t, n: suivre("exports", f, t, n),
                    annuler=annuler, **kw)
    return lot.BilanTout(exports=b)


class _Travail(QThread):
    """`lot.tout` (ou `fonction`) hors du fil de l'interface ; `arret` est consulté entre deux planches / pages."""

    progression = Signal(str, int, int, str)
    termine = Signal(object)  # BilanTout ou exception

    def __init__(self, parametres: dict, parent=None, fonction=None):
        super().__init__(parent)
        self.parametres = parametres
        self.fonction = fonction or lot.tout
        self.arret = threading.Event()

    def run(self) -> None:
        try:
            res = self.fonction(**self.parametres, progression=self.progression.emit, annuler=self.arret.is_set)
        except Exception as e:  # noqa: BLE001  (affiché dans le bilan)
            res = e
        self.termine.emit(res)


def _chemin(texte: str) -> Path | None:
    texte = texte.strip()
    return Path(texte) if texte else None


def qimage(img: np.ndarray) -> QImage:
    """Image RGB uint8 HxWx3 → QImage (copie : le tableau peut être libéré)."""
    img = np.ascontiguousarray(img)
    h, w = img.shape[:2]
    return QImage(img.data, w, h, 3 * w, QImage.Format.Format_RGB888).copy()


class VueImage(QGraphicsView):
    """Image ajustée à la vue, ou à 1:1 (un pixel de l'image = un pixel de l'écran)."""

    double_clic = Signal(float, float)  # point cliqué, en fraction de la largeur / hauteur

    def __init__(self):
        super().__init__()
        self.setScene(QGraphicsScene(self))
        self.item = QGraphicsPixmapItem()
        self.item.setTransformationMode(Qt.TransformationMode.SmoothTransformation)
        self.scene().addItem(self.item)
        self.texte = self.scene().addText("")
        self.setRenderHint(QPainter.RenderHint.SmoothPixmapTransform)
        self.setBackgroundBrush(QColor("#808080"))
        self.setFrameShape(QFrame.Shape.NoFrame)
        self.un_pour_un = False
        self.image: QImage | None = None

    def afficher(self, img: QImage | None, message: str = "") -> None:
        self.image = img
        self.item.setPixmap(QPixmap.fromImage(img) if img is not None else QPixmap())
        self.texte.setPlainText("" if img is not None else message)
        self.scene().setSceneRect(self.item.boundingRect() if img is not None else self.texte.boundingRect())
        self.ajuster()

    def ajuster(self) -> None:
        self.resetTransform()
        if self.image is not None and not self.un_pour_un:
            self.fitInView(self.item, Qt.AspectRatioMode.KeepAspectRatio)

    def resizeEvent(self, e) -> None:
        super().resizeEvent(e)
        self.ajuster()

    def mouseDoubleClickEvent(self, e) -> None:
        if self.image is not None:
            p = self.mapToScene(e.position().toPoint())
            self.double_clic.emit(p.x() / self.image.width(), p.y() / self.image.height())

    def centrer(self, fx: float, fy: float) -> None:
        if self.image is not None:
            self.centerOn(QPointF(fx * self.image.width(), fy * self.image.height()))


class _Signaux(QObject):
    fini = Signal(int, object)


def _essayer(f):
    try:
        return f()
    except Exception as e:  # noqa: BLE001  (affiché dans l'aperçu)
        return e


class _Tache(QRunnable):
    def __init__(self, n: int, fonction, signaux: _Signaux):
        super().__init__()
        self.n, self.fonction, self.signaux = n, fonction, signaux

    def run(self) -> None:
        self.signaux.fini.emit(self.n, _essayer(self.fonction))


class BlocRepliable(QWidget):
    """Bloc à titre cliquable (▾ déplié / ▸ replié) ; replié, le titre porte un résumé (étape 29)."""

    bascule = Signal(bool)  # replié ou non, par un clic de l'utilisateur seulement

    def __init__(self, titre: str, contenu: QWidget, nom: str):
        super().__init__()
        self.setObjectName(f"bloc_{nom}")
        self.titre, self.contenu, self.resume, self.replie = titre, contenu, "", False
        self.bouton = QToolButton()
        self.bouton.setObjectName(f"titre_{nom}")
        self.bouton.setToolButtonStyle(Qt.ToolButtonStyle.ToolButtonTextBesideIcon)
        self.bouton.setAutoRaise(True)
        self.bouton.setStyleSheet("QToolButton { font-weight: bold; }")
        self.bouton.setSizePolicy(QSizePolicy.Policy.Ignored, QSizePolicy.Policy.Fixed)
        self.bouton.clicked.connect(lambda: self.replier(not self.replie, utilisateur=True))
        lv = QVBoxLayout(self)
        lv.setContentsMargins(0, 0, 0, 0)
        lv.setSpacing(2)
        lv.addWidget(self.bouton)
        lv.addWidget(contenu)
        self._maj()

    def replier(self, oui: bool, utilisateur: bool = False) -> None:
        self.replie = oui
        self.contenu.setHidden(oui)
        self._maj()
        if utilisateur:
            self.bascule.emit(oui)

    def mettre_resume(self, resume: str, infobulle: str = "") -> None:
        self.resume = resume
        self.bouton.setToolTip(infobulle)
        self._maj()

    def _maj(self) -> None:
        self.bouton.setArrowType(Qt.ArrowType.RightArrow if self.replie else Qt.ArrowType.DownArrow)
        self.bouton.setText(f"{self.titre} : {self.resume}" if self.replie and self.resume else self.titre)


def _court(texte: str, n: int = 16) -> str:
    return texte if len(texte) <= n else texte[:n - 1] + "…"


def _cadre(*widgets: QWidget) -> QFrame:
    """Contenu d'un bloc : widgets empilés, légèrement en retrait."""
    f = QFrame()
    lv = QVBoxLayout(f)
    lv.setContentsMargins(14, 0, 0, 4)
    for w in widgets:
        if isinstance(w, QWidget):
            lv.addWidget(w)
        else:
            lv.addLayout(w)
    return f


class FenetreLissa(QMainWindow):
    def __init__(self, source: Path | None = None, masters: Path | None = None, exports: Path | None = None,
                 synchrone: bool = False, reglages: Path | None = None, parametres: QSettings | None = None):
        super().__init__()
        self.setWindowTitle(f"LISSA {__version__}")
        # Écran visé : 1920×1080 (maquette de l'étape 28).
        self.resize(1600, 960)
        self.setMinimumSize(1280, 800)
        # Aperçu calculé hors du fil de l'interface, un calcul à la fois (mémoire : règle « une planche à la fois » de CLAUDE.md).
        # `synchrone` : calcul direct (tests).
        self.synchrone = synchrone
        self.pool = QThreadPool(self)
        self.pool.setMaxThreadCount(1)
        self.signaux = _Signaux()
        self.signaux.fini.connect(self._apercu_pret)
        self.cache = CacheApercu()
        self.n_demande = 0
        self.en_cours = 0
        self.fond = "blanc"
        self.centre_1_1: tuple[float, float] | None = None
        self.etats = []
        self.problemes: list[str] = []
        # Planche en cours de traitement (nom, phase) : sa ligne est relue quand la suivante commence.
        self.planche_en_cours: tuple[str, str] | None = None
        # Derniers dossiers utilisés : QSettings fourni par `lancer` (aucun dans les tests).
        self.parametres = parametres
        self.travail: _Travail | None = None
        self.reglages_vus: Path | None = None
        self.couleur_export = COULEUR_DEFAUT
        # Chemin de GIMP choisi à la main (mémorisé dans lissa-ui.ini), sinon recherche automatique.
        self.gimp_choisi = str(parametres.value("gimp/chemin", "")) if parametres is not None else ""

        self.champs: dict[str, QLineEdit] = {}
        grille = QGridLayout()
        donnes = {"source": source, "masters": masters, "exports": exports, "reglages": reglages}
        defauts = {"source": Path("source") if Path("source").is_dir() else None, "masters": Path("masters"),
                   "exports": Path("exports"), "reglages": Path("reglages")}
        # Dossier mémorisé introuvable (projet ou données déplacés) : dossier par défaut, et
        # message tant que le champ n'a pas été changé (étape 27). Masters, exports, réglages :
        # pas encore créés, ils restent valables si leur dossier parent existe.
        self.memo_introuvables: dict[str, tuple[str, str]] = {}
        for cle in DOSSIERS:
            memo = str(parametres.value(f"dossiers/{cle}", "")) if parametres is not None else ""
            if donnes[cle] is not None:
                defauts[cle] = donnes[cle]
            elif memo and (Path(memo).is_dir() or (cle != "source" and Path(memo).parent.is_dir())):
                defauts[cle] = Path(memo)
            elif memo:
                d = defauts[cle]
                self.memo_introuvables[cle] = (memo, str(d) if d is not None else "")
        libelles = {"source": "Sources (lecture seule)", "masters": "Masters", "exports": "Exports",
                    "reglages": "Réglages du lot"}
        for i, cle in enumerate(DOSSIERS):
            champ = QLineEdit(str(defauts[cle]) if defauts[cle] is not None else "")
            champ.setObjectName(f"champ_{cle}")
            champ.editingFinished.connect(self.actualiser)
            bouton = QPushButton("…")
            bouton.setToolTip("Choisir le dossier")
            bouton.setFixedWidth(32)
            bouton.clicked.connect(lambda _=False, c=cle: self.choisir(c))
            grille.addWidget(QLabel(libelles[cle]), i, 0)
            grille.addWidget(champ, i, 1)
            grille.addWidget(bouton, i, 2)
            self.champs[cle] = champ
        # ppp du lot : écrit dans <réglages>/_defaut.yaml, ne touche que les masters (bloc 1, maquette).
        self.ppp = QSpinBox()
        self.ppp.setObjectName("ppp")
        self.ppp.setRange(30, 10000)
        self.ppp.setToolTip("ppp réel du lot, écrit dans <réglages>/_defaut.yaml (NOM.yaml l'emporte). "
                            "Ne change que les masters faits ou refaits.")
        ligne_ppp = QHBoxLayout()
        ligne_ppp.addWidget(QLabel("ppp du lot"))
        ligne_ppp.addWidget(self.ppp)
        ligne_ppp.addWidget(QLabel("(masters faits ou refaits)"))
        ligne_ppp.addStretch(1)
        self.bloc_dossiers = BlocRepliable("1. Dossiers", _cadre(grille, ligne_ppp), "dossiers")

        self.table = QTableWidget(0, len(COLONNES))
        self.table.setHorizontalHeaderLabels(COLONNES)
        self.table.setEditTriggers(QTableWidget.EditTrigger.NoEditTriggers)
        self.table.setSelectionBehavior(QTableWidget.SelectionBehavior.SelectRows)
        self.table.setSelectionMode(QTableWidget.SelectionMode.SingleSelection)
        self.table.verticalHeader().setVisible(False)
        entete = self.table.horizontalHeader()
        entete.setSectionResizeMode(QHeaderView.ResizeMode.ResizeToContents)
        entete.setStretchLastSection(True)
        self.table.itemSelectionChanged.connect(self.afficher_apercu)

        self.etat = QLabel()
        self.etat.setObjectName("etat_liste")
        self.alerte = QLabel()
        self.alerte.setObjectName("alerte")
        self.alerte.setWordWrap(True)
        self.alerte.setStyleSheet("color: #b00020; font-weight: bold;")
        actualiser = QPushButton("Actualiser")
        actualiser.clicked.connect(self.actualiser)
        titre_liste = QLabel("Planches")
        titre_liste.setStyleSheet("font-weight: bold;")
        tete = QHBoxLayout()
        tete.addWidget(titre_liste)
        tete.addWidget(self.etat, 1)
        tete.addWidget(actualiser)
        liste = QWidget()
        ll = QVBoxLayout(liste)
        ll.setContentsMargins(0, 0, 0, 0)
        ll.addLayout(tete)
        ll.addWidget(self.table, 1)

        self.journal = QTextEdit()
        self.journal.setObjectName("journal")
        self.journal.setReadOnly(True)
        self.journal.setAcceptRichText(False)
        self.journal.setPlaceholderText("Bilan du dernier traitement.")
        titre_journal = QLabel("Journal")
        titre_journal.setStyleSheet("font-weight: bold;")
        bas = QWidget()
        lj = QVBoxLayout(bas)
        lj.setContentsMargins(0, 0, 0, 0)
        lj.addWidget(titre_journal)
        lj.addWidget(self.journal, 1)
        self.partage_liste = QSplitter(Qt.Orientation.Vertical)
        self.partage_liste.addWidget(liste)
        self.partage_liste.addWidget(bas)
        self.partage_liste.setStretchFactor(0, 3)
        self.partage_liste.setStretchFactor(1, 1)
        self.partage_liste.setChildrenCollapsible(False)

        gauche = QWidget()
        lg = QVBoxLayout(gauche)
        lg.setContentsMargins(0, 0, 4, 0)
        lg.addWidget(self.bloc_dossiers)
        lg.addWidget(self._bloc_reglages())
        lg.addWidget(self._bloc_traiter())
        lg.addWidget(self.partage_liste, 1)
        gauche.setMinimumWidth(500)

        self.partage = QSplitter(Qt.Orientation.Horizontal)
        self.partage.addWidget(gauche)
        self.partage.addWidget(self._panneau_apercu())
        self.partage.setStretchFactor(0, 0)
        self.partage.setStretchFactor(1, 1)
        self.partage.setSizes([540, 1060])
        self.partage.setChildrenCollapsible(False)

        corps = QVBoxLayout()
        corps.addWidget(self.alerte)
        corps.addWidget(self.partage, 1)
        centre = QWidget()
        centre.setLayout(corps)
        self.setCentralWidget(centre)

        # Blocs repliés : état mémorisé dans lissa-ui.ini (le dépliage sur alerte ne l'est pas).
        for bloc, cle in ((self.bloc_dossiers, "dossiers"), (self.bloc_reglages, "reglages")):
            if parametres is not None and str(parametres.value(f"blocs/{cle}", "false")).lower() == "true":
                bloc.replier(True)
            bloc.bascule.connect(lambda oui, c=cle: self._memoriser_bloc(c, oui))
        self.actualiser()

    def _memoriser_bloc(self, cle: str, replie: bool) -> None:
        if self.parametres is not None:
            self.parametres.setValue(f"blocs/{cle}", "true" if replie else "false")
            self.parametres.sync()

    def _bloc_reglages(self) -> QWidget:
        def cases(libelles, coches, nom):
            d = {}
            for lb in libelles:
                c = QCheckBox(lb)
                c.setObjectName(f"{nom}_{lb}")
                c.setChecked(lb in coches)
                c.toggled.connect(self._maj_resumes)
                d[lb] = c
            return d

        self.cases_formats = cases(FORMATS_UI, ("A4",), "format")
        self.cases_types = cases(("PDF", "TIFF"), ("PDF", "TIFF"), "type")
        self.cases_fonds = cases(("Blanc", "Crème", "Couleur"), ("Blanc",), "fond")
        self.bouton_couleur = QPushButton(self.couleur_export)
        self.bouton_couleur.setToolTip("Couleur du fond « Couleur »")
        self.bouton_couleur.clicked.connect(self._choisir_couleur_export)

        self.marge = QDoubleSpinBox()
        self.marge.setObjectName("marge")
        self.marge.setRange(0.0, 40.0)
        self.marge.setSingleStep(0.5)
        self.marge.setDecimals(1)
        self.marge.setSuffix(" %")
        self.marge.setSpecialValueText("défaut")
        self.marge.setToolTip(f"Marge minimale, en % du petit côté de la feuille. « défaut » : NOM.yaml, "
                              f"sinon {Reglages().marge * 100:g} %. Une valeur ici l'emporte sur NOM.yaml.")
        self.marge.valueChanged.connect(self._maj_resumes)
        self.taille = QSpinBox()
        self.taille.setObjectName("taille")
        self.taille.setRange(TAILLE_DEFAUT_UI, 100)
        self.taille.setSingleStep(5)
        self.taille.setSuffix(" %")
        self.taille.setSpecialValueText("défaut")
        self.taille.setToolTip(f"Taille de la planche, en % de la zone utile (page moins les marges), de 10 à 100 %. "
                               f"« défaut » : NOM.yaml, sinon {Reglages().taille * 100:g} %. "
                               "Une valeur ici l'emporte sur NOM.yaml.")
        self.taille.valueChanged.connect(self._maj_resumes)
        self.refaire_masters = QCheckBox("Refaire les masters existants")
        self.refaire_masters.setObjectName("refaire_masters")
        self.refaire_masters.setToolTip("Les masters retouchés ne sont pas refaits (voir la case suivante).")
        self.ecraser_retouches = QCheckBox("Écraser aussi les masters retouchés (copie gardée)")
        self.ecraser_retouches.setObjectName("ecraser_retouches")
        self.ecraser_retouches.setToolTip("Le master retouché est d'abord copié dans <masters>/_retouches/, puis refait.")
        self.ecraser_retouches.setEnabled(False)
        self.refaire_masters.toggled.connect(self._maj_ecraser)
        self.refaire_exports = QCheckBox("Refaire les exports existants")
        self.refaire_exports.setObjectName("refaire_exports")
        self.refaire_exports.setToolTip("Les exports d'un master refait sont toujours refaits.")
        for c in (self.refaire_masters, self.ecraser_retouches, self.refaire_exports):
            c.toggled.connect(self._maj_resumes)

        lignes = []
        for titre, groupe in (("Formats", self.cases_formats), ("Fichiers", self.cases_types),
                              ("Fonds", self.cases_fonds)):
            lh = QHBoxLayout()
            etiquette = QLabel(titre)
            etiquette.setFixedWidth(60)
            lh.addWidget(etiquette)
            for c in groupe.values():
                lh.addWidget(c)
            if groupe is self.cases_fonds:
                lh.addWidget(self.bouton_couleur)
            lh.addStretch(1)
            lignes.append(lh)
        lmt = QHBoxLayout()
        for titre, champ in (("Marge", self.marge), ("Taille", self.taille)):
            etiquette = QLabel(titre)
            if titre == "Marge":
                etiquette.setFixedWidth(60)
            lmt.addWidget(etiquette)
            lmt.addWidget(champ)
            lmt.addSpacing(16)
        lmt.addStretch(1)
        lignes.append(lmt)
        decale = QWidget()
        ld = QHBoxLayout(decale)
        ld.setContentsMargins(20, 0, 0, 0)
        ld.addWidget(self.ecraser_retouches)
        self.bloc_avancees = BlocRepliable("Options avancées",
                                           _cadre(self.refaire_masters, decale, self.refaire_exports), "avancees")
        self.bloc_avancees.bouton.setStyleSheet("QToolButton { font-weight: normal; }")
        self.bloc_avancees.replier(True)
        self.bloc_reglages = BlocRepliable("2. Réglages d'export", _cadre(*lignes, self.bloc_avancees), "reglages")
        return self.bloc_reglages

    def _bloc_traiter(self) -> QWidget:
        self.bouton_traiter = QPushButton("Traiter")
        self.bouton_traiter.setObjectName("traiter")
        self.bouton_traiter.setToolTip("Masters manquants, puis exports de tous les masters du dossier")
        self.bouton_traiter.setMinimumHeight(40)
        self.bouton_traiter.setStyleSheet(STYLE_TRAITER)
        self.bouton_traiter.clicked.connect(self.traiter)
        self.bouton_annuler = QPushButton("Annuler")
        self.bouton_annuler.setObjectName("annuler")
        self.bouton_annuler.setMinimumHeight(40)
        self.bouton_annuler.setEnabled(False)
        self.bouton_annuler.setToolTip("S'arrête après la planche (ou la page) en cours")
        self.bouton_annuler.clicked.connect(self.annuler)
        self.barre = QProgressBar()
        self.barre.setObjectName("barre")
        self.barre.setTextVisible(True)
        self.barre.setValue(0)
        self.avancement = QLabel()
        self.avancement.setObjectName("avancement")

        boutons = QHBoxLayout()
        boutons.addWidget(self.bouton_traiter, 2)
        boutons.addWidget(self.bouton_annuler, 1)
        self.bloc_traiter = QGroupBox("3. Traiter")
        self.bloc_traiter.setObjectName("bloc_traiter")
        self.bloc_traiter.setStyleSheet("QGroupBox { font-weight: bold; } QGroupBox * { font-weight: normal; }")
        lb = QVBoxLayout(self.bloc_traiter)
        lb.addLayout(boutons)
        lb.addWidget(self.barre)
        lb.addWidget(self.avancement)
        self.reglables = [*self.champs.values(), *self.cases_formats.values(), *self.cases_types.values(),
                          *self.cases_fonds.values(), self.bouton_couleur, self.marge, self.taille, self.ppp,
                          self.refaire_masters, self.ecraser_retouches, self.refaire_exports, self.bouton_traiter]
        return self.bloc_traiter

    def _maj_resumes(self) -> None:
        """Résumés des blocs repliés (étape 29) et compte des options avancées cochées."""
        noms = [(cle, self.champs[cle].text().strip()) for cle in ("source", "masters", "exports")]
        self.bloc_dossiers.mettre_resume(
            " / ".join(_court(Path(t).name or t) if t else "—" for _, t in noms),
            "\n".join(f"{c} : {t or '—'}" for c, t in noms + [("réglages", self.champs["reglages"].text().strip())]))
        parties = [", ".join(f for f, c in self.cases_formats.items() if c.isChecked()) or "aucun format",
                   "+".join(t for t, c in self.cases_types.items() if c.isChecked()) or "aucun fichier",
                   "+".join(self.couleur_export if f == "Couleur" else f.lower()
                            for f, c in self.cases_fonds.items() if c.isChecked()) or "aucun fond"]
        if self.marge.value() > 0:
            parties.append(f"marge {self.marge.value():g} %")
        if self.taille.value() > TAILLE_DEFAUT_UI:
            parties.append(f"taille {self.taille.value()} %")
        avancees = sum(c.isChecked() for c in (self.refaire_masters, self.ecraser_retouches, self.refaire_exports))
        if avancees:
            parties.append("refaire")
        self.bloc_reglages.mettre_resume(", ".join(parties))
        self.bloc_avancees.titre = f"Options avancées ({avancees} cochée{'s' if avancees > 1 else ''})" \
            if avancees else "Options avancées"
        self.bloc_avancees._maj()

    def _maj_ecraser(self) -> None:
        """« Écraser aussi les masters retouchés » : seulement avec « Refaire les masters existants »."""
        self.ecraser_retouches.setEnabled(self.refaire_masters.isChecked() and self.travail is None)
        if not self.refaire_masters.isChecked():
            self.ecraser_retouches.setChecked(False)

    def _choisir_couleur_export(self) -> None:
        c = QColorDialog.getColor(QColor(self.couleur_export), self, "Couleur du fond d'export")
        if c.isValid():
            self.couleur_export = c.name().upper()
            self.bouton_couleur.setText(self.couleur_export)
            self.cases_fonds["Couleur"].setChecked(True)
            self._maj_resumes()

    def _panneau_apercu(self) -> QWidget:
        self.choix_fond = QComboBox()
        self.choix_fond.setObjectName("choix_fond")
        for libelle, _ in FONDS_MENU:
            self.choix_fond.addItem(libelle)
        self.choix_fond.activated.connect(self._fond_menu)
        self.bouton_1_1 = QPushButton("1:1")
        self.bouton_1_1.setCheckable(True)
        self.bouton_1_1.setToolTip("Zoom 1:1 synchronisé (double-clic sur une image : 1:1 centré sur ce point)")
        self.bouton_1_1.toggled.connect(self._basculer_1_1)
        self.info = QLabel()
        self.info.setObjectName("info_apercu")
        titre = QLabel("Aperçu")
        titre.setStyleSheet("font-weight: bold;")
        outils = QHBoxLayout()
        outils.addWidget(titre)
        outils.addSpacing(12)
        outils.addWidget(QLabel("Fond :"))
        outils.addWidget(self.choix_fond)
        outils.addWidget(self.bouton_1_1)
        outils.addSpacing(12)
        outils.addWidget(self.info, 1)

        self.vue_source, self.vue_compo = VueImage(), VueImage()
        self.titre_source, self.titre_compo = QLabel("Source"), QLabel("Composition")
        images = QGridLayout()
        images.addWidget(self.titre_source, 0, 0)
        images.addWidget(self.titre_compo, 0, 1)
        images.addWidget(self.vue_source, 1, 0)
        images.addWidget(self.vue_compo, 1, 1)
        images.setRowStretch(1, 1)
        # Défilement synchronisé (même géométrie : la source est alignée sur le master).
        for a, b in ((self.vue_source, self.vue_compo), (self.vue_compo, self.vue_source)):
            a.horizontalScrollBar().valueChanged.connect(b.horizontalScrollBar().setValue)
            a.verticalScrollBar().valueChanged.connect(b.verticalScrollBar().setValue)
            a.double_clic.connect(self._double_clic)

        # Cadre « Planche choisie » : état, alertes, actions (maquette de l'étape 28).
        self.bouton_gimp = QPushButton("Ouvrir le master dans GIMP")
        self.bouton_gimp.setObjectName("ouvrir_gimp")
        self.bouton_gimp.setToolTip(RAPPEL_ENREGISTREMENT)
        self.bouton_gimp.clicked.connect(self.ouvrir_dans_gimp)
        self.bouton_exporter = QPushButton("Exporter cette planche")
        self.bouton_exporter.setObjectName("exporter_planche")
        self.bouton_exporter.setToolTip("Refait les exports de la planche choisie, avec les formats, fichiers, "
                                        "fonds, marge et taille du bloc « 2. Réglages d'export ».")
        self.bouton_exporter.clicked.connect(self.exporter_planche)
        self.etat_planche = QLabel()
        self.etat_planche.setObjectName("etat_planche")
        self.etat_planche.setWordWrap(True)
        self.etat_planche.setTextInteractionFlags(Qt.TextInteractionFlag.TextSelectableByMouse)
        self.alertes_planche = QLabel()
        self.alertes_planche.setObjectName("alertes_planche")
        self.alertes_planche.setWordWrap(True)
        self.alertes_planche.setStyleSheet("color: #b00020;")
        self.alertes_planche.setTextInteractionFlags(Qt.TextInteractionFlag.TextSelectableByMouse)
        actions = QHBoxLayout()
        actions.addWidget(self.bouton_gimp, 1)
        actions.addWidget(self.bouton_exporter, 1)
        self.cadre_planche = QGroupBox("Planche choisie")
        self.cadre_planche.setObjectName("cadre_planche")
        lc = QVBoxLayout(self.cadre_planche)
        lc.addWidget(self.etat_planche)
        lc.addWidget(self.alertes_planche)
        lc.addLayout(actions)

        panneau = QWidget()
        lp = QVBoxLayout(panneau)
        lp.setContentsMargins(4, 0, 0, 0)
        lp.addLayout(outils)
        lp.addLayout(images, 1)
        lp.addWidget(self.cadre_planche)
        return panneau

    # --- dossiers ------------------------------------------------------------

    def dossier(self, cle: str) -> Path | None:
        return _chemin(self.champs[cle].text())

    def choisir(self, cle: str) -> None:
        depart = str(self.dossier(cle) or Path.cwd())
        choix = QFileDialog.getExistingDirectory(self, f"Dossier : {cle}", depart)
        if choix:
            self.champs[cle].setText(choix)
            self.actualiser()

    # --- état ------------------------------------------------------------------

    def actualiser(self) -> None:
        source, masters, exports, reglages = (self.dossier(c) for c in DOSSIERS)
        self.problemes = problemes_dossiers(source, masters, exports, reglages)
        if source is not None and not source.is_dir():
            self.problemes.insert(0, f"Dossier source introuvable : {source}")
        for cle, (memo, remplace) in self.memo_introuvables.items():
            if self.champs[cle].text() == remplace:
                par_defaut = f"dossier par défaut : {remplace}" if remplace else "à choisir"
                self.problemes.insert(0, f"Dossier mémorisé introuvable ({cle}) : {memo} ; {par_defaut}")
        if reglages != self.reglages_vus:  # autre lot : ppp relu dans son _defaut.yaml
            self.reglages_vus = reglages
            self.ppp.setValue(round(self.ppp_lot()))
        self.alerte.setText("\n".join(self.problemes))
        self.alerte.setVisible(bool(self.problemes))
        self._maj_resumes()

        choisie = self.planche_choisie()
        try:
            self.etats = etat_planches(source if source is not None and source.is_dir() else None, masters, exports)
        except OSError as e:
            self.etats = []
            self.alerte.setText(f"Lecture impossible : {e}")
            self.alerte.setVisible(True)
        # Alerte (dossier introuvable…) : le bloc 1 se déplie, sans changer l'état mémorisé.
        if not self.alerte.isHidden() and self.bloc_dossiers.replie:
            self.bloc_dossiers.replier(False)
        self.table.blockSignals(True)
        self.table.clearSelection()
        self.table.setRowCount(len(self.etats))
        for i, e in enumerate(self.etats):
            self._remplir_ligne(i, e)
        noms = [e.nom for e in self.etats]
        if self.etats:  # garde la planche choisie, sinon la première
            self.table.selectRow(noms.index(choisie.nom) if choisie is not None and choisie.nom in noms else 0)
        self.table.blockSignals(False)
        n_src = sum(1 for e in self.etats if e.source)
        n_m = sum(1 for e in self.etats if e.master)
        n_x = sum(1 for e in self.etats if e.exports)
        self.etat.setText(f"{len(self.etats)} planche(s) : {n_src} source(s), {n_m} master(s), "
                          f"{n_x} avec exports, {sum(1 for e in self.etats if e.source and not e.master)} master(s) à faire")
        self.afficher_apercu()

    def _remplir_ligne(self, i: int, e, phase_en_cours: str | None = None) -> None:
        """Ligne `i` de la liste ; `phase_en_cours` : planche en cours (« en cours », en gras)."""
        valeurs = [e.nom,
                   e.source.suffix.lstrip(".").upper() if e.source else "absente",
                   ETAT_MASTER.get(e.etat_master, "à faire"),
                   ", ".join(e.exports) if e.exports else "—"]
        if phase_en_cours is not None:
            valeurs[2 if phase_en_cours == "masters" else 3] = "en cours"
        gras = QFont()
        gras.setBold(phase_en_cours is not None)
        for j, v in enumerate(valeurs):
            item = QTableWidgetItem(v)
            item.setFont(gras)
            if j == 2:
                item.setForeground(Qt.GlobalColor.darkBlue if e.etat_master == "retouche" else
                                   Qt.GlobalColor.darkGreen if e.master else Qt.GlobalColor.darkYellow)
            if j == 1 and e.source is None:
                item.setForeground(Qt.GlobalColor.gray)
            self.table.setItem(i, j, item)

    def _relire_ligne(self, nom: str, phase_en_cours: str | None = None) -> None:
        """Relit l'état d'une planche (master, exports) et sa ligne seule, sans relire le dossier."""
        noms = [e.nom for e in self.etats]
        if nom not in noms:
            return
        i = noms.index(nom)
        try:
            self.etats[i] = etat_planche(nom, self.etats[i].source, self.dossier("masters"), self.dossier("exports"))
        except OSError:
            pass
        self.table.blockSignals(True)  # la sélection et l'aperçu ne bougent pas
        self._remplir_ligne(i, self.etats[i], phase_en_cours)
        self.table.blockSignals(False)

    # --- traitement --------------------------------------------------------------

    def ppp_lot(self) -> float:
        """ppp du lot : `_defaut.yaml` des réglages, sinon `config.py`."""
        try:
            v = ppp_du_lot(self.dossier("reglages"))
        except (OSError, ValueError):  # YAML illisible : signalé au traitement
            v = None
        return v if v is not None else Reglages().ppp_reel

    def options(self) -> dict:
        """Paramètres de `lot.tout` d'après la fenêtre (ValueError si incomplets)."""
        source, masters, exports, reglages = (self.dossier(c) for c in DOSSIERS)
        if masters is None or exports is None or reglages is None:
            raise ValueError("Choisir les dossiers des masters, des exports et des réglages.")
        formats = [f for f, c in self.cases_formats.items() if c.isChecked()]
        types = [t for t, c in (("pdf", self.cases_types["PDF"]), ("tif", self.cases_types["TIFF"])) if c.isChecked()]
        fonds = [v for v, c in (("blanc", self.cases_fonds["Blanc"]), ("creme", self.cases_fonds["Crème"]),
                                (self.couleur_export, self.cases_fonds["Couleur"])) if c.isChecked()]
        if not formats or not types or not fonds:
            raise ValueError("Cocher au moins un format, un type de fichier et un fond.")
        marge = self.marge.value() / 100 if self.marge.value() > 0 else None
        taille = self.taille.value() / 100 if self.taille.value() > TAILLE_DEFAUT_UI else None
        refaire = self.refaire_masters.isChecked()
        return {"source": source, "masters_dir": masters, "sortie": exports,
                "previews": masters.parent / "previews", "reglages": reglages, "formats": formats,
                "fonds": [valider_fond(f) for f in fonds], "types": types,
                "refaire_masters": refaire, "ecraser_retouches": refaire and self.ecraser_retouches.isChecked(),
                "refaire_exports": self.refaire_exports.isChecked(), "marge": marge, "taille": taille}

    def traiter(self) -> None:
        """Masters manquants puis exports, une planche à la fois, hors du fil de l'interface."""
        if self.travail is not None:
            return
        self.actualiser()
        if self.problemes:
            self.journal.setPlainText("Traitement impossible :\n" + "\n".join(self.problemes))
            return
        try:
            kw = self.options()
        except ValueError as e:
            self.journal.setPlainText(f"Traitement impossible : {e}")
            return
        notes = []
        ppp = self.ppp.value()
        if ppp != self.ppp_lot():
            try:
                chemin = ecrire_ppp_lot(kw["reglages"], ppp)
            except (ErreurReglages, OSError) as e:
                self.journal.setPlainText(f"Traitement impossible : {e}")
                return
            notes.append(f"ppp du lot : {ppp} (écrit dans {chemin}).")
        if not kw["refaire_masters"]:
            autres = self._masters_autre_ppp(kw["masters_dir"], ppp)
            if autres:
                notes.append(f"{len(autres)} master(s) existant(s) faits avec un autre ppp ({', '.join(autres)}) : "
                             "cocher « Refaire les masters existants » pour les refaire.")
        self._demarrer(kw, notes)

    def _demarrer(self, kw: dict, notes: list[str], fonction=None) -> None:
        self.notes_ppp = notes
        self.memoriser()

        self.travail = _Travail(kw, self, fonction)
        self.travail.progression.connect(self._progression)
        self.travail.termine.connect(self._termine)
        for w in self.reglables:
            w.setEnabled(False)
        self._maj_boutons_planche()
        self.bouton_annuler.setEnabled(True)
        self.barre.setRange(0, 0)
        self.avancement.setText("Démarrage…")
        self.journal.setPlainText("\n".join(notes + ["Traitement en cours…"]))
        if self.synchrone:
            self.travail.run()
        else:
            self.travail.start()

    def exporter_planche(self) -> None:
        """Exports de la planche choisie, refaits (formats, fichiers, fonds, marge et taille du cadre)."""
        e = self.planche_choisie()
        if self.travail is not None or e is None or not e.master:
            return
        nom = e.nom
        self.actualiser()
        if self.problemes:
            self.journal.setPlainText("Export impossible :\n" + "\n".join(self.problemes))
            return
        try:
            o = self.options()
        except ValueError as err:
            self.journal.setPlainText(f"Export impossible : {err}")
            return
        kw = {k: o[k] for k in ("masters_dir", "sortie", "formats", "fonds", "types", "reglages", "marge", "taille")}
        self._demarrer({"nom": nom, **kw}, [f"Export de {nom} :"], exporter_planche)

    # --- GIMP ----------------------------------------------------------------------

    def demander_gimp(self) -> str:
        """Choix de l'exécutable de GIMP 3 par l'utilisateur ("" si annulé)."""
        windows = sys.platform == "win32"
        chemin, _ = QFileDialog.getOpenFileName(self, "Où est GIMP 3 ? (gimp-3.exe)",
                                                r"C:\Program Files" if windows else "/usr/bin",
                                                "Programmes (*.exe)" if windows else "")
        return chemin

    def lancer_detache(self, programme: str, arguments: list[str]) -> bool:
        """Lance un programme sans l'attendre (il survit à la fermeture de LISSA)."""
        ok = QProcess.startDetached(programme, arguments)
        return ok[0] if isinstance(ok, tuple) else bool(ok)

    def ouvrir_dans_gimp(self) -> None:
        e, masters = self.planche_choisie(), self.dossier("masters")
        if e is None or not e.master or masters is None:
            return
        tif = masters / f"{e.nom}.tif"
        gimp = trouver_gimp(self.gimp_choisi or None)
        if gimp is None:
            choisi = self.demander_gimp()
            if not choisi or not Path(choisi).is_file():
                self.journal.setPlainText("GIMP 3 introuvable : choisir gimp-3.exe "
                                          "(en général dans C:\\Program Files\\GIMP 3\\bin).")
                return
            gimp = Path(choisi)
            self.gimp_choisi = str(gimp)
            if self.parametres is not None:
                self.parametres.setValue("gimp/chemin", self.gimp_choisi)
                self.parametres.sync()
        programme, arguments = commande_ouvrir(gimp, tif)
        if self.lancer_detache(programme, arguments):
            self.journal.setPlainText(f"{e.nom} ouvert dans GIMP ({gimp}).\n"
                                      "Après l'enregistrement (Fichier > Écraser NOM.tif) : « Actualiser », puis "
                                      "« Exporter cette planche ». Options d'enregistrement : bulle d'aide du bouton.")
        else:
            self.journal.setPlainText(f"Lancement de GIMP impossible : {gimp}")

    def _maj_boutons_planche(self) -> None:
        e = self.planche_choisie()
        actif = e is not None and e.master and self.travail is None
        self.bouton_gimp.setEnabled(actif)
        self.bouton_exporter.setEnabled(actif)

    def _masters_autre_ppp(self, masters: Path, ppp: float) -> list[str]:
        """Masters existants dont le `ppp_reel` ppp_note diffère de `ppp` (et sans NOM.yaml qui le fixe)."""
        autres = []
        for e in self.etats:
            if not e.master:
                continue
            try:
                ppp_note = json.loads((masters / f"{e.nom}.json").read_text(encoding="utf-8")).get("ppp_reel")
                fixe = (self.dossier("reglages") / f"{e.nom}.yaml").is_file()
            except (OSError, ValueError):
                continue
            if ppp_note is not None and float(ppp_note) != float(ppp) and not fixe:
                autres.append(e.nom)
        return autres

    def annuler(self) -> None:
        if self.travail is not None:
            self.travail.arret.set()
            self.bouton_annuler.setEnabled(False)
            self.avancement.setText(self.avancement.text() + " — annulation après la planche en cours…")

    def _progression(self, phase: str, fait: int, total: int, nom: str) -> None:
        # Une planche commence (ou la phase finit) : la précédente est finie, sa ligne est relue.
        if self.planche_en_cours is not None and self.planche_en_cours != (nom, phase):
            self._relire_ligne(self.planche_en_cours[0])
            self.planche_en_cours = None
        if nom:
            self.planche_en_cours = (nom, phase)
            self._relire_ligne(nom, phase)
        self.barre.setRange(0, max(total, 1))
        self.barre.setValue(fait)
        self.barre.setFormat(f"{PHASES.get(phase, phase)} %v / %m")
        suite = " — annulation demandée" if self.travail is not None and self.travail.arret.is_set() else ""
        self.avancement.setText(f"{PHASES.get(phase, phase)} : {nom}{suite}" if nom
                                else f"{PHASES.get(phase, phase)} : fini")

    def _termine(self, resultat) -> None:
        travail, self.travail = self.travail, None
        self.planche_en_cours = None
        if travail is not None and not self.synchrone:
            travail.wait()
        for w in self.reglables:
            w.setEnabled(True)
        self._maj_ecraser()
        self.bouton_annuler.setEnabled(False)
        if self.barre.maximum() == 0:
            self.barre.setRange(0, 1)
        if isinstance(resultat, Exception):
            texte = f"Traitement impossible : {resultat}"
            resume, niveau = "Erreur : traitement interrompu.", "erreur"
            self.avancement.setText("Erreur.")
        else:
            texte = bilan_texte(resultat)
            resume, niveau = resume_bilan(resultat)
            self.avancement.setText("Annulé." if resultat.annule else
                                    ("Fini, avec des erreurs." if resultat.erreurs else "Fini."))
        self.dernier_bilan = resultat
        self.journal.setPlainText("\n".join([resume] + getattr(self, "notes_ppp", []) + [texte]))
        # Première ligne en couleur, en gras (vert, orange ou rouge).
        curseur = QTextCursor(self.journal.document().firstBlock())
        curseur.movePosition(QTextCursor.MoveOperation.EndOfBlock, QTextCursor.MoveMode.KeepAnchor)
        fmt = QTextCharFormat()
        fmt.setForeground(QColor(COULEURS_RESUME[niveau]))
        fmt.setFontWeight(QFont.Weight.Bold)
        curseur.mergeCharFormat(fmt)
        self.niveau_bilan = niveau
        self.actualiser()

    def memoriser(self) -> None:
        """Derniers dossiers utilisés, relus à la prochaine ouverture : relatifs au dossier de travail
        s'ils sont dedans (le projet peut être déplacé), absolus sinon (étape 27)."""
        if self.parametres is None:
            return
        for cle in DOSSIERS:
            d = self.dossier(cle)
            self.parametres.setValue(f"dossiers/{cle}", chemin_memorise(d) if d is not None else "")
        self.parametres.sync()

    # --- aperçu ----------------------------------------------------------------

    def planche_choisie(self):
        lignes = self.table.selectionModel().selectedRows()
        return self.etats[lignes[0].row()] if lignes and lignes[0].row() < len(self.etats) else None

    def choisir_fond(self, fond: str) -> None:
        """`blanc | creme | #RRGGBB` (ValueError si invalide)."""
        self.fond = valider_fond(fond)
        if self.fond in ("blanc", "creme"):
            self.choix_fond.setItemText(2, "Couleur…")
            self.choix_fond.setCurrentIndex(0 if self.fond == "blanc" else 1)
        else:
            self.choix_fond.setItemText(2, f"Couleur… {self.fond}")
            self.choix_fond.setCurrentIndex(2)
        self.afficher_apercu()

    def _fond_menu(self, index: int) -> None:
        valeur = FONDS_MENU[index][1]
        if valeur is None:
            depart = QColor(self.fond) if self.fond.startswith("#") else QColor("#FFFFFF")
            c = QColorDialog.getColor(depart, self, "Couleur du fond")
            if not c.isValid():  # annulé : on garde le fond courant
                self.choisir_fond(self.fond)
                return
            valeur = c.name().upper()
        self.choisir_fond(valeur)

    def _basculer_1_1(self, actif: bool) -> None:
        if not actif:
            self.centre_1_1 = None
        self.afficher_apercu()

    def _double_clic(self, fx: float, fy: float) -> None:
        self.centre_1_1 = (fx, fy)
        if self.bouton_1_1.isChecked():
            self._centrer()
        else:
            self.bouton_1_1.setChecked(True)

    def _centrer(self) -> None:
        fx, fy = self.centre_1_1 or (0.5, 0.5)
        self.vue_source.centrer(fx, fy)
        self.vue_compo.centrer(fx, fy)

    def afficher_apercu(self) -> None:
        e = self.planche_choisie()
        self._maj_boutons_planche()
        self.n_demande += 1
        if e is None:
            self.info.setText("")
            self.titre_compo.setText("Composition")
            self.vue_source.afficher(None, "")
            self.vue_compo.afficher(None, "Choisir une planche dans la liste.")
            self.cadre_planche.setTitle("Planche choisie")
            self.etat_planche.setText("Aucune planche choisie.")
            self.alertes_planche.setText("")
            self.alertes_planche.setHidden(True)
            return
        plein = self.bouton_1_1.isChecked()
        masters, fond, cache = self.dossier("masters"), self.fond, self.cache
        exports, reglages = self.dossier("exports"), self.dossier("reglages")
        marge = self.marge.value() / 100 if self.marge.value() > 0 else None
        taille = self.taille.value() / 100 if self.taille.value() > TAILLE_DEFAUT_UI else None

        def calcul():
            infos = infos_planche(e.nom, masters, exports, reglages, e.exports, marge, taille)
            m = cache.master(masters, e.nom, plein) if (e.master and masters is not None) else None
            src = cache.source(e.source, m, plein)
            compo = image_composee(m, fond) if m is not None else None
            hexa = rgb_vers_hex(couleur_fond(fond, m)) if (m is not None or fond != "creme") else ""
            return src, compo, hexa, (m.avertissements if m is not None else []), infos

        self.cadre_planche.setTitle(f"Planche choisie : {e.nom}")
        self.etat_planche.setText(self._texte_etat(e, None))
        self.alertes_planche.setHidden(True)

        self.info.setText(f"{e.nom} : chargement…")
        if self.synchrone:
            self._apercu_pret(self.n_demande, _essayer(calcul))
            return
        if self.en_cours == 0:
            QApplication.setOverrideCursor(Qt.CursorShape.BusyCursor)
        self.en_cours += 1
        self.pool.start(_Tache(self.n_demande, calcul, self.signaux))

    def _apercu_pret(self, n: int, resultat) -> None:
        if not self.synchrone:
            self.en_cours -= 1
            if self.en_cours == 0:
                QApplication.restoreOverrideCursor()
        if n != self.n_demande:  # réponse périmée (autre planche, autre fond)
            return
        e = self.planche_choisie()
        nom = e.nom if e else ""
        if isinstance(resultat, Exception):
            self.info.setText(f"{nom} : lecture impossible ({resultat})")
            self.vue_source.afficher(None, "")
            self.vue_compo.afficher(None, str(resultat))
            self.alertes_planche.setText(f"Lecture impossible : {resultat}")
            self.alertes_planche.setHidden(False)
            return
        src, compo, hexa, av_master, (etats_exports, alertes) = resultat
        if e is not None:
            self.etat_planche.setText(self._texte_etat(e, etats_exports))
        # Alertes de la planche : NOM.json, rapport.json, master redimensionné (étape 23).
        lignes = [a.replace("--force pour refaire", REFAIRE) for a in alertes]
        lignes += [f"ATTENTION : {a}" for a in av_master if a not in alertes]
        self.alertes_planche.setText("\n".join(f"(!) {a}" for a in lignes))
        self.alertes_planche.setHidden(not lignes)
        plein = self.bouton_1_1.isChecked()
        for v in (self.vue_source, self.vue_compo):
            v.un_pour_un = plein
        self.vue_source.afficher(qimage(src) if src is not None else None, "Source absente.")
        self.vue_compo.afficher(qimage(compo) if compo is not None else None, "Master à faire.")
        libelle = {"blanc": "blanc", "creme": "crème"}.get(self.fond, "couleur")
        self.titre_compo.setText(f"Composition, fond {libelle} {hexa}".rstrip())
        img = compo if compo is not None else src
        taille = f", {img.shape[1]} × {img.shape[0]} px" if img is not None else ""
        self.info.setText(f"{nom} — {'1:1' if plein else 'vue ajustée'}{taille}")
        if plein:
            self._centrer()

    def _texte_etat(self, e, etats_exports: dict[str, str] | None) -> str:
        """« Master : … » et « Exports : … » de la planche choisie (`None` : exports en cours de lecture)."""
        master = ETAT_MASTER.get(e.etat_master, "à faire")
        if not e.exports:
            exports = "aucun"
        elif etats_exports is None:
            exports = ", ".join(e.exports) + " (vérification…)"
        else:
            exports = " · ".join(f"{c} {etats_exports.get(c, '?')}" for c in e.exports)
        return f"Master : {master}\nExports : {exports}"

    def closeEvent(self, e) -> None:
        if self.travail is not None:  # traitement en cours : arrêt après la planche (ou page) en cours
            self.travail.arret.set()
            self.travail.wait()
        self.memoriser()
        self.n_demande += 1  # ignore les calculs encore en cours
        self.pool.waitForDone()
        super().closeEvent(e)


def parametres_utilisateur() -> QSettings:
    """Fichier INI de l'utilisateur (Windows : %APPDATA%/LISSA/lissa-ui.ini)."""
    return QSettings(QSettings.Format.IniFormat, QSettings.Scope.UserScope, "LISSA", "lissa-ui")


def chemin_memorise(d: Path, travail: Path | None = None) -> str:
    """Chemin noté dans lissa-ui.ini : relatif à `travail` (défaut : dossier courant) si `d` est dedans."""
    base = (travail or Path.cwd()).resolve()
    absolu = d.resolve()
    try:
        return str(absolu.relative_to(base)) or "."
    except ValueError:
        return str(absolu)


def lancer(argv: list[str] | None = None) -> int:
    app = QApplication.instance() or QApplication(argv if argv is not None else sys.argv[:1])
    fenetre = FenetreLissa(parametres=parametres_utilisateur())
    fenetre.show()
    return app.exec()


def main() -> None:
    sys.exit(lancer())
