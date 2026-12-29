"""Étape 29 : refonte de l'interface d'après la maquette (`docs/maquette-interface.md`)."""

import os

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

import pytest  # noqa: E402

QtWidgets = pytest.importorskip("PySide6.QtWidgets")

from PySide6.QtCore import QSettings  # noqa: E402

from lissa import lot  # noqa: E402
from lissa.ui import COULEURS_RESUME, FenetreLissa  # noqa: E402
from test_lot import _sources  # noqa: E402
from test_retouche import _gommer  # noqa: E402
from test_ui import _fenetre_traitement, _lignes  # noqa: E402


@pytest.fixture(scope="module")
def app():
    return QtWidgets.QApplication.instance() or QtWidgets.QApplication([])


def _gras(f, i):
    return [f.table.item(i, j).font().bold() for j in range(f.table.columnCount())]


def test_liste_relue_planche_par_planche(app, tmp_path):
    """Pendant « Traiter », la ligne finie est relue, la planche en cours est « en cours » en gras ;
    la sélection (donc l'aperçu) ne bouge pas."""
    f, _ = _fenetre_traitement(tmp_path)
    f.table.selectRow(0)
    vus = []

    def fonction(**kw):
        suivre = kw.pop("progression")

        def espion(phase, fait, total, nom):
            suivre(phase, fait, total, nom)
            vus.append((phase, nom, [l[2:] for l in _lignes(f)], [_gras(f, i) for i in range(2)],
                        f.table.currentRow()))
        return lot.tout(**kw, progression=espion)

    f._demarrer(f.options(), [], fonction)
    par_etape = {(p, n): (lignes, gras, sel) for p, n, lignes, gras, sel in vus}

    lignes, gras, sel = par_etape[("masters", "p_0002")]
    assert lignes == [["présent", "—"], ["en cours", "—"]]  # p_0001 relue dès la planche suivante
    assert gras == [[False] * 4, [True] * 4] and sel == 0
    lignes, gras, _ = par_etape[("exports", "p_0001")]
    assert lignes == [["présent", "en cours"], ["présent", "—"]] and gras[0] == [True] * 4
    lignes, gras, _ = par_etape[("exports", "p_0002")]
    assert lignes == [["présent", "A5_blanc, A5_creme"], ["présent", "en cours"]] and gras[0] == [False] * 4
    lignes, gras, sel = par_etape[("exports", "")]  # fin : plus rien « en cours »
    assert lignes == [["présent", "A5_blanc, A5_creme"]] * 2 and gras == [[False] * 4] * 2 and sel == 0
    assert f.planche_en_cours is None
    f.close()


def test_etat_planche_comme_etat_planches(tmp_path):
    src = _sources(tmp_path / "src", noms=("p_0001",))
    (tmp_path / "x" / "A4").mkdir(parents=True)
    for n in ("p_0001_A4_blanc.pdf", "p_0001_A4_F2E8D0.tif", "p_00010_A4_blanc.pdf"):
        (tmp_path / "x" / "A4" / n).write_bytes(b"")
    (tmp_path / "x" / "A5").mkdir()
    (tmp_path / "x" / "A5" / "p_0001_A5_creme.pdf").write_bytes(b"")
    tous = lot.etat_planches(src, tmp_path / "m", tmp_path / "x")
    seul = lot.etat_planche("p_0001", tous[0].source, tmp_path / "m", tmp_path / "x")
    assert seul == tous[0] and seul.exports == ["A5_creme", "A4_F2E8D0", "A4_blanc"]


def test_barre_et_bouton_traiter(app, tmp_path):
    f, _ = _fenetre_traitement(tmp_path)
    assert (f.minimumWidth(), f.minimumHeight()) == (1280, 800)
    f.show()
    app.processEvents()
    lb = f.bloc_traiter.layout()
    # Barre sur sa propre ligne, à toute la largeur du cadre ; « Traiter » plus large qu'« Annuler ».
    assert f.barre.width() == lb.contentsRect().width()
    assert f.bouton_traiter.width() > f.bouton_annuler.width() and f.bouton_traiter.height() >= 40
    assert "background-color" in f.bouton_traiter.styleSheet()
    f.close()


def test_options_avancees_repliees(app, tmp_path):
    f, _ = _fenetre_traitement(tmp_path)
    assert f.bloc_avancees.replie and f.bloc_avancees.contenu.isHidden()
    assert f.bloc_avancees.bouton.text() == "Options avancées"
    f.bloc_avancees.bouton.click()
    assert not f.bloc_avancees.replie
    f.refaire_exports.setChecked(True)
    f.bloc_avancees.bouton.click()  # replié : la case garde sa valeur, le titre la signale
    assert f.refaire_exports.isChecked() and f.options()["refaire_exports"]
    assert f.bloc_avancees.bouton.text() == "Options avancées (1 cochée)"
    assert f.bloc_reglages.resume.endswith("refaire")
    f.close()


def test_blocs_repliables(app, tmp_path):
    ini = str(tmp_path / "ui.ini")
    src = _sources(tmp_path / "Originaux", noms=("p_0001",))
    f = FenetreLissa(src, tmp_path / "masters", tmp_path / "exports", reglages=tmp_path / "r",
                     parametres=QSettings(ini, QSettings.Format.IniFormat))
    assert not f.bloc_dossiers.replie and f.bloc_dossiers.bouton.text() == "1. Dossiers"
    f.taille.setValue(75)
    f.bloc_dossiers.bouton.click()
    f.bloc_reglages.bouton.click()
    assert f.bloc_dossiers.contenu.isHidden() and f.bloc_reglages.contenu.isHidden()
    assert f.bloc_dossiers.bouton.text() == "1. Dossiers : Originaux / masters / exports"
    assert f.bloc_reglages.bouton.text() == "2. Réglages d'export : A4, PDF+TIFF, blanc, taille 75 %"
    assert str(tmp_path / "masters") in f.bloc_dossiers.bouton.toolTip()
    f.close()
    s = QSettings(ini, QSettings.Format.IniFormat)
    assert (s.value("blocs/dossiers"), s.value("blocs/reglages")) == ("true", "true")

    # Relus à l'ouverture.
    f2 = FenetreLissa(parametres=QSettings(ini, QSettings.Format.IniFormat))
    assert f2.bloc_dossiers.replie and f2.bloc_reglages.replie
    f2.bloc_reglages.bouton.click()
    f2.close()
    assert QSettings(ini, QSettings.Format.IniFormat).value("blocs/reglages") == "false"

    # Dossier mémorisé introuvable : le bloc 1 se déplie, sans changer l'état mémorisé.
    src.rename(tmp_path / "ailleurs")
    f3 = FenetreLissa(parametres=QSettings(ini, QSettings.Format.IniFormat))
    assert not f3.alerte.isHidden() and not f3.bloc_dossiers.replie
    f3.close()
    assert QSettings(ini, QSettings.Format.IniFormat).value("blocs/dossiers") == "true"


def test_cadre_planche_choisie(app, tmp_path):
    f, _ = _fenetre_traitement(tmp_path)
    f.bouton_traiter.click()
    f.table.selectRow(1)
    assert f.cadre_planche.title() == "Planche choisie : p_0002"
    assert f.etat_planche.text() == "Master : présent\nExports : A5_blanc à jour · A5_creme à jour"
    assert f.bouton_gimp.isEnabled() and f.bouton_exporter.isEnabled()

    # Autre taille demandée : mise en page différente ; master gommé : exports périmés.
    f.taille.setValue(75)
    f.actualiser()
    assert "A5_blanc autre mise en page" in f.etat_planche.text()
    _gommer(tmp_path / "out" / "m", "p_0002")
    f.actualiser()
    assert f.etat_planche.text() == ("Master : retouché\n"
                                     "Exports : A5_blanc périmé (master modifié) · A5_creme périmé (master modifié)")
    f.table.selectRow(0)
    assert "Master : présent" in f.etat_planche.text()
    f.close()


def test_resume_du_bilan_en_couleur(app, tmp_path):
    f, _ = _fenetre_traitement(tmp_path)
    f.bouton_traiter.click()
    premiere = f.journal.document().firstBlock()
    # Agrandissement en A5 (petites sources de test) : une alerte par planche, ligne orange.
    assert premiere.text() == "Fini : 2 master(s) fait(s), 2 planche(s) exportée(s), 0 erreur(s), 2 alerte(s)"
    assert premiere.begin().fragment().charFormat().foreground().color().name() == COULEURS_RESUME["alerte"]
    assert f.niveau_bilan == "alerte"
    # Second passage, rien à faire : ligne verte.
    f.bouton_traiter.click()
    premiere = f.journal.document().firstBlock()
    assert premiere.text().startswith("Fini : 0 master(s) fait(s), 0 planche(s) exportée(s), 0 erreur(s)")
    assert f.niveau_bilan == "ok"
    assert premiere.begin().fragment().charFormat().foreground().color().name() == COULEURS_RESUME["ok"]
    f.close()
