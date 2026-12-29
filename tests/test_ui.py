"""Étape 17 : fenêtre PySide6 construite hors écran, liste remplie sur un dossier synthétique."""

import hashlib
import json
import os

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

import pytest  # noqa: E402

QtWidgets = pytest.importorskip("PySide6.QtWidgets")

from lissa.io import ecrire_master  # noqa: E402
from lissa.ui import COLONNES, FenetreLissa  # noqa: E402
from test_export import _master  # noqa: E402
from test_lot import _sources  # noqa: E402


@pytest.fixture(scope="module")
def app():
    return QtWidgets.QApplication.instance() or QtWidgets.QApplication([])


def _lignes(f):
    t = f.table
    return [[t.item(i, j).text() for j in range(t.columnCount())] for i in range(t.rowCount())]


def test_fenetre_liste_des_planches(app, tmp_path):
    src = _sources(tmp_path / "src", noms=("p_0001", "p_0002"))
    m = tmp_path / "m"
    mm = _master(40, 50)
    mm.meta["nom"] = "p_0002"
    ecrire_master(m, mm)
    (tmp_path / "x" / "A4").mkdir(parents=True)
    (tmp_path / "x" / "A4" / "p_0002_A4_creme.pdf").write_bytes(b"")
    avant = {p.name: hashlib.sha256(p.read_bytes()).hexdigest() for p in src.iterdir()}

    f = FenetreLissa(src, m, tmp_path / "x")
    assert f.table.columnCount() == len(COLONNES)
    assert _lignes(f) == [["p_0001", "PNG", "à faire", "—"], ["p_0002", "PNG", "présent", "A4_creme"]]
    assert not f.problemes and f.alerte.isHidden()
    assert "2 planche(s)" in f.etat.text() and "1 master(s) à faire" in f.etat.text()

    # Changement de dossier : la liste suit.
    f.champs["masters"].setText(str(tmp_path / "autre"))
    f.actualiser()
    assert [l[2] for l in _lignes(f)] == ["à faire", "à faire"]
    f.close()
    assert {p.name: hashlib.sha256(p.read_bytes()).hexdigest() for p in src.iterdir()} == avant
    assert not (tmp_path / "autre").exists()  # l'interface n'écrit rien


def test_fenetre_ecriture_dans_la_source_signalee(app, tmp_path):
    src = _sources(tmp_path / "src", noms=("p_0001",))
    f = FenetreLissa(src, src / "masters", tmp_path / "x")
    assert len(f.problemes) == 1 and "dossier source" in f.problemes[0]
    assert not f.alerte.isHidden()
    f.champs["masters"].setText(str(tmp_path / "masters"))
    f.actualiser()
    assert f.problemes == [] and f.alerte.isHidden()
    f.close()


def test_fenetre_source_introuvable(app, tmp_path):
    f = FenetreLissa(tmp_path / "absent", tmp_path / "m", tmp_path / "x")
    assert f.table.rowCount() == 0 and "introuvable" in f.problemes[0]
    f.close()


# --- Étape 18 : aperçu avant / après ---------------------------------------------

def _pixel(vue, x, y):
    c = vue.image.pixelColor(x, y)
    return (c.red(), c.green(), c.blue())


def _fenetre_apercu(tmp_path):
    from lissa.io import ecrire_master
    src = _sources(tmp_path / "src", noms=("test_0001", "p_0002"))
    m = tmp_path / "m"
    ecrire_master(m, _master(120, 160))
    return FenetreLissa(src, m, tmp_path / "x", synchrone=True), m


def test_apercu_creme_reproduit_composer(app, tmp_path):
    import numpy as np
    from lissa.apercu import image_composee
    from lissa.couleur import rgb_vers_hex, vers_u8
    from lissa.fond import couleur_fond
    from lissa.io import lire_master

    f, m = _fenetre_apercu(tmp_path)
    f.table.selectRow(1)
    assert f.planche_choisie().nom == "test_0001"
    f.choisir_fond("creme")
    maitre = lire_master(m, "test_0001")
    attendu = image_composee(maitre, "creme")  # 160 px : pas de réduction
    assert (f.vue_compo.image.width(), f.vue_compo.image.height()) == (120, 160)
    lu = np.array([[_pixel(f.vue_compo, x, y) for x in range(120)] for y in range(160)], np.uint8)
    assert (lu == attendu).all()
    creme = tuple(vers_u8(np.asarray(couleur_fond("creme", maitre), np.float32)))
    assert _pixel(f.vue_compo, 2, 2) == creme  # fond exact
    assert rgb_vers_hex(couleur_fond("creme", maitre)) in f.titre_compo.text()
    assert f.vue_source.image is not None and (f.vue_source.image.width(), f.vue_source.image.height()) == (120, 160)

    f.choisir_fond("#336699")
    assert _pixel(f.vue_compo, 2, 2) == (0x33, 0x66, 0x99)
    assert "#336699" in f.choix_fond.currentText()
    f.choisir_fond("blanc")
    assert _pixel(f.vue_compo, 2, 2) == (255, 255, 255) and f.choix_fond.currentIndex() == 0
    f.close()


def test_apercu_master_absent_et_1_1(app, tmp_path):
    f, _ = _fenetre_apercu(tmp_path)
    f.table.selectRow(0)  # p_0002 : pas de master
    assert f.vue_compo.image is None and "Master à faire" in f.vue_compo.texte.toPlainText()
    assert f.vue_source.image is not None
    f.table.selectRow(1)
    f.bouton_1_1.setChecked(True)
    assert f.vue_compo.un_pour_un and f.vue_compo.transform().m11() == 1.0
    assert "1:1" in f.info.text()
    f.bouton_1_1.setChecked(False)
    assert not f.vue_compo.un_pour_un
    # Actualiser garde la planche choisie.
    f.actualiser()
    assert f.planche_choisie().nom == "test_0001"
    f.close()


def test_apercu_en_tache_de_fond(app, tmp_path):
    from PySide6.QtCore import QCoreApplication
    f, _ = _fenetre_apercu(tmp_path)
    f.synchrone = False
    f.table.selectRow(1)
    f.pool.waitForDone()
    QCoreApplication.processEvents()
    assert f.vue_compo.image is not None and f.en_cours == 0
    assert "test_0001 —" in f.info.text()
    f.close()


# --- Étape 19 : traitement depuis l'interface ---------------------------------------

def _fenetre_traitement(tmp_path, **kw):
    src = _sources(tmp_path / "src", noms=("p_0001", "p_0002"))
    f = FenetreLissa(src, tmp_path / "out" / "m", tmp_path / "out" / "x", synchrone=True,
                     reglages=tmp_path / "reglages", **kw)
    f.cases_formats["A4"].setChecked(False)
    f.cases_formats["A5"].setChecked(True)
    f.cases_types["TIFF"].setChecked(False)
    f.cases_fonds["Crème"].setChecked(True)
    return f, src


def test_traiter_de_bout_en_bout(app, tmp_path):
    f, src = _fenetre_traitement(tmp_path)
    avant = {p.name: hashlib.sha256(p.read_bytes()).hexdigest() for p in src.iterdir()}
    assert f.ppp.value() == 325 and f.marge.text() == "défaut"
    f.bouton_traiter.click()
    x = tmp_path / "out" / "x"
    assert sorted(p.name for p in x.rglob("*.pdf")) == [
        "p_0001_A5_blanc.pdf", "p_0001_A5_creme.pdf", "p_0002_A5_blanc.pdf", "p_0002_A5_creme.pdf"]
    assert not list(x.rglob("*.tif"))
    assert [l[2:] for l in _lignes(f)] == [["présent", "A5_blanc, A5_creme"]] * 2  # liste actualisée
    texte = f.journal.toPlainText()
    assert "Masters : 2 fait(s)" in texte and "Exports : 2 fait(s)" in texte
    assert f.avancement.text() == "Fini." and f.bouton_traiter.isEnabled() and not f.bouton_annuler.isEnabled()
    assert (tmp_path / "out" / "previews").is_dir()  # images de contrôle à côté des masters
    assert not (tmp_path / "reglages").exists()  # ppp inchangé : rien écrit
    assert {p.name: hashlib.sha256(p.read_bytes()).hexdigest() for p in src.iterdir()} == avant

    # Second passage : rien à refaire ; marge et couleur passées à l'export.
    f.bouton_traiter.click()
    assert "Masters : 0 fait(s), 2 déjà présent(s)" in f.journal.toPlainText()
    f.cases_fonds["Couleur"].setChecked(True)
    f.marge.setValue(20)
    f.refaire_exports.setChecked(True)
    f.bouton_traiter.click()
    assert (x / "A5" / "p_0002_A5_F2E8D0.pdf").is_file()
    rap = json.loads((x / "rapport.json").read_text(encoding="utf-8"))
    assert rap["p_0001"]["marge"] == 0.2
    f.close()


def test_traiter_ppp_du_lot(app, tmp_path):
    f, _ = _fenetre_traitement(tmp_path)
    f.bouton_traiter.click()
    f.ppp.setValue(400)
    f.bouton_traiter.click()
    d = tmp_path / "reglages" / "_defaut.yaml"
    assert "ppp_reel: 400" in d.read_text(encoding="utf-8")
    texte = f.journal.toPlainText()
    assert "ppp du lot : 400" in texte and "2 master(s) existant(s) faits avec un autre ppp" in texte
    f.refaire_masters.setChecked(True)
    f.bouton_traiter.click()
    meta = json.loads((tmp_path / "out" / "m" / "p_0001.json").read_text(encoding="utf-8"))
    assert meta["ppp_reel"] == 400 and "Masters : 2 fait(s)" in f.journal.toPlainText()
    # Autre fenêtre sur le même lot : le ppp est relu.
    f2 = FenetreLissa(tmp_path / "src", tmp_path / "out" / "m", tmp_path / "out" / "x", reglages=tmp_path / "reglages")
    assert f2.ppp.value() == 400
    f.close()
    f2.close()


def test_traiter_refuse(app, tmp_path):
    f, src = _fenetre_traitement(tmp_path)
    f.champs["exports"].setText(str(src / "x"))
    f.bouton_traiter.click()
    assert "Traitement impossible" in f.journal.toPlainText() and "dossier source" in f.journal.toPlainText()
    for c in f.cases_fonds.values():
        c.setChecked(False)
    f.champs["exports"].setText(str(tmp_path / "out" / "x"))
    f.bouton_traiter.click()
    assert "au moins un format" in f.journal.toPlainText()
    assert not (tmp_path / "out").exists() and sorted(p.name for p in src.iterdir()) == ["p_0001.png", "p_0002.png"]
    f.close()


def test_traiter_en_tache_de_fond_et_annulation(app, tmp_path):
    from PySide6.QtCore import QCoreApplication
    f, _ = _fenetre_traitement(tmp_path)
    f.synchrone = False
    f.bouton_traiter.click()
    assert not f.bouton_traiter.isEnabled() and f.bouton_annuler.isEnabled()
    assert not f.champs["source"].isEnabled()
    f.annuler()
    f.travail.wait()
    QCoreApplication.processEvents()
    assert f.travail is None and f.bouton_traiter.isEnabled()
    assert "Annulé" in f.journal.toPlainText() and f.avancement.text() == "Annulé."
    assert not (tmp_path / "out" / "x").exists()  # arrêt avant les exports
    # Reprise : la suite est faite.
    f.synchrone = True
    f.bouton_traiter.click()
    assert len(list((tmp_path / "out" / "x").rglob("*.pdf"))) == 4
    f.close()


def test_dossiers_memorises(app, tmp_path):
    from PySide6.QtCore import QSettings
    ini = str(tmp_path / "ui.ini")
    src = _sources(tmp_path / "src", noms=("p_0001",))
    f = FenetreLissa(src, tmp_path / "m", tmp_path / "x", reglages=tmp_path / "r",
                     parametres=QSettings(ini, QSettings.Format.IniFormat))
    f.close()
    f2 = FenetreLissa(parametres=QSettings(ini, QSettings.Format.IniFormat))
    assert [f2.dossier(c) for c in ("source", "masters", "exports", "reglages")] == [
        src.resolve(), (tmp_path / "m").resolve(), (tmp_path / "x").resolve(), (tmp_path / "r").resolve()]
    assert f2.table.rowCount() == 1
    f2.close()


def test_traiter_master_retouche(app, tmp_path):
    """Étape 22 : colonne Master « retouché » ; « Refaire les masters » ne l'écrase pas ; ses exports sont refaits."""
    from test_retouche import _gommer

    f, _ = _fenetre_traitement(tmp_path)
    f.bouton_traiter.click()
    m = tmp_path / "out" / "m"
    _gommer(m, "p_0002")
    retouche = hashlib.sha256((m / "p_0002.tif").read_bytes()).hexdigest()
    f.actualiser()
    assert [l[2] for l in _lignes(f)] == ["présent", "retouché"]
    f.refaire_masters.setChecked(True)
    f.bouton_traiter.click()
    texte = f.journal.toPlainText()
    assert "Masters : 1 fait(s), 1 déjà présent(s)" in texte
    assert "p_0002 : master retouché, non refait" in texte
    assert "p_0002 : master modifié depuis l'export : refait (A5_blanc, A5_creme)" in texte
    assert hashlib.sha256((m / "p_0002.tif").read_bytes()).hexdigest() == retouche
    assert [l[2] for l in _lignes(f)] == ["présent", "retouché"]
    f.close()


def test_apercu_master_redimensionne(app, tmp_path):
    """Étape 23 : avertissement de la planche choisie (vue ajustée et 1:1) ; cadre « Planche choisie » depuis l'étape 29."""
    from test_dimensions import _master_note, _moitie, _reenregistrer
    from lissa.io import ecrire_master

    src = _sources(tmp_path / "src", noms=("test_0001",))
    m = tmp_path / "m"
    ecrire_master(m, _master_note())
    f = FenetreLissa(src, m, tmp_path / "x", synchrone=True)
    # Étape 29 : l'avertissement passe dans le cadre « Planche choisie ».
    assert f.alertes_planche.isHidden() and "ATTENTION" not in f.info.text()
    _reenregistrer(m, "test_0001", _moitie)
    f.actualiser()
    assert not f.alertes_planche.isHidden()
    assert "(!) ATTENTION : master de 60 × 80 px au lieu de 120 × 160 px" in f.alertes_planche.text()
    f.bouton_1_1.setChecked(True)
    assert "ATTENTION" in f.alertes_planche.text() and "ATTENTION" not in f.info.text()
    f.close()
