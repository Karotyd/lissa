"""Étape 25 : interface — ouvrir dans GIMP, exporter une planche, taille, écraser les masters retouchés."""

import hashlib
import json
import os
import sys
import time

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

import pytest  # noqa: E402

QtWidgets = pytest.importorskip("PySide6.QtWidgets")

import numpy as np  # noqa: E402
import tifffile  # noqa: E402
from typer.testing import CliRunner  # noqa: E402

from lissa import gimp, ui  # noqa: E402
from lissa.cli import app as app_cli  # noqa: E402
from lissa.gimp import trouver_gimp  # noqa: E402
from test_retouche import _gommer  # noqa: E402
from test_ui import _fenetre_traitement, _lignes  # noqa: E402


@pytest.fixture(scope="module")
def app():
    return QtWidgets.QApplication.instance() or QtWidgets.QApplication([])


def _sha(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()


def _fenetre_traitee(tmp_path, **kw):
    """Fenêtre de test_ui (A5, PDF, blanc + crème) après un premier « Traiter » : 2 masters, 4 PDF."""
    f, src = _fenetre_traitement(tmp_path, **kw)
    f.bouton_traiter.click()
    return f, src, tmp_path / "out" / "m", tmp_path / "out" / "x"


def _executable_factice(d, nom="gimp-3.exe"):
    d.mkdir(parents=True, exist_ok=True)
    (d / nom).write_bytes(b"")
    return d / nom


# --- lissa.gimp ----------------------------------------------------------------------

def test_trouver_gimp(tmp_path, monkeypatch):
    monkeypatch.delenv("LISSA_GIMP", raising=False)
    monkeypatch.delenv("LISSA_GIMP_CONSOLE", raising=False)
    monkeypatch.setattr(gimp.shutil, "which", lambda _nom: None)
    bin_ = tmp_path / "GIMP 3" / "bin"
    for n in ("gimp-debug-tool-3.exe", "gimptool-3.exe", "gimp-3.2.exe", "gimp-console-3.2.exe"):
        _executable_factice(bin_, n)
    assert trouver_gimp(dossiers=(tmp_path / "absent",)) is None
    assert trouver_gimp(dossiers=(bin_,)).name == "gimp-3.2.exe"
    assert trouver_gimp(console=True, dossiers=(bin_,)).name == "gimp-console-3.2.exe"
    _executable_factice(bin_, "gimp-3.exe")
    assert trouver_gimp(dossiers=(bin_,)).name == "gimp-3.exe"  # nom le plus court d'abord
    # Variable d'environnement, puis chemin choisi dans l'interface (prioritaire).
    env = _executable_factice(tmp_path / "env")
    monkeypatch.setenv("LISSA_GIMP", str(env))
    assert trouver_gimp(dossiers=(bin_,)) == env
    choisi = _executable_factice(tmp_path / "choisi")
    assert trouver_gimp(choisi, dossiers=(bin_,)) == choisi
    assert trouver_gimp(tmp_path / "disparu.exe", dossiers=(bin_,)) == env  # chemin mémorisé disparu


# --- Boutons de la planche ------------------------------------------------------------

def test_boutons_actifs_selon_la_planche(app, tmp_path):
    f, _ = _fenetre_traitement(tmp_path)
    assert f.planche_choisie().nom == "p_0001" and not f.planche_choisie().master
    assert not f.bouton_gimp.isEnabled() and not f.bouton_exporter.isEnabled()
    f.bouton_traiter.click()
    assert f.bouton_gimp.isEnabled() and f.bouton_exporter.isEnabled()
    f.table.clearSelection()
    assert not f.bouton_gimp.isEnabled() and not f.bouton_exporter.isEnabled()
    f.close()


def test_ouvrir_dans_gimp(app, tmp_path, monkeypatch):
    f, _, m, _ = _fenetre_traitee(tmp_path)
    faux = _executable_factice(tmp_path / "bin")
    monkeypatch.setenv("LISSA_GIMP", str(faux))
    lances = []
    monkeypatch.setattr(f, "lancer_detache", lambda prog, args: lances.append((prog, args)) or True)
    f.table.selectRow(1)
    avant = _sha(m / "p_0002.tif")
    f.bouton_gimp.click()
    assert lances == [(str(faux), [str((m / "p_0002.tif").resolve())])]
    assert "p_0002 ouvert dans GIMP" in f.journal.toPlainText()
    assert _sha(m / "p_0002.tif") == avant
    assert "Fusionner les calques visibles" in f.bouton_gimp.toolTip()
    # Échec du lancement : signalé.
    monkeypatch.setattr(f, "lancer_detache", lambda prog, args: False)
    f.bouton_gimp.click()
    assert "Lancement de GIMP impossible" in f.journal.toPlainText()
    f.close()


def test_gimp_introuvable_choisi_et_memorise(app, tmp_path, monkeypatch):
    from PySide6.QtCore import QSettings

    # Aucune recherche automatique : seul le chemin choisi compte.
    monkeypatch.setattr(ui, "trouver_gimp", lambda choisi=None: trouver_gimp(choisi, dossiers=())
                        if choisi else None)
    ini = tmp_path / "ui.ini"
    f, _, m, _ = _fenetre_traitee(tmp_path, parametres=QSettings(str(ini), QSettings.Format.IniFormat))
    f.table.selectRow(0)
    lances, demandes = [], []
    monkeypatch.setattr(f, "lancer_detache", lambda prog, args: lances.append(prog) or True)

    monkeypatch.setattr(f, "demander_gimp", lambda: demandes.append(1) or "")  # annulé
    f.bouton_gimp.click()
    assert lances == [] and "GIMP 3 introuvable" in f.journal.toPlainText()

    faux = _executable_factice(tmp_path / "Mon GIMP")
    monkeypatch.setattr(f, "demander_gimp", lambda: demandes.append(1) or str(faux))
    f.bouton_gimp.click()
    f.bouton_gimp.click()  # déjà connu : pas redemandé
    assert lances == [str(faux)] * 2 and len(demandes) == 2
    f.close()
    assert QSettings(str(ini), QSettings.Format.IniFormat).value("gimp/chemin") == str(faux)
    f2 = ui.FenetreLissa(parametres=QSettings(str(ini), QSettings.Format.IniFormat), synchrone=True)
    assert f2.gimp_choisi == str(faux)
    f2.close()


def test_lancer_detache_reel(app, tmp_path):
    """QProcess.startDetached avec un exécutable factice (Python) : lancé sans attendre."""
    f, _ = _fenetre_traitement(tmp_path)
    temoin = tmp_path / "lance.txt"
    assert f.lancer_detache(sys.executable, ["-c", f"open({str(temoin)!r}, 'w').write('ok')"])
    fin = time.time() + 20
    while not temoin.exists() and time.time() < fin:
        time.sleep(0.1)
    assert temoin.exists()
    assert not f.lancer_detache(str(tmp_path / "absent.exe"), [])
    f.close()


# --- Exporter cette planche ---------------------------------------------------------------

def test_exporter_cette_planche(app, tmp_path):
    f, src, m, x = _fenetre_traitee(tmp_path)
    avant_src = {p.name: _sha(p) for p in src.iterdir()}
    pdf = {p.name: _sha(p) for p in x.rglob("*.pdf")}
    _gommer(m, "p_0002")
    f.actualiser()
    f.table.selectRow(1)
    assert [l[2] for l in _lignes(f)] == ["présent", "retouché"]
    f.cases_types["TIFF"].setChecked(True)
    f.taille.setValue(75)
    f.bouton_exporter.click()

    texte = f.journal.toPlainText()
    # Étape 29 : ligne de résumé en tête, puis le bilan.
    assert texte.startswith("Fini : 0 master(s) fait(s), 1 planche(s) exportée(s)")
    assert texte.splitlines()[1] == "Export de p_0002 :" and "Exports : 1 fait(s), 0 déjà présent(s), 0 erreur(s)" in texte
    assert f.avancement.text() == "Fini." and f.bouton_exporter.isEnabled()
    assert f.planche_choisie().nom == "p_0002"  # ligne et aperçu actualisés
    apres = {p.name: _sha(p) for p in x.rglob("*.pdf")}
    assert apres["p_0001_A5_blanc.pdf"] == pdf["p_0001_A5_blanc.pdf"]  # autre planche intacte
    assert apres["p_0002_A5_blanc.pdf"] != pdf["p_0002_A5_blanc.pdf"]
    assert sorted(p.name for p in x.rglob("*.tif")) == ["p_0002_A5_blanc.tif", "p_0002_A5_creme.tif"]
    rap = json.loads((x / "rapport.json").read_text(encoding="utf-8"))
    assert {p["taille"] for p in rap["p_0002"]["pages"].values()} == {0.75}
    assert {p["master_sha256"] for p in rap["p_0002"]["pages"].values()} == {_sha(m / "p_0002.tif")}
    assert {p.name: _sha(p) for p in src.iterdir()} == avant_src

    # Mêmes fichiers que la CLI avec les mêmes options.
    x2 = tmp_path / "x_cli"
    res = CliRunner().invoke(app_cli, ["export", str(m), "--only", "p_0002", "--formats", "a5", "--fond", "blanc,creme",
                                       "--pdf", "--tiff", "--taille", "0.75", "-o", str(x2),
                                       "--reglages", str(tmp_path / "reglages")])
    assert res.exit_code == 0, res.output
    for t in sorted(x2.rglob("*.tif")):
        np.testing.assert_array_equal(tifffile.imread(t), tifffile.imread(x / "A5" / t.name))
    assert sorted(p.name for p in x2.rglob("*.pdf")) == ["p_0002_A5_blanc.pdf", "p_0002_A5_creme.pdf"]
    f.close()


def test_exporter_cette_planche_nom_exact(app, tmp_path):
    """« Exporter cette planche » ne touche pas une autre planche dont le nom finit pareil."""
    from lissa.io import ecrire_master
    from lissa.io import lire_master

    f, _, m, x = _fenetre_traitee(tmp_path)
    autre = lire_master(m, "p_0001")
    autre.meta["nom"] = "x_p_0002"
    ecrire_master(m, autre)
    f.actualiser()
    noms = [l[0] for l in _lignes(f)]
    f.table.selectRow(noms.index("p_0002"))
    f.bouton_exporter.click()
    assert not list(x.rglob("x_p_0002*"))
    f.close()


def test_exporter_refuse_sans_format(app, tmp_path):
    f, _, _, x = _fenetre_traitee(tmp_path)
    f.table.selectRow(1)
    for c in f.cases_formats.values():
        c.setChecked(False)
    avant = {p.name: _sha(p) for p in x.rglob("*.pdf")}
    f.bouton_exporter.click()
    assert "Export impossible" in f.journal.toPlainText()
    assert {p.name: _sha(p) for p in x.rglob("*.pdf")} == avant
    f.close()


# --- Cadre Traitement : taille, écraser les masters retouchés ---------------------------

def test_taille_dans_les_options(app, tmp_path):
    f, _ = _fenetre_traitement(tmp_path)
    assert f.taille.text() == "défaut" and f.options()["taille"] is None
    f.taille.setValue(80)
    assert f.options()["taille"] == 0.8
    f.taille.setValue(5)  # sous la borne : ramené à « défaut »
    assert f.taille.text() == "défaut" and f.options()["taille"] is None
    f.close()


def test_ecraser_retouches(app, tmp_path):
    f, _, m, _ = _fenetre_traitee(tmp_path)
    assert not f.ecraser_retouches.isEnabled() and f.options()["ecraser_retouches"] is False
    f.refaire_masters.setChecked(True)
    assert f.ecraser_retouches.isEnabled()
    f.ecraser_retouches.setChecked(True)
    f.refaire_masters.setChecked(False)  # décoché : la case suit
    assert not f.ecraser_retouches.isEnabled() and not f.ecraser_retouches.isChecked()

    _gommer(m, "p_0002")
    retouche = _sha(m / "p_0002.tif")
    f.refaire_masters.setChecked(True)
    f.ecraser_retouches.setChecked(True)
    assert f.options()["ecraser_retouches"] is True
    f.bouton_traiter.click()
    copies = list((m / "_retouches").glob("p_0002_*.tif"))
    assert len(copies) == 1 and _sha(copies[0]) == retouche
    assert _sha(m / "p_0002.tif") != retouche
    assert [l[2] for l in _lignes(f)] == ["présent", "présent"]
    assert f.ecraser_retouches.isEnabled()  # rendu actif après le traitement (Refaire coché)
    f.close()
