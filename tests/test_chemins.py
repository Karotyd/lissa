"""Étape 27 : aucun chemin absolu écrit (NOM.json, TIFF du master, rapport.json, lissa-ui.ini)."""

import json
import os
import shutil
from pathlib import Path

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

import pytest  # noqa: E402
import tifffile  # noqa: E402
from typer.testing import CliRunner  # noqa: E402

from lissa import io as lio  # noqa: E402
from lissa import preview as pv  # noqa: E402
from lissa.cli import app as cli  # noqa: E402
from lissa.config import Reglages  # noqa: E402
from lissa.io import chemin_relatif, lire_master, nom_source  # noqa: E402
from lissa.master import traiter  # noqa: E402
from test_lot import _sources  # noqa: E402


def _sans_absolu(texte: str, *racines) -> None:
    for r in racines:
        for forme in (str(r), str(r.resolve()), r.resolve().as_posix(), json.dumps(str(r.resolve()))[1:-1]):
            assert forme not in texte, forme


@pytest.fixture
def projet(tmp_path):
    """Sources + master écrit par LISSA dans un dossier « projet »."""
    racine = tmp_path / "projet"
    src = _sources(racine / "sources", noms=("p_0001",))
    traiter(src / "p_0001.png", racine / "masters", Reglages(), racine / "previews")
    return racine


def test_master_sans_chemin_absolu(projet, tmp_path):
    js = (projet / "masters" / "p_0001.json").read_text(encoding="utf-8")
    meta = json.loads(js)
    assert "source" not in meta
    assert meta["source_nom"] == "p_0001.png"
    assert meta["source_rel"] == "../sources/p_0001.png"
    _sans_absolu(js, tmp_path)
    with tifffile.TiffFile(projet / "masters" / "p_0001.tif") as t:
        desc = t.pages[0].description
    assert json.loads(desc)["source"] == "p_0001.png"
    _sans_absolu(desc, tmp_path)


def test_source_retrouvee_apres_deplacement(projet, tmp_path):
    ailleurs = shutil.copytree(projet, tmp_path / "deplace" / "projet")
    shutil.rmtree(projet)
    m = lire_master(ailleurs / "masters" / "p_0001.tif")
    # Sans --source : chemin relatif au dossier des masters.
    assert pv.trouver_source(m, None, ailleurs / "masters") == ailleurs / "masters" / "../sources/p_0001.png"
    assert pv.source_alignee(m, None, ailleurs / "masters") is not None
    # --source l'emporte.
    assert pv.trouver_source(m, ailleurs / "sources") == ailleurs / "sources" / "p_0001.png"
    # Dossier des masters inconnu et pas de --source : introuvable (pas d'erreur).
    assert pv.trouver_source(m, None) is None


def test_ancien_master_a_source_absolue(projet):
    m = lire_master(projet / "masters" / "p_0001.tif")
    for cle in ("source_nom", "source_rel"):
        del m.meta[cle]
    m.meta["source"] = str((projet / "sources" / "p_0001.png").resolve())
    assert pv.trouver_source(m, None, projet / "masters") == projet.resolve() / "sources" / "p_0001.png"
    assert nom_source(m.meta) == "p_0001.png"
    assert nom_source({"source": r"D:\ancien\dossier\x_0002.jp2"}) == "x_0002.jp2"
    assert nom_source({}) is None


def test_chemin_relatif_autre_disque(monkeypatch, tmp_path):
    assert chemin_relatif(tmp_path / "a" / "b.tif", tmp_path / "c") == "../a/b.tif"

    def refuse(*_a):
        raise ValueError("path is on mount 'D:', start on mount 'C:'")

    monkeypatch.setattr(lio.os.path, "relpath", refuse)
    assert chemin_relatif(tmp_path / "a" / "b.tif", tmp_path / "c") is None


def test_rapport_sans_chemin_absolu(projet, tmp_path):
    exports = projet / "exports"
    r = CliRunner().invoke(cli, ["export", str(projet / "masters"), "-o", str(exports), "--pdf"])
    assert r.exit_code == 0, r.output
    texte = (exports / "rapport.json").read_text(encoding="utf-8")
    _sans_absolu(texte, tmp_path)
    entree = json.loads(texte)["p_0001"]
    assert entree["master"] == "../masters/p_0001.tif"
    assert entree["pages"]["A4_blanc"]["fichiers"] == ["A4/p_0001_A4_blanc.pdf"]


# --- interface : lissa-ui.ini ----------------------------------------------------

QtWidgets = pytest.importorskip("PySide6.QtWidgets")
from PySide6.QtCore import QSettings  # noqa: E402

from lissa.ui import FenetreLissa, chemin_memorise  # noqa: E402


@pytest.fixture(scope="module")
def qapp():
    return QtWidgets.QApplication.instance() or QtWidgets.QApplication([])


def test_chemin_memorise(tmp_path):
    (tmp_path / "masters").mkdir()
    assert chemin_memorise(tmp_path / "masters", tmp_path) == "masters"
    assert chemin_memorise(tmp_path, tmp_path) == "."
    dehors = tmp_path.parent
    assert chemin_memorise(dehors, tmp_path) == str(dehors.resolve())


def test_ini_relatif_au_dossier_de_travail(qapp, tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    src = _sources(tmp_path / "src", noms=("p_0001",))
    ini = str(tmp_path.parent / f"{tmp_path.name}.ini")  # hors du dossier de travail
    f = FenetreLissa(src, tmp_path / "m", tmp_path / "x", reglages=tmp_path / "r",
                     parametres=QSettings(ini, QSettings.Format.IniFormat))
    f.close()
    s = QSettings(ini, QSettings.Format.IniFormat)
    assert [s.value(f"dossiers/{c}") for c in ("source", "masters", "exports", "reglages")] == ["src", "m", "x", "r"]
    f2 = FenetreLissa(parametres=QSettings(ini, QSettings.Format.IniFormat))
    assert [f2.dossier(c) for c in ("source", "masters")] == [Path("src"), Path("m")]
    assert f2.table.rowCount() == 1 and not f2.alerte.text()
    f2.close()


def test_dossier_memorise_introuvable(qapp, tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    ini = str(tmp_path / "ui.ini")
    s = QSettings(ini, QSettings.Format.IniFormat)
    s.setValue("dossiers/source", str(tmp_path / "ancien" / "sources"))
    s.setValue("dossiers/masters", str(tmp_path / "ancien" / "masters"))
    s.sync()
    f = FenetreLissa(parametres=QSettings(ini, QSettings.Format.IniFormat))
    alerte = f.alerte.text()
    assert "Dossier mémorisé introuvable (source)" in alerte and "à choisir" in alerte
    assert "Dossier mémorisé introuvable (masters)" in alerte and "dossier par défaut : masters" in alerte
    assert f.champs["masters"].text() == "masters" and f.champs["source"].text() == ""
    # Champ changé : le message disparaît.
    (tmp_path / "m2").mkdir()
    f.champs["masters"].setText(str(tmp_path / "m2"))
    f.actualiser()
    assert "(masters)" not in f.alerte.text() and "(source)" in f.alerte.text()
    f.close()
