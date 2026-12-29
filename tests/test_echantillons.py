"""Étape 9 : critères de `scripts/echantillons.py` (sans traiter les échantillons)."""

import importlib.util
from pathlib import Path

_chemin = Path(__file__).resolve().parent.parent / "scripts" / "echantillons.py"
_spec = importlib.util.spec_from_file_location("echantillons", _chemin)
ech = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(ech)


def _ctrl(**k):
    c = {"fond_exact_strict": 1.0, "fond_exact_hors_encre": 1.0, "bord_px_non_fond": 0, "ecart_L_grille_fond": 0.0}
    c.update(k)
    return c


def test_planche_parfaite():
    e = {"controles": {"blanc": _ctrl(), "creme": _ctrl()}, "avertissements": []}
    assert all(ech.evaluer(e).values())


def test_criteres_rates():
    e = {"controles": {"blanc": _ctrl(fond_exact_hors_encre=0.99, bord_px_non_fond=3),
                       "creme": _ctrl(fond_exact_strict=0.9999, ecart_L_grille_fond=0.6)},
         "avertissements": ["taches nombreuses"]}
    rates = {k for k, v in ech.evaluer(e).items() if not v}
    assert rates == {"blanc_fond_exact_995", "blanc_bords_sans_lisere", "creme_fond_strict_exact",
                     "creme_grille_L", "sans_avertissement"}


def test_ecart_a_l_execution_precedente():
    assert ech._cellule(5, 5) == "5"
    assert "(+2)" in ech._cellule(7, 5)
    assert ech._cellule(None, 5) == "—"
    assert ech._valeur({"a": {"b": 1}}, ("a", "b")) == 1
    assert ech._valeur({"a": {}}, ("a", "b")) is None


def test_empreintes(tmp_path):
    (tmp_path / "x.jp2").write_bytes(b"abc")
    e = ech.empreintes(tmp_path)
    (tmp_path / "x.jp2").write_bytes(b"abd")
    assert ech.empreintes(tmp_path) != e


# --- Étape 14 : critères des exports -------------------------------------------------

import json  # noqa: E402
import os  # noqa: E402

import numpy as np  # noqa: E402
import tifffile  # noqa: E402
from typer.testing import CliRunner  # noqa: E402

from lissa.cli import app  # noqa: E402
from lissa.io import Master, ecrire_master  # noqa: E402

NOM = "test_0001"


def _master(w, h):
    rgb = np.full((h, w, 3), 0.2, np.float32)
    alpha = np.zeros((h, w), np.float32)
    alpha[h // 4 : 3 * h // 4, w // 4 : 3 * w // 4] = 1.0
    meta = {"nom": NOM, "ppp_reel": 325.0, "papier": {"srgb": [0.93, 0.87, 0.71], "creme": {"srgb": [1.0, 0.84, 0.66]}}}
    return Master(rgb=rgb, alpha=alpha, meta=meta)


def _exporter(tmp_path, w, h, formats=("A4",)):
    masters, sortie = tmp_path / "masters", tmp_path / "exports"
    ecrire_master(masters, _master(w, h))
    r = CliRunner().invoke(app, ["export", str(masters), "--formats", ",".join(formats), "--fond", "blanc,creme",
                                 "-o", str(sortie), "--reglages", str(tmp_path / "reglages")])
    assert r.exit_code == 0, r.output
    rapport = json.loads((sortie / "rapport.json").read_text(encoding="utf-8"))
    return masters, sortie, rapport


def _crit(masters, sortie, rapport, formats=("A4",)):
    return ech.evaluer_export(NOM, rapport, sortie, masters, formats=list(formats))


def test_export_conforme(tmp_path):
    # 1300 px de large : réduit en A4 (zone utile 1884 px, ×1,45 < 1,5).
    masters, sortie, rapport = _exporter(tmp_path, 1300, 1800)
    crit = _crit(masters, sortie, rapport)
    assert all(crit.values()), {k for k, v in crit.items() if not v}
    assert "A4_creme_tiff_marges_fond" in crit and "A4_blanc_pdf_mediabox" in crit


def test_export_marge_alteree(tmp_path):
    masters, sortie, rapport = _exporter(tmp_path, 1300, 1800)
    tif = sortie / "A4" / f"{NOM}_A4_creme.tif"
    img = tifffile.imread(tif)
    img[5, 5] = (0, 0, 0)  # un pixel de marge
    tifffile.imwrite(tif, img, photometric="rgb", resolution=(300, 300), resolutionunit="INCH",
                     iccprofile=b"x" * 128)
    crit = _crit(masters, sortie, rapport)
    rates = {k for k, v in crit.items() if not v}
    assert rates == {"A4_creme_tiff_marges_fond"}


def test_export_agrandissement_manquant_perime(tmp_path):
    masters, sortie, rapport = _exporter(tmp_path, 300, 400)  # petit master : agrandi bien au-delà de ×1,5
    (sortie / "A4" / f"{NOM}_A4_blanc.pdf").unlink()
    t = (masters / f"{NOM}.tif").stat().st_mtime + 10
    os.utime(masters / f"{NOM}.tif", (t, t))  # master plus récent que les exports
    rates = {k for k, v in _crit(masters, sortie, rapport).items() if not v}
    assert rates == {"export_sans_agrandissement", "A4_blanc_present", "A4_creme_a_jour",
                     "A4_creme_sans_agrandissement"}


def test_export_absent_du_rapport(tmp_path):
    assert ech.evaluer_export("inconnu", {}, tmp_path, tmp_path) == {"export_present": False}
