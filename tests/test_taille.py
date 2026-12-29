"""Étape 24 : taille de l'image en fraction de la zone utile (`taille`)."""

import json

import pytest
from typer.testing import CliRunner

from lissa import lot
from lissa.cli import app
from lissa.config import Reglages
from lissa.mise_en_page import ErreurMiseEnPage, mettre_en_page
from test_lot import _kw_exports, _masters_export

W, H = 2947, 3991  # 0259 à 325 ppp


# --- Calcul de la mise en page ---------------------------------------------------

@pytest.mark.parametrize("fmt,image,position", [
    ("A5", (1328, 1798), (210, 328)),
    ("A4", (1884, 2551), (298, 460)),
    ("A3", (2666, 3610), (421, 650)),
])
def test_taille_1_identique_a_avant(fmt, image, position):
    """Valeurs relevées avant l'étape 24 : `taille = 1` ne change rien."""
    for r in (Reglages(), Reglages(taille=1.0)):
        mp = mettre_en_page(W, H, fmt, r)
        assert (mp.image_px, mp.position_px) == (image, position)


@pytest.mark.parametrize("fmt", ["A5", "A4", "A3"])
@pytest.mark.parametrize("dims", [(W, H), (2000, 4000), (4000, 3000), (3000, 3100)])
def test_taille_075(fmt, dims):
    plein = mettre_en_page(*dims, fmt, Reglages())
    mp = mettre_en_page(*dims, fmt, Reglages(taille=0.75))
    # Planche ×0,75 (à l'arrondi près), proportions gardées.
    for a, b in zip(mp.image_px, plein.image_px):
        assert abs(a - 0.75 * b) <= 1
    assert mp.echelle == pytest.approx(0.75 * plein.echelle)
    assert mp.agrandissement == pytest.approx(0.75 * plein.agrandissement)
    # Centrée en largeur, centrage optique en hauteur, marge minimale tenue.
    mg, m = mp.marges_px, mp.marge_px
    assert min(mg.values()) > m
    assert abs(mg["gauche"] - mg["droite"]) <= 1
    reste = mg["haut"] + mg["bas"] - 2 * m
    assert abs((mg["haut"] - m) - 0.45 * reste) <= 1


def test_taille_minimale():
    mp = mettre_en_page(W, H, "A4", Reglages(taille=0.1))
    assert min(mp.marges_px.values()) > mp.marge_px
    assert mp.image_px[0] == pytest.approx(0.1 * 1884, abs=1)


@pytest.mark.parametrize("taille", [0.0, 0.05, 1.01, 1.5, -0.5])
def test_bornes_refusees(taille):
    with pytest.raises(ErreurMiseEnPage, match="taille invalide"):
        mettre_en_page(W, H, "A4", Reglages(taille=taille))


# --- Priorité et rapport -----------------------------------------------------------

def _rapport(x):
    return json.loads((x / "rapport.json").read_text(encoding="utf-8"))


def _yaml(d, nom, texte):
    d.mkdir(parents=True, exist_ok=True)
    (d / f"{nom}.yaml").write_text(texte, encoding="utf-8")


def _kw(tmp_path, **kw):
    return _kw_exports(tmp_path, formats=["A4"], fonds=["blanc"], **kw)


def test_priorite(tmp_path):
    """config.py < _defaut.yaml du lot < NOM.yaml < --taille."""
    d, x, reg = _masters_export(tmp_path / "m"), tmp_path / "x", tmp_path / "reglages"
    lot.exports(d, x, **_kw(tmp_path))
    rap = _rapport(x)
    assert rap["t_0001"]["pages"]["A4_blanc"]["taille"] == 1.0
    assert rap["t_0001"]["taille"] == 1.0

    _yaml(reg, "_defaut", "taille: 0.9\n")
    _yaml(reg, "t_0002", "taille: 0.8\n")
    lot.exports(d, x, **_kw(tmp_path), force=True)
    rap = _rapport(x)
    assert [rap[n]["pages"]["A4_blanc"]["taille"] for n in ("t_0001", "t_0002")] == [0.9, 0.8]
    plein = mettre_en_page(120, 160, "A4", Reglages()).image_px[0]
    assert rap["t_0002"]["pages"]["A4_blanc"]["mise_en_page"]["image_px"][0] == pytest.approx(0.8 * plein, abs=1)

    lot.exports(d, x, **_kw(tmp_path), force=True, taille=0.7)
    rap = _rapport(x)
    assert [rap[n]["pages"]["A4_blanc"]["taille"] for n in ("t_0001", "t_0002")] == [0.7, 0.7]


def test_taille_invalide_dans_nom_yaml(tmp_path):
    d, x = _masters_export(tmp_path / "m"), tmp_path / "x"
    _yaml(tmp_path / "reglages", "t_0001", "taille: 1.5\n")
    b = lot.exports(d, x, **_kw(tmp_path))
    res = {r.nom: r for r in b.resultats}
    assert res["t_0001"].statut == "erreur" and "taille invalide" in res["t_0001"].message
    assert res["t_0002"].statut == "traite"


def test_cli_taille(tmp_path):
    d, x = _masters_export(tmp_path / "m"), tmp_path / "x"
    base = ["export", str(d), "--formats", "a4", "--pdf", "-o", str(x), "--reglages", str(tmp_path / "reglages")]
    assert CliRunner().invoke(app, base + ["--taille", "1.5"]).exit_code == 2
    assert CliRunner().invoke(app, base + ["--taille", "0.05"]).exit_code == 2
    res = CliRunner().invoke(app, base + ["--taille", "0.75"])
    assert res.exit_code == 0, res.output
    assert _rapport(x)["t_0001"]["pages"]["A4_blanc"]["taille"] == 0.75


# --- Signalement d'une autre mise en page -------------------------------------------

AUTRE = "exports existants faits avec une autre mise en page (A4_blanc) : --force pour refaire"


def test_autre_taille_ou_marge_signalee(tmp_path):
    d, x = _masters_export(tmp_path / "m", noms=("t_0001",)), tmp_path / "x"
    lot.exports(d, x, **_kw(tmp_path))
    pdf = next(x.rglob("*.pdf")).read_bytes()
    assert lot.exports(d, x, **_kw(tmp_path)).resultats[0].message == "exports existants (--force pour refaire)"
    assert lot.exports(d, x, **_kw(tmp_path), taille=1.0).resultats[0].message == "exports existants (--force pour refaire)"
    for kw in ({"taille": 0.75}, {"marge": 0.1}):
        b = lot.exports(d, x, **_kw(tmp_path), **kw)
        assert (b.resultats[0].statut, b.resultats[0].message) == ("ignore", AUTRE)
    assert next(x.rglob("*.pdf")).read_bytes() == pdf  # rien n'est refait
    # --force refait avec la nouvelle mise en page ; ensuite, plus de signalement.
    lot.exports(d, x, **_kw(tmp_path), taille=0.75, force=True)
    assert lot.exports(d, x, **_kw(tmp_path), taille=0.75).resultats[0].message == "exports existants (--force pour refaire)"
    assert lot.exports(d, x, **_kw(tmp_path)).resultats[0].message == AUTRE


def test_rapport_d_avant_l_etape_24(tmp_path):
    """Page sans `taille` ni `marge` : taille 1 et marge de la planche supposées ; marge gardée par page
    quand une autre page de la planche est refaite."""
    d, x = _masters_export(tmp_path / "m", noms=("t_0001",)), tmp_path / "x"
    lot.exports(d, x, **_kw(tmp_path))
    rap = _rapport(x)
    for p in rap["t_0001"]["pages"].values():
        del p["taille"], p["marge"]
    del rap["t_0001"]["taille"]
    (x / "rapport.json").write_text(json.dumps(rap), encoding="utf-8")

    assert lot.exports(d, x, **_kw(tmp_path)).resultats[0].message == "exports existants (--force pour refaire)"
    assert lot.exports(d, x, **_kw(tmp_path), taille=0.75).resultats[0].message == AUTRE

    # Une autre page refaite avec une autre marge : l'ancienne page garde la sienne.
    lot.exports(d, x, **_kw_exports(tmp_path, formats=["A5"], fonds=["blanc"]), marge=0.1)
    rap = _rapport(x)
    assert rap["t_0001"]["marge"] == 0.1
    assert rap["t_0001"]["pages"]["A4_blanc"]["marge"] == 0.12
    assert lot.exports(d, x, **_kw(tmp_path)).resultats[0].message == "exports existants (--force pour refaire)"
    assert lot.exports(d, x, **_kw(tmp_path), marge=0.1).resultats[0].message == AUTRE

    # Rapport sans marge du tout (ni page ni planche) : la marge n'est pas comparée.
    rap = _rapport(x)
    del rap["t_0001"]["marge"], rap["t_0001"]["pages"]["A4_blanc"]["marge"]
    (x / "rapport.json").write_text(json.dumps(rap), encoding="utf-8")
    assert lot.exports(d, x, **_kw(tmp_path), marge=0.2).resultats[0].message == "exports existants (--force pour refaire)"
