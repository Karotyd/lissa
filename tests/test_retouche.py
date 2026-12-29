"""Étape 22 : reconnaître et protéger un master retouché ; exports périmés (empreinte du master)."""

import hashlib
import json
import os
import time

import pytest
from typer.testing import CliRunner

from lissa import lot
from lissa.cli import app
from lissa.io import Master, ecrire_master, empreinte, etat_master, lire_master
from test_export import _master
from test_gimp import _ecrire_facon_gimp
from test_lot import _kw_exports, _kw_masters, _masters_export, _sha, _sources


def _sha_fichier(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()


def _gommer(dossier, nom):
    """Retouche façon GIMP : un coin de l'alpha gommé, même nom, à côté de NOM.json."""
    m = lire_master(dossier, nom)
    alpha = m.alpha.copy()
    alpha[: alpha.shape[0] // 3, : alpha.shape[1] // 3] = 0.0
    _ecrire_facon_gimp(dossier / f"{nom}.tif", Master(rgb=m.rgb, alpha=alpha, meta=m.meta))


def _sans_empreinte(dossier, nom):
    """Ancien master (d'avant l'étape 22) : NOM.json sans `tif_sha256`."""
    js = dossier / f"{nom}.json"
    meta = json.loads(js.read_text(encoding="utf-8"))
    del meta["tif_sha256"]
    js.write_text(json.dumps(meta), encoding="utf-8")


def _dater(p, t):
    os.utime(p, (t, t))


# --- Empreinte et état ---------------------------------------------------------

def test_empreinte_ecrite(tmp_path):
    tif, js = ecrire_master(tmp_path, _master(60, 80))
    note = json.loads(js.read_text(encoding="utf-8"))["tif_sha256"]
    assert note == _sha_fichier(tif) == empreinte(tif)
    assert etat_master(tmp_path, "test_0001") == "lissa"
    assert not list(tmp_path.glob("*.tmp"))


def test_etats(tmp_path):
    assert etat_master(tmp_path, "test_0001") == "absent"
    tif, js = ecrire_master(tmp_path, _master(60, 80))
    _gommer(tmp_path, "test_0001")
    assert etat_master(tmp_path, "test_0001") == "retouche"
    # Même contenu réécrit, dates changées : toujours d'après l'empreinte.
    _dater(tif, time.time() - 3600)
    assert etat_master(tmp_path, "test_0001") == "retouche"
    js.write_text("{illisible", encoding="utf-8")
    assert etat_master(tmp_path, "test_0001") == "incomplet"
    js.unlink()
    assert etat_master(tmp_path, "test_0001") == "incomplet"
    (tmp_path / "x.json").write_text("{}", encoding="utf-8")
    assert etat_master(tmp_path, "x") == "incomplet"


@pytest.mark.parametrize("ecart, attendu", [(-3600, "lissa"), (-0.01, "lissa"), (0, "lissa"), (30, "lissa"),
                                            (59, "lissa"), (61, "retouche"), (3600, "retouche")])
def test_ancien_master_tolerance(tmp_path, ecart, attendu):
    """Sans empreinte : retouché si le .tif est plus récent que le .json de plus de 60 s (deux ordres d'écriture)."""
    tif, js = ecrire_master(tmp_path, _master(60, 80))
    _sans_empreinte(tmp_path, "test_0001")
    t = time.time() - 10_000
    _dater(js, t)
    _dater(tif, t + ecart)
    assert etat_master(tmp_path, "test_0001") == attendu


def test_retouche_gimp_reconnue_ancien_master(tmp_path):
    ecrire_master(tmp_path, _master(60, 80))
    _sans_empreinte(tmp_path, "test_0001")
    _dater(tmp_path / "test_0001.json", time.time() - 600)
    _gommer(tmp_path, "test_0001")  # GIMP ne touche que le .tif
    assert etat_master(tmp_path, "test_0001") == "retouche"


# --- Protection des masters retouchés --------------------------------------------

def test_force_ne_touche_pas_un_master_retouche(tmp_path):
    src, m = _sources(tmp_path / "src"), tmp_path / "m"
    lot.masters(src, m, **_kw_masters(tmp_path))
    _gommer(m, "p_0002")
    retouche = _sha_fichier(m / "p_0002.tif"), _sha_fichier(m / "p_0002.json")
    b = lot.masters(src, m, **_kw_masters(tmp_path), force=True)
    statuts = {r.nom: (r.statut, r.message) for r in b.resultats}
    assert statuts["p_0001"][0] == statuts["p_0003"][0] == "traite"
    assert statuts["p_0002"] == ("ignore", lot.RETOUCHE_NON_REFAIT)
    assert (_sha_fichier(m / "p_0002.tif"), _sha_fichier(m / "p_0002.json")) == retouche
    assert not (m / "_retouches").exists()
    # Sans --force : message habituel.
    b = lot.masters(src, m, **_kw_masters(tmp_path), only=["p_0002"])
    assert b.resultats[0].message == "master existant (--force pour refaire)"


def test_ecraser_retouches_copie_puis_refait(tmp_path):
    src, m = _sources(tmp_path / "src"), tmp_path / "m"
    lot.masters(src, m, **_kw_masters(tmp_path))
    _gommer(m, "p_0002")
    retouche = _sha_fichier(m / "p_0002.tif"), _sha_fichier(m / "p_0002.json")
    avant_src = _sha(src)
    with pytest.raises(lot.ErreurLot, match="--force"):
        lot.masters(src, m, **_kw_masters(tmp_path), ecraser_retouches=True)
    b = lot.masters(src, m, **_kw_masters(tmp_path), force=True, ecraser_retouches=True, only=["p_0002"])
    assert b.resultats[0].statut == "traite"
    assert "copie gardée" in b.resultats[0].avertissements[0]
    copies = sorted((m / "_retouches").iterdir())
    assert [p.suffix for p in copies] == [".json", ".tif"]
    assert copies[0].stem.startswith("p_0002_") and copies[0].stem == copies[1].stem
    assert (_sha_fichier(copies[1]), _sha_fichier(copies[0])) == retouche
    assert etat_master(m, "p_0002") == "lissa"
    assert _sha(src) == avant_src
    # Les copies ne sont pas prises pour des masters.
    assert [e.nom for e in lot.etat_planches(src, m, None)] == ["p_0001", "p_0002", "p_0003"]


def test_cli_ecraser_retouches_suppose_force(tmp_path):
    src = _sources(tmp_path / "src")
    r = CliRunner().invoke(app, ["master", str(src), "-o", str(tmp_path / "m"), "--previews", str(tmp_path / "p"),
                                 "--reglages", str(tmp_path / "r"), "--ecraser-retouches"])
    assert r.exit_code != 0 and not (tmp_path / "m").exists()


def test_json_illisible_master_non_refait(tmp_path):
    src, m = _sources(tmp_path / "src", noms=("p_0001",)), tmp_path / "m"
    lot.masters(src, m, **_kw_masters(tmp_path))
    (m / "p_0001.json").write_text("{illisible", encoding="utf-8")
    avant = _sha_fichier(m / "p_0001.tif")
    b = lot.masters(src, m, **_kw_masters(tmp_path), force=True)
    assert b.resultats[0].statut == "erreur" and "illisible" in b.resultats[0].message
    assert _sha_fichier(m / "p_0001.tif") == avant


def test_etat_planches_retouche(tmp_path):
    src, m = _sources(tmp_path / "src", noms=("p_0001", "p_0002")), tmp_path / "m"
    lot.masters(src, m, **_kw_masters(tmp_path))
    _gommer(m, "p_0002")
    etats = {e.nom: e for e in lot.etat_planches(src, m, None)}
    assert (etats["p_0001"].etat_master, etats["p_0001"].master) == ("lissa", True)
    assert (etats["p_0002"].etat_master, etats["p_0002"].master) == ("retouche", True)


# --- Exports périmés -------------------------------------------------------------

def _pdfs(x):
    return {p.relative_to(x).as_posix(): _sha_fichier(p) for p in sorted(x.rglob("*.pdf"))}


def test_export_perime_refait_d_apres_l_empreinte(tmp_path):
    d, x = _masters_export(tmp_path / "m"), tmp_path / "x"
    lot.exports(d, x, **_kw_exports(tmp_path))
    rap = json.loads((x / "rapport.json").read_text(encoding="utf-8"))
    assert rap["t_0001"]["pages"]["A4_blanc"]["master_sha256"] == _sha_fichier(d / "t_0001.tif")
    avant = _pdfs(x)

    # Dates du master changées, contenu identique : rien n'est refait.
    for p in d.iterdir():
        _dater(p, time.time() + 3600)
    b = lot.exports(d, x, **_kw_exports(tmp_path))
    assert [r.statut for r in b.resultats] == ["ignore", "ignore"]
    assert b.resultats[0].message == "exports existants (--force pour refaire)"
    assert _pdfs(x) == avant

    # Master retouché (dates remises dans le passé : sans effet) : ses exports sont refaits.
    _gommer(d, "t_0001")
    _dater(d / "t_0001.tif", time.time() - 10 * 86400)
    b = lot.exports(d, x, **_kw_exports(tmp_path))
    res = {r.nom: r for r in b.resultats}
    assert res["t_0001"].statut == "traite"
    assert res["t_0001"].avertissements[0].startswith("master modifié depuis l'export : refait (A5_blanc")
    assert res["t_0002"].statut == "ignore"
    apres = _pdfs(x)
    assert all(apres[k] != v for k, v in avant.items() if k.split("/")[1].startswith("t_0001"))
    assert all(apres[k] == v for k, v in avant.items() if k.split("/")[1].startswith("t_0002"))
    rap = json.loads((x / "rapport.json").read_text(encoding="utf-8"))
    assert {p["master_sha256"] for p in rap["t_0001"]["pages"].values()} == {_sha_fichier(d / "t_0001.tif")}

    # Une fois refaits, les exports sont à jour.
    b = lot.exports(d, x, **_kw_exports(tmp_path))
    assert [r.statut for r in b.resultats] == ["ignore", "ignore"]


def test_export_perime_une_page_sur_deux(tmp_path):
    """L'empreinte est notée par page : une page faite après la retouche ne masque pas les autres."""
    d, x = _masters_export(tmp_path / "m", noms=("t_0001",)), tmp_path / "x"
    lot.exports(d, x, **_kw_exports(tmp_path, formats=["A4"], fonds=["blanc"]))
    _gommer(d, "t_0001")
    lot.exports(d, x, **_kw_exports(tmp_path, formats=["A5"], fonds=["blanc"]))
    b = lot.exports(d, x, **_kw_exports(tmp_path, formats=["A5", "A4"], fonds=["blanc"]))
    assert b.resultats[0].statut == "traite"
    assert b.resultats[0].avertissements[0] == "master modifié depuis l'export : refait (A4_blanc)"


def test_export_sans_empreinte_signale(tmp_path):
    d, x = _masters_export(tmp_path / "m"), tmp_path / "x"
    lot.exports(d, x, **_kw_exports(tmp_path))
    rap = json.loads((x / "rapport.json").read_text(encoding="utf-8"))
    for e in rap.values():  # exports d'avant l'étape 22
        for p in e["pages"].values():
            del p["master_sha256"]
    (x / "rapport.json").write_text(json.dumps(rap), encoding="utf-8")
    _gommer(d, "t_0001")
    avant = _pdfs(x)
    b = lot.exports(d, x, **_kw_exports(tmp_path))
    assert [r.statut for r in b.resultats] == ["ignore", "ignore"]
    assert b.resultats[0].message == ("exports sans empreinte du master (A5_blanc, A5_creme, A4_blanc, A4_creme) : "
                                      "master non vérifiable, --force pour refaire")
    assert _pdfs(x) == avant
    # Rapport absent : même signalement.
    (x / "rapport.json").unlink()
    b = lot.exports(d, x, **_kw_exports(tmp_path))
    assert "non vérifiable" in b.resultats[1].message
    # --force refait et note l'empreinte.
    lot.exports(d, x, **_kw_exports(tmp_path), force=True)
    b = lot.exports(d, x, **_kw_exports(tmp_path))
    assert [r.message for r in b.resultats] == ["exports existants (--force pour refaire)"] * 2


def test_tout_protege_la_retouche_et_refait_ses_exports(tmp_path):
    src, m, x = _sources(tmp_path / "src", noms=("p_0001", "p_0002")), tmp_path / "m", tmp_path / "x"
    kw = dict(previews=tmp_path / "previews", reglages=tmp_path / "reglages", formats=["A5"], fonds=["blanc"],
              types=["pdf"])
    lot.tout(src, m, x, **kw)
    _gommer(m, "p_0002")
    retouche = _sha_fichier(m / "p_0002.tif")
    b = lot.tout(src, m, x, **kw, refaire_masters=True)
    assert {r.nom: r.statut for r in b.masters.resultats} == {"p_0001": "traite", "p_0002": "ignore"}
    assert _sha_fichier(m / "p_0002.tif") == retouche
    ex = {r.nom: r for r in b.exports.resultats}
    assert ex["p_0001"].statut == ex["p_0002"].statut == "traite"
    assert ex["p_0002"].avertissements[0].startswith("master modifié depuis l'export")
