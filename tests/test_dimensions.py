"""Étape 23 : alerte si un master a été redimensionné (ou recadré) dans GIMP."""

import hashlib
import json

import cv2
import numpy as np
import pytest

from lissa import lot
from lissa.io import Master, ecrire_master, lire_master
from test_export import _master
from test_gimp import _ecrire_facon_gimp
from test_lot import _kw_exports, _masters_export


def _sha(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()


def _reenregistrer(dossier, nom, transformer):
    m = lire_master(dossier, nom)
    rgb, alpha = transformer(m.rgb), transformer(m.alpha)
    _ecrire_facon_gimp(dossier / f"{nom}.tif", Master(rgb=rgb, alpha=alpha, meta=m.meta))


def _moitie(a):
    h, w = a.shape[:2]
    return np.ascontiguousarray(cv2.resize(a, (w // 2, h // 2), interpolation=cv2.INTER_AREA))


def _recadrer(a):
    return np.ascontiguousarray(a[10:-10, 5:])


def _master_note(w=120, h=160):
    """Master avec `dimensions` dans NOM.json, comme l'écrit `lissa master`."""
    m = _master(w, h)
    m.meta["dimensions"] = [w, h]
    return m


def test_master_intact_sans_avertissement(tmp_path):
    ecrire_master(tmp_path, _master_note())
    assert lire_master(tmp_path, "test_0001").avertissements == []


@pytest.mark.parametrize("transformer, taille", [(_moitie, "60 × 80"), (_recadrer, "115 × 140")])
def test_master_redimensionne_ou_recadre(tmp_path, transformer, taille):
    ecrire_master(tmp_path, _master_note())
    _reenregistrer(tmp_path, "test_0001", transformer)
    m = lire_master(tmp_path, "test_0001")
    assert len(m.avertissements) == 1
    av = m.avertissements[0]
    assert av.startswith(f"master de {taille} px au lieu de 120 × 160 px (NOM.json)")
    assert "ppp_reel 325.0" in av and "fausse si l'image a été redimensionnée" in av
    assert m.meta["ppp_reel"] == 325.0  # aucune correction de l'échelle


def test_ancien_master_sans_dimensions(tmp_path):
    m = _master_note()
    del m.meta["dimensions"]
    ecrire_master(tmp_path, m)
    assert lire_master(tmp_path, "test_0001").avertissements == []


def test_export_d_un_master_redimensionne(tmp_path):
    d, x = _masters_export(tmp_path / "m"), tmp_path / "x"
    for n in ("t_0001", "t_0002"):  # `dimensions` notées comme par `lissa master`
        js = d / f"{n}.json"
        meta = json.loads(js.read_text(encoding="utf-8"))
        meta["dimensions"] = [120, 160]
        js.write_text(json.dumps(meta), encoding="utf-8")
    lot.exports(d, x, **_kw_exports(tmp_path))
    _reenregistrer(d, "t_0001", _moitie)
    js_avant = _sha(d / "t_0001.json")
    b = lot.exports(d, x, **_kw_exports(tmp_path))
    res = {r.nom: r for r in b.resultats}
    assert res["t_0001"].statut == "traite"
    assert res["t_0001"].avertissements[0].startswith("master modifié depuis l'export")
    assert res["t_0001"].avertissements[1].startswith("master de 60 × 80 px au lieu de 120 × 160 px")
    assert res["t_0002"].statut == "ignore"
    rap = json.loads((x / "rapport.json").read_text(encoding="utf-8"))
    assert any(a.startswith("master de 60 × 80 px") for a in rap["t_0001"]["avertissements"])
    assert rap["t_0001"]["ppp_reel"] == 325.0
    assert not any("master de" in a for a in rap["t_0002"]["avertissements"])
    assert _sha(d / "t_0001.json") == js_avant  # NOM.json jamais réécrit par l'export
    # ppp_reel gardé : même taille imprimée, mais échelle notée doublée (fausse) pour le master réduit.
    mp1, mp2 = (rap[n]["pages"]["A4_blanc"]["mise_en_page"] for n in ("t_0001", "t_0002"))
    assert mp1["image_px"] == mp2["image_px"]
    assert mp1["echelle"] == pytest.approx(2 * mp2["echelle"], rel=0.02)
