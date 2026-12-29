"""Étape 18 : aperçu réduit (moyenne prémultipliée) et cache, sans Qt."""

import numpy as np
import pytest

from lissa.apercu import CacheApercu, _moyenne_blocs, facteur, image_composee, reduire_master
from lissa.couleur import vers_u8
from lissa.fond import composer, couleur_fond
from lissa.io import ecrire_master
from test_export import _master


@pytest.mark.parametrize("fond", ["blanc", "creme", "#336699"])
def test_reduction_equivaut_a_composer_puis_reduire(fond):
    m = _master(301, 403)  # dimensions non multiples du facteur : blocs incomplets au bord
    k = facteur(403, 301, cote=100)
    assert k == 5
    r = reduire_master(m, cote=100)
    assert r.alpha.shape == (81, 61)
    attendu = _moyenne_blocs(composer(m, fond), k)
    assert np.abs(composer(r, fond) - attendu).max() < 1e-5


@pytest.mark.parametrize("fond", ["blanc", "creme", "#336699"])
def test_fond_exact_dans_l_apercu(fond):
    m = _master(301, 403)
    r = reduire_master(m, cote=100)
    img = image_composee(r, fond)
    f8 = vers_u8(np.asarray(couleur_fond(fond, m), np.float32))
    vide = r.alpha == 0
    assert vide.sum() > 0.4 * vide.size
    assert (img[vide] == f8).all()
    assert (img[r.alpha == 1] != f8).any(axis=-1).all()  # l'encre opaque reste distincte du fond


def test_petit_master_non_reduit():
    m = _master(40, 50)
    assert reduire_master(m, cote=100) is m


def test_cache(tmp_path):
    m = _master(300, 400)
    ecrire_master(tmp_path, m)
    c = CacheApercu(taille=2, cote=100)
    r1 = c.master(tmp_path, "test_0001")
    assert r1.alpha.shape == (100, 75)
    assert c.master(tmp_path, "test_0001") is r1  # relu depuis le cache
    plein = c.master(tmp_path, "test_0001", plein=True)
    assert plein.alpha.shape == (400, 300)
    assert c.master(tmp_path, "absent") is None
    # Master réécrit : le cache ne le sert plus.
    m.alpha[:] = 0
    ecrire_master(tmp_path, m)
    import os
    tif = tmp_path / "test_0001.tif"
    os.utime(tif, ns=(tif.stat().st_atime_ns, tif.stat().st_mtime_ns + 10**9))
    assert c.master(tmp_path, "test_0001").alpha.max() == 0
