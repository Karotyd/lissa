"""Lecture des sources et aller-retour du master TIFF RGBA 16 bits + NOM.json."""

import hashlib
import io
from pathlib import Path

import numpy as np
import pytest
import tifffile
from PIL import Image, ImageCms

from lissa.couleur import vers_u16
from lissa.io import Master, ecrire_master, lire_master, lire_source, lister_masters, lister_sources, numero_page

ECHANTILLONS = Path(__file__).resolve().parent.parent / "Echantillon-test"


def _sha(p: Path) -> str:
    return hashlib.sha256(p.read_bytes()).hexdigest()


def _master(nom="planche_0042"):
    rng = np.random.default_rng(1)
    rgb = rng.random((24, 30, 3), dtype=np.float32)
    alpha = rng.random((24, 30), dtype=np.float32)
    alpha[:5] = 0.0
    meta = {"nom": nom, "version": "0.1.0", "source": "x.jp2", "page": 42, "ppp_reel": 325.0,
            "papier": {"srgb": [0.93, 0.87, 0.71], "lab": [88.0, 2.0, 18.0], "hex": "#EDDEB5"}}
    return Master(rgb=rgb, alpha=alpha, meta=meta)


def test_aller_retour_master(tmp_path):
    m = _master()
    tif, js = ecrire_master(tmp_path, m)
    assert tif.name == "planche_0042.tif" and js.name == "planche_0042.json"
    m2 = lire_master(tif)
    # Quantification 16 bits seulement.
    assert np.array_equal(vers_u16(m2.rgb), vers_u16(m.rgb))
    assert np.array_equal(vers_u16(m2.alpha), vers_u16(m.alpha))
    assert np.all(m2.alpha[:5] == 0.0)
    assert m2.meta == m.meta
    assert m2.papier_srgb == (0.93, 0.87, 0.71)
    # Relecture par dossier + nom.
    m3 = lire_master(tmp_path, "planche_0042")
    assert np.array_equal(m3.alpha, m2.alpha)
    assert lister_masters(tmp_path) == [tif]
    assert not list(tmp_path.glob("*.tmp"))


def test_format_tiff(tmp_path):
    tif, _ = ecrire_master(tmp_path, _master())
    with tifffile.TiffFile(tif) as t:
        p = t.pages[0]
        assert p.dtype == np.uint16 and p.shape == (24, 30, 4)
        assert p.photometric == tifffile.PHOTOMETRIC.RGB
        assert tuple(p.extrasamples) == (tifffile.EXTRASAMPLE.UNASSALPHA,)  # alpha non prémultiplié
        assert p.compression == tifffile.COMPRESSION.ADOBE_DEFLATE
        assert 34675 in p.tags  # profil ICC
        prof = ImageCms.ImageCmsProfile(io.BytesIO(p.tags[34675].value))
        assert "sRGB" in ImageCms.getProfileDescription(prof)
        assert '"page": 42' in p.description
        x = p.tags["XResolution"].value
        assert round(x[0] / x[1]) == 325


def test_lire_master_refuse_rgb(tmp_path):
    tifffile.imwrite(tmp_path / "a.tif", np.zeros((4, 4, 3), np.uint16), photometric="rgb")
    with pytest.raises(ValueError):
        lire_master(tmp_path / "a.tif")


def test_lire_source_png_lecture_seule(tmp_path):
    a = (np.arange(4 * 5 * 3) % 256).astype(np.uint8).reshape(4, 5, 3)
    p = tmp_path / "s_0007.png"
    Image.fromarray(a).save(p)
    avant = _sha(p)
    img = lire_source(p)
    assert img.dtype == np.float32 and img.shape == (4, 5, 3)
    assert np.allclose(img * 255, a)
    assert _sha(p) == avant
    assert lister_sources(tmp_path) == [p]


def test_numero_page():
    assert numero_page("mobot31753002839139_0259") == 259
    assert numero_page("digitalis") is None


@pytest.mark.skipif(not ECHANTILLONS.is_dir(), reason="échantillons absents")
def test_lire_echantillon_jp2():
    sources = lister_sources(ECHANTILLONS)
    assert len(sources) >= 1
    p = sources[0]
    avant = _sha(p)
    img = lire_source(p)
    assert img.dtype == np.float32 and img.ndim == 3 and img.shape[2] == 3
    assert img.shape[0] > 3000 and 0.0 <= img.min() and img.max() <= 1.0
    assert _sha(p) == avant
