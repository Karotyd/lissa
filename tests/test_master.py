"""Étape 7 : master complet (traiter) sur une planche synthétique, contrat TIFF + NOM.json."""

import hashlib
import io
import json

import cv2
import numpy as np
import pytest
import tifffile
from PIL import Image, ImageCms

from lissa import config
from lissa.config import Reglages
from lissa.fond import composer
from lissa.io import lire_master, master_existe
from lissa.master import traiter

PAPIER = np.array([0.94, 0.87, 0.72], np.float32)


@pytest.fixture(scope="module")
def planche(tmp_path_factory):
    """Papier vignetté + grain + figure + texte + quelques points isolés (taches)."""
    d = tmp_path_factory.mktemp("master")
    h, w = 700, 520
    rng = np.random.default_rng(3)
    yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
    r2 = ((xx - w / 2) / w) ** 2 + ((yy - h / 2) / h) ** 2
    img = PAPIER * (1 - 0.25 * r2)[..., None]
    img = img + rng.normal(0, 0.006, img.shape).astype(np.float32)
    cv2.ellipse(img, (260, 300), (120, 170), 0, 0, 360, (0.25, 0.40, 0.15), -1)  # figure
    txt = np.zeros((h, w), np.uint8)
    cv2.putText(txt, "12.", (60, 640), cv2.FONT_HERSHEY_SIMPLEX, 1.2, 255, 3)  # texte
    img[txt > 0] = 0.1
    for x, y in [(460, 60), (40, 80), (480, 520)]:  # taches isolées
        cv2.circle(img, (x, y), 2, (0.55, 0.45, 0.35), -1)
    src = d / "planche_0042.png"
    Image.fromarray(np.clip(np.rint(img * 255), 0, 255).astype(np.uint8)).save(src)
    sha = hashlib.sha256(src.read_bytes()).hexdigest()
    m = traiter(src, d / "masters", Reglages(), d / "previews")
    return d, src, sha, m


def test_fichiers_et_source_intacte(planche):
    d, src, sha, _ = planche
    assert master_existe(d / "masters", "planche_0042")
    assert (d / "previews" / "planche_0042_taches.png").is_file()
    assert not list((d / "masters").glob("*.tmp"))
    assert hashlib.sha256(src.read_bytes()).hexdigest() == sha


def test_contrat_tiff(planche):
    d, *_ = planche
    with tifffile.TiffFile(d / "masters" / "planche_0042.tif") as t:
        p = t.pages[0]
        assert p.dtype == np.uint16 and p.shape == (700, 520, 4)
        assert tuple(p.extrasamples) == (tifffile.EXTRASAMPLE.UNASSALPHA,)
        assert p.compression == tifffile.COMPRESSION.ADOBE_DEFLATE
        prof = ImageCms.ImageCmsProfile(io.BytesIO(p.tags[34675].value))
        assert "sRGB" in ImageCms.getProfileDescription(prof)
        x = p.tags["XResolution"].value
        assert round(x[0] / x[1]) == round(Reglages().ppp_reel)
        desc = json.loads(p.description)
        assert desc["logiciel"] == "lissa" and desc["page"] == 42 and desc["version"] == config.VERSION
        assert desc["source"].endswith("planche_0042.png")
        assert desc["reglages"]["ppp_reel"] == Reglages().ppp_reel  # réglages utilisés (spec)
        a = p.asarray()
    meta = json.loads((d / "masters" / "planche_0042.json").read_text(encoding="utf-8"))
    pap16 = np.rint(np.array(meta["papier"]["srgb"]) * 65535).astype(np.uint16)
    nul = a[..., 3] == 0
    assert nul.mean() > 0.5
    # Là où alpha = 0 dans le fichier, RGB = couleur papier exacte.
    assert np.all(a[nul][:, :3] == pap16)


def test_contrat_json(planche):
    d, *_ = planche
    meta = json.loads((d / "masters" / "planche_0042.json").read_text(encoding="utf-8"))
    for k in ("nom", "version", "date", "source_nom", "source_rel", "page", "dimensions", "ppp_reel", "alpha",
              "papier", "geometrie", "reglages", "stats", "avertissements"):
        assert k in meta, k
    assert meta["page"] == 42 and meta["dimensions"] == [520, 700]
    assert meta["alpha"] == "non premultiplie"
    p = meta["papier"]
    for k in ("srgb", "lab", "hex", "creme"):
        assert k in p, k
    assert np.abs(np.array(p["srgb"]) - PAPIER).max() < 0.03
    assert set(meta["reglages"]) == Reglages.noms_champs()
    for k in ("couverture_papier", "aplat_ecart_grille_L_avant", "aplat_ecart_grille_L_apres",
              "papier_alpha_nul", "taches_supprimees", "taches_par_dm2"):
        assert k in meta["stats"], k
    assert meta["stats"]["aplat_ecart_grille_L_apres"] < meta["stats"]["aplat_ecart_grille_L_avant"]
    assert meta["stats"]["taches_supprimees"] >= 3
    assert isinstance(meta["avertissements"], list)


def test_relecture_et_composition(planche):
    d, _, _, m = planche
    m2 = lire_master(d / "masters", "planche_0042")
    assert m2.meta == json.loads(json.dumps(m.meta))
    assert np.array_equal(m2.alpha, m.alpha)  # alpha déjà quantifié à 16 bits
    blanc = composer(m2, "blanc")
    assert np.all(blanc[m2.alpha == 0] == 1.0)
    # Taches supprimées : fond blanc exact à leur place.
    for x, y in [(460, 60), (40, 80), (480, 520)]:
        assert np.all(blanc[y - 4:y + 5, x - 4:x + 5] == 1.0)
    # Figure et texte conservés.
    assert m2.alpha[300, 260] > 0.7  # vert moyen : alpha C2A ≈ 0,79
    assert m2.alpha[600:650, 60:140].max() > 0.85  # gris 0,1 : alpha ≈ 1 − 0,1/0,94


def test_master_incomplet_refait(tmp_path):
    (tmp_path / "x.tif").write_bytes(b"")
    assert not master_existe(tmp_path, "x")
    (tmp_path / "x.json").write_text("{}")
    assert master_existe(tmp_path, "x")
