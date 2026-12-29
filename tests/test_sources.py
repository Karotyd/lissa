"""Étape 15 : lecture robuste des sources (JPG, PNG, TIFF), ICC, refus, ppp du lot, collisions."""

import hashlib
import json

import cv2
import numpy as np
import pytest
import tifffile
from PIL import Image
from typer.testing import CliRunner

from lissa.cli import app
from lissa.config import Reglages
from lissa.io import collisions_sources, lire_source
from lissa.master import avertissement_ppp
from lissa.reglages import ErreurReglages, charger
from lissa.sources import ErreurSource, convertir_srgb, orienter, ouvrir_source
from outils_icc import adobe_vers_srgb, gris_vers_srgb, profil_adobe_rgb, profil_gris

H, W = 24, 32


def _sha(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()


def _rgb16(graine=0):
    rng = np.random.default_rng(graine)
    return rng.integers(0, 65536, (H, W, 3), dtype=np.uint16)


def _rgb8(graine=0):
    rng = np.random.default_rng(graine)
    return rng.integers(0, 256, (H, W, 3), dtype=np.uint8)


def _ecrire_png16(p, a):
    """PNG 16 bits (OpenCV écrit en BGR)."""
    b = a[..., ::-1] if a.ndim == 3 and a.shape[2] == 3 else a
    ok, buf = cv2.imencode(".png", np.ascontiguousarray(b))
    assert ok
    p.write_bytes(buf.tobytes())


# --- formats ----------------------------------------------------------------------

def test_png_8_bits(tmp_path):
    a = _rgb8()
    p = tmp_path / "a.png"
    Image.fromarray(a).save(p)
    s = ouvrir_source(p)
    assert np.array_equal(s.image, a.astype(np.float32) / 255)
    assert s.infos["format"] == "PNG" and s.infos["bits"] == 8 and s.avertissements == []


def test_png_16_bits_pleine_precision(tmp_path):
    a = _rgb16()
    p = tmp_path / "a.png"
    _ecrire_png16(p, a)
    avant = _sha(p)
    s = ouvrir_source(p)
    assert s.infos["bits"] == 16 and s.infos["canaux"] == "RGB"
    assert np.abs(s.image - a / 65535).max() < 1e-6
    assert _sha(p) == avant


def test_png_gris_16_bits(tmp_path):
    g = _rgb16()[..., 0]
    p = tmp_path / "g.png"
    _ecrire_png16(p, g)
    s = ouvrir_source(p)
    assert s.image.shape == (H, W, 3)
    assert np.abs(s.image[..., 1] - g / 65535).max() < 1e-6
    assert np.array_equal(s.image[..., 0], s.image[..., 2])


def test_png_palette_et_gris_8(tmp_path):
    a = _rgb8()
    p = tmp_path / "p.png"
    Image.fromarray(a).quantize(16).save(p)
    attendu = np.asarray(Image.open(p).convert("RGB"), np.float32) / 255
    assert np.array_equal(ouvrir_source(p).image, attendu)
    q = tmp_path / "g.png"
    Image.fromarray(a[..., 0]).save(q)
    s = ouvrir_source(q)
    assert np.array_equal(s.image[..., 2], a[..., 0] / np.float32(255)) and s.infos["canaux"] == "L"


def test_alpha_ignore_avec_avertissement(tmp_path):
    a = np.dstack([_rgb8(), np.full((H, W), 128, np.uint8)])
    p = tmp_path / "a.png"
    Image.fromarray(a, "RGBA").save(p)
    s = ouvrir_source(p)
    assert np.array_equal(s.image, a[..., :3] / np.float32(255))
    assert s.infos["alpha_ignore"] and any("alpha" in x for x in s.avertissements)


@pytest.mark.parametrize("bits", [8, 16])
def test_tiff_rgb(tmp_path, bits):
    a = _rgb8() if bits == 8 else _rgb16()
    p = tmp_path / "a.tif"
    tifffile.imwrite(p, a, photometric="rgb", resolution=(400, 400), resolutionunit="INCH")
    s = ouvrir_source(p)
    assert np.abs(s.image - a / (255 if bits == 8 else 65535)).max() < 1e-6
    assert s.infos["bits"] == bits and s.infos["ppp_declare"] == 400


def test_tiff_plans_separes_gris_palette_miniswhite_float(tmp_path):
    a = _rgb16()
    p = tmp_path / "plan.tif"
    tifffile.imwrite(p, np.moveaxis(a, -1, 0), photometric="rgb", planarconfig="separate")
    assert np.abs(ouvrir_source(p).image - a / 65535).max() < 1e-6

    g = a[..., 0]
    p = tmp_path / "gris.tif"
    tifffile.imwrite(p, g, photometric="minisblack")
    assert np.abs(ouvrir_source(p).image[..., 1] - g / 65535).max() < 1e-6

    p = tmp_path / "blanc.tif"
    tifffile.imwrite(p, g, photometric="miniswhite")
    assert np.abs(ouvrir_source(p).image[..., 0] - (65535 - g) / 65535).max() < 1e-6

    idx = (np.arange(H * W) % 4).reshape(H, W).astype(np.uint8)
    cmap = np.zeros((3, 256), np.uint16)
    cmap[:, :4] = [[0, 65535, 0, 30000], [0, 0, 65535, 30000], [65535, 0, 0, 30000]]
    p = tmp_path / "palette.tif"
    tifffile.imwrite(p, idx, photometric="palette", colormap=cmap)
    s = ouvrir_source(p)
    assert np.allclose(s.image[0, 1], [1, 0, 0]) and np.allclose(s.image[0, 3], 30000 / 65535)

    f = np.random.default_rng(1).random((H, W, 3)).astype(np.float32)
    p = tmp_path / "f.tif"
    tifffile.imwrite(p, f, photometric="rgb")
    assert np.allclose(ouvrir_source(p).image, f)


def test_tiff_rgba_et_ppp_en_cm(tmp_path):
    a = np.dstack([_rgb16(), np.full((H, W), 9, np.uint16)])
    p = tmp_path / "a.tif"
    tifffile.imwrite(p, a, photometric="rgb", extrasamples=["unassalpha"], resolution=(100, 100),
                     resolutionunit="CENTIMETER")
    s = ouvrir_source(p)
    assert s.image.shape == (H, W, 3) and s.infos["alpha_ignore"]
    assert s.infos["ppp_declare"] == pytest.approx(254.0)


@pytest.mark.parametrize("orientation", [1, 2, 3, 4, 5, 6, 7, 8])
def test_orientation_exif_jpg(tmp_path, orientation):
    """Un JPG pris tourné : l'image lue doit être celle « vue » (PIL.ImageOps.exif_transpose)."""
    from PIL import ImageOps

    a = np.zeros((40, 64, 3), np.uint8)
    a[:20, :32] = (255, 0, 0)  # repère en haut à gauche
    a[30:, 50:] = (0, 0, 255)
    im = Image.fromarray(a)
    exif = im.getexif()
    exif[274] = orientation
    p = tmp_path / "o.jpg"
    im.save(p, quality=95, exif=exif)
    attendu = np.asarray(ImageOps.exif_transpose(Image.open(p)), np.float32) / 255
    s = ouvrir_source(p)
    assert s.image.shape == attendu.shape
    assert np.array_equal(s.image, attendu)
    assert s.infos["orientation_exif"] == orientation


def test_orienter_inverse():
    a = np.arange(12).reshape(3, 4)
    assert orienter(a, 6).shape == (4, 3)
    assert np.array_equal(orienter(orienter(a, 3), 3), a)
    assert np.array_equal(orienter(a, None), a)


# --- ICC --------------------------------------------------------------------------

COULEURS = np.array([[0.78, 0.39, 0.2], [0.2, 0.55, 0.35], [0.5, 0.5, 0.5], [0.94, 0.9, 0.78],
                     [0.1, 0.1, 0.12], [0.95, 0.85, 0.6]])


def _mosaique(couleurs, reps=4):
    return np.repeat(np.repeat(couleurs[None], reps, 0), reps, 1)


def test_icc_adobe_rgb_8_bits(tmp_path):
    a = np.clip(np.rint(_mosaique(COULEURS) * 255), 0, 255).astype(np.uint8)
    p = tmp_path / "adobe.png"
    Image.fromarray(a).save(p, icc_profile=profil_adobe_rgb())
    s = ouvrir_source(p)
    assert s.infos["icc_converti_srgb"] and "Adobe" in s.infos["icc"]
    assert np.abs(s.image - adobe_vers_srgb(a / 255)).max() < 0.006


def test_icc_adobe_rgb_16_bits_exact(tmp_path):
    """16 bits : calcul matrice + courbes en float, exact sur tout le gamut (couleurs écrêtées comprises)."""
    a = np.random.default_rng(5).integers(0, 65536, (H, W, 3)).astype(np.uint16)
    p = tmp_path / "adobe.tif"
    tifffile.imwrite(p, a, photometric="rgb", iccprofile=profil_adobe_rgb())
    s = ouvrir_source(p)
    assert s.infos["icc_converti_srgb"]
    assert np.abs(s.image - adobe_vers_srgb(a / 65535)).max() < 0.001
    # Lisse : un dégradé 16 bits reste un dégradé fin (pas de marches à 8 bits).
    rampe = np.repeat(np.linspace(0.2, 0.8, 4096)[None, :, None], 3, 2)
    p2 = tmp_path / "rampe.tif"
    tifffile.imwrite(p2, np.rint(rampe * 65535).astype(np.uint16), photometric="rgb", iccprofile=profil_adobe_rgb())
    v = ouvrir_source(p2).image[0, :, 1]
    assert np.all(np.diff(v) >= -1e-6) and len(np.unique(v)) > 3000


def test_icc_16_bits_coherent_avec_littlecms_8_bits(tmp_path):
    a8 = np.random.default_rng(6).integers(0, 256, (H, W, 3)).astype(np.uint8)
    p = tmp_path / "a.png"
    Image.fromarray(a8).save(p, icc_profile=profil_adobe_rgb())
    lcms = ouvrir_source(p).image
    exact = convertir_srgb(a8 / np.float32(255), profil_adobe_rgb(), huit_bits=False)
    assert np.abs(lcms - exact).max() < 1.5 / 255


def test_table_3d_de_secours():
    """Profils sans matrice (tables) : table 3D de LittleCMS ; sRGB → sRGB doit rester l'identité."""
    from PIL import ImageCms

    from lissa.sources import _interpoler_3d, _table_3d

    s = ImageCms.createProfile("sRGB")
    lut = _table_3d(ImageCms.buildTransform(s, s, "RGB", "RGB"))
    x = np.random.default_rng(7).random((H, W, 3)).astype(np.float32)
    assert np.abs(_interpoler_3d(x, lut) - x).max() < 1 / 255


def test_icc_gris(tmp_path):
    g = np.arange(0, 256, 8, dtype=np.uint8)[None].repeat(4, 0)
    p = tmp_path / "gris.png"
    Image.fromarray(g, "L").save(p, icc_profile=profil_gris(1.8))
    s = ouvrir_source(p)
    assert s.infos["icc_converti_srgb"]
    assert np.abs(s.image[..., 1] - gris_vers_srgb(g / 255)).max() < 0.006


def test_icc_srgb_non_converti(tmp_path):
    from lissa.io import profil_srgb

    a = _rgb8()
    p = tmp_path / "s.png"
    Image.fromarray(a).save(p, icc_profile=profil_srgb())
    s = ouvrir_source(p)
    assert not s.infos["icc_converti_srgb"] and "sRGB" in s.infos["icc"]
    assert np.array_equal(s.image, a / np.float32(255))


# --- refus ------------------------------------------------------------------------

def test_cmyk_refuse(tmp_path):
    p = tmp_path / "c.jpg"
    Image.new("CMYK", (W, H), (0, 50, 100, 0)).save(p)
    with pytest.raises(ErreurSource, match="CMYK"):
        ouvrir_source(p)
    q = tmp_path / "c.tif"
    tifffile.imwrite(q, np.zeros((H, W, 4), np.uint8), photometric="separated")
    with pytest.raises(ErreurSource, match="CMYK"):
        ouvrir_source(q)


def test_tiff_multipage_refuse(tmp_path):
    p = tmp_path / "m.tif"
    with tifffile.TiffWriter(p) as t:
        t.write(_rgb8(), photometric="rgb")
        t.write(_rgb8(1), photometric="rgb")
    avant = _sha(p)
    with pytest.raises(ErreurSource, match="multipage"):
        ouvrir_source(p)
    assert _sha(p) == avant


def test_lire_source_renvoie_l_image(tmp_path):
    p = tmp_path / "a.png"
    Image.fromarray(_rgb8()).save(p)
    assert np.array_equal(lire_source(p), ouvrir_source(p).image)


# --- ppp --------------------------------------------------------------------------

def test_priorite_ppp(tmp_path):
    assert charger("x", tmp_path)[0].ppp_reel == Reglages().ppp_reel
    (tmp_path / "_defaut.yaml").write_text("ppp_reel: 400\n", encoding="utf-8")
    assert charger("x", tmp_path)[0].ppp_reel == 400  # lot
    assert charger("x", tmp_path, lot={"ppp_reel": 450})[0].ppp_reel == 450  # --ppp > _defaut
    (tmp_path / "x.yaml").write_text("ppp_reel: 500\n", encoding="utf-8")
    assert charger("x", tmp_path, lot={"ppp_reel": 450})[0].ppp_reel == 500  # planche > lot
    assert charger("y", tmp_path, lot={"ppp_reel": None})[0].ppp_reel == 400


def test_defaut_refuse_crop_et_ppp_invalide(tmp_path):
    (tmp_path / "_defaut.yaml").write_text("crop: [0, 0, 10, 10]\n", encoding="utf-8")
    with pytest.raises(ErreurReglages, match="par planche"):
        charger("x", tmp_path)
    (tmp_path / "_defaut.yaml").write_text("ppp_reel: 0\n", encoding="utf-8")
    with pytest.raises(ErreurReglages, match="ppp_reel"):
        charger("x", tmp_path)


def test_avertissement_ppp(tmp_path):
    assert avertissement_ppp(tmp_path / "a.png", 300, 325) is None  # 7,7 %
    assert "15 %" in avertissement_ppp(tmp_path / "a.png", 72, 325)
    assert avertissement_ppp(tmp_path / "a.jp2", 800, 325) is None  # JP2 BHL : connu faux
    assert avertissement_ppp(tmp_path / "a.tif", None, 325) is None


# --- collisions et commande master ----------------------------------------------------

def test_collisions(tmp_path):
    ps = [tmp_path / n for n in ("a_0259.jp2", "a_0259.jpg", "b.png")]
    assert collisions_sources(ps) == {"a_0259": ps[:2]}


def _source_planche(p, ppp=None, icc=None):
    """Petite planche : papier crème + figure + texte."""
    h, w = 420, 320
    img = np.empty((h, w, 3), np.float32)
    img[...] = (0.94, 0.87, 0.72)
    cv2.ellipse(img, (160, 180), (70, 100), 0, 0, 360, (0.25, 0.40, 0.15), -1)
    a8 = np.clip(np.rint(img * 255), 0, 255).astype(np.uint8)
    kw = {}
    if ppp:
        kw["dpi"] = (ppp, ppp)
    if icc:
        kw["icc_profile"] = icc
    Image.fromarray(a8).save(p, **kw)


def test_cli_collision_refusee(tmp_path):
    src = tmp_path / "src"
    src.mkdir()
    _source_planche(src / "p_0001.png")
    _source_planche(src / "p_0001.jpg")
    r = CliRunner().invoke(app, ["master", str(src), "-o", str(tmp_path / "m"), "--previews", str(tmp_path / "pv"),
                                 "--reglages", str(tmp_path / "rg")])
    assert r.exit_code != 0 and "même nom" in r.output
    assert not (tmp_path / "m").exists()


def test_cli_master_ppp_lot_infos_source(tmp_path):
    src, rg = tmp_path / "src", tmp_path / "rg"
    src.mkdir()
    rg.mkdir()
    _source_planche(src / "p_0001.png", ppp=72)
    _source_planche(src / "p_0002.png", ppp=600)
    (rg / "_defaut.yaml").write_text("ppp_reel: 600\n", encoding="utf-8")
    (rg / "p_0002.yaml").write_text("ppp_reel: 590\n", encoding="utf-8")
    args = ["master", str(src), "-o", str(tmp_path / "m"), "--previews", str(tmp_path / "pv"), "--reglages", str(rg)]
    r = CliRunner().invoke(app, [*args, "--ppp", "580"])
    assert r.exit_code == 0, r.output
    m1 = json.loads((tmp_path / "m" / "p_0001.json").read_text(encoding="utf-8"))
    m2 = json.loads((tmp_path / "m" / "p_0002.json").read_text(encoding="utf-8"))
    assert m1["ppp_reel"] == 580 and m2["ppp_reel"] == 590  # --ppp > _defaut ; NOM.yaml > --ppp
    assert m1["source_infos"]["format"] == "PNG" and m1["source_infos"]["ppp_declare"] == pytest.approx(72, abs=0.1)
    assert m1["reglages_lot"].endswith("_defaut.yaml")
    assert any("ppp déclaré" in a for a in m1["avertissements"])  # 72 vs 580
    assert not any("ppp déclaré" in a for a in m2["avertissements"])  # 600 vs 590


def test_cli_cmyk_erreur_claire(tmp_path):
    src = tmp_path / "src"
    src.mkdir()
    Image.new("CMYK", (64, 64)).save(src / "c_0001.jpg")
    _source_planche(src / "p_0001.png")
    r = CliRunner().invoke(app, ["master", str(src), "-o", str(tmp_path / "m"), "--previews", str(tmp_path / "pv"),
                                 "--reglages", str(tmp_path / "rg")])
    assert r.exit_code == 1 and "CMYK" in r.output
    assert (tmp_path / "m" / "p_0001.json").is_file()  # les autres planches sont traitées
