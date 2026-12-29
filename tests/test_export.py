"""rendre_page() : dimensions, marges au fond exact, fond exact loin de l'encre, encre conservée."""

import numpy as np
import pytest

from lissa.config import Reglages
from lissa.couleur import rgb_vers_hex, vers_u8
from lissa.export import redimensionner, rendre_page
from lissa.fond import composer, couleur_fond
from lissa.io import Master
from lissa.mise_en_page import mettre_en_page

R = Reglages()
PAPIER = (0.93, 0.87, 0.71)  # non représentable exactement en 8 bits
CREME = (1.0, 0.84, 0.66)  # crème distincte du papier : gain ≠ 1
ENCRE = (0.20, 0.30, 0.10)
FONDS = ["blanc", "creme", "#F2E8D0"]


def _master(w, h, graine=0):
    """Papier transparent ; encre opaque au centre (w/2 × h/2) bordée d'un lavis à alpha aléatoire."""
    rng = np.random.default_rng(graine)
    rgb = np.empty((h, w, 3), np.float32)
    rgb[...] = ENCRE
    alpha = np.zeros((h, w), np.float32)
    y0, y1, x0, x1 = h // 4, 3 * h // 4, w // 4, 3 * w // 4
    alpha[y0:y1, x0:x1] = rng.random((y1 - y0, x1 - x0), dtype=np.float32) * 0.6
    alpha[y0 + h // 16 : y1 - h // 16, x0 + w // 16 : x1 - w // 16] = 1.0
    meta = {
        "nom": "test_0001",
        "ppp_reel": 325.0,
        "papier": {"srgb": list(PAPIER), "hex": rgb_vers_hex(PAPIER), "creme": {"srgb": list(CREME)}},
    }
    return Master(rgb=rgb, alpha=alpha, meta=meta)


# Petit master (agrandi, Lanczos) et grand master (réduit, INTER_AREA) en A5.
TAILLES = [(300, 400), (1500, 2000)]


def _f8(fond, m):
    return vers_u8(np.asarray(couleur_fond(fond, m), np.float32)[None, None])[0, 0]


@pytest.mark.parametrize("fmt", ["A5", "A4", "A3"])
@pytest.mark.parametrize("taille", TAILLES)
def test_dimensions_exactes(fmt, taille):
    m = _master(*taille)
    p = rendre_page(m, fmt, "blanc", R)
    mp = mettre_en_page(*taille, fmt, R, ppp_reel=325.0)
    pw, ph = mp.page_px
    assert p.image.shape == (ph, pw, 3) and p.image.dtype == np.uint8
    assert p.mise_en_page == mp


def test_paysage():
    p = rendre_page(_master(400, 300), "A4", "blanc", R)
    assert p.image.shape == (2480, 3508, 3)


@pytest.mark.parametrize("fond", FONDS)
@pytest.mark.parametrize("taille", TAILLES)
def test_marges_au_fond_exact(fond, taille):
    m = _master(*taille)
    p = rendre_page(m, "A5", fond, R)
    f8 = _f8(fond, m)
    assert p.fond_u8 == tuple(int(v) for v in f8)
    x, y = p.mise_en_page.position_px
    iw, ih = p.mise_en_page.image_px
    hors = np.ones(p.image.shape[:2], bool)
    hors[y : y + ih, x : x + iw] = False
    assert np.all(p.image[hors] == f8)


@pytest.mark.parametrize("fond", FONDS)
@pytest.mark.parametrize("taille", TAILLES)
def test_fond_exact_loin_de_l_encre(fond, taille):
    m = _master(*taille)
    p = rendre_page(m, "A5", fond, R)
    f8 = _f8(fond, m)
    x, y = p.mise_en_page.position_px
    iw, ih = p.mise_en_page.image_px
    planche = p.image[y : y + ih, x : x + iw]
    # Pixels de la page au-delà du rayon du filtre autour de l'encre, qui occupe le rectangle
    # central [1/4, 3/4] de la planche. Lanczos4 : 4 px natifs, soit 4 × agrandissement px de
    # page ; INTER_AREA : 1 px natif. Marge : 5 px natifs + 2 px de page.
    d = 5 * max(1.0, p.mise_en_page.agrandissement) + 2
    yy, xx = np.mgrid[0:ih, 0:iw]
    loin = (xx < iw / 4 - d) | (xx > 3 * iw / 4 + d) | (yy < ih / 4 - d) | (yy > 3 * ih / 4 + d)
    assert loin.mean() > 0.5
    assert np.all(planche[loin] == f8)


@pytest.mark.parametrize("fond", FONDS)
@pytest.mark.parametrize("taille", TAILLES)
def test_encre_conservee(fond, taille):
    m = _master(*taille)
    p = rendre_page(m, "A4", fond, R)
    attendu = vers_u8(composer(m, fond))[taille[1] // 2, taille[0] // 2].astype(int)
    x, y = p.mise_en_page.position_px
    iw, ih = p.mise_en_page.image_px
    # Cœur de l'encre opaque (zone uniforme) : la couleur composée, à l'arrondi près.
    coeur = p.image[y + ih // 2 - 10 : y + ih // 2 + 10, x + iw // 2 - 10 : x + iw // 2 + 10].astype(int)
    assert np.abs(coeur - attendu).max() <= 1
    # En crème, l'encre subit le gain crème / papier comme dans composer.
    if fond == "creme":
        assert not np.array_equal(attendu, vers_u8(np.asarray(ENCRE, np.float32)[None, None])[0, 0])


def test_master_inchange():
    m = _master(300, 400)
    rgb, alpha = m.rgb.copy(), m.alpha.copy()
    rendre_page(m, "A4", "creme", R)
    assert np.array_equal(m.rgb, rgb) and np.array_equal(m.alpha, alpha)


def test_ppp_reel_du_master():
    m = _master(1500, 2000)
    m.meta["ppp_reel"] = 600.0
    p = rendre_page(m, "A4", "blanc", R)
    assert p.mise_en_page.echelle == pytest.approx(p.mise_en_page.agrandissement * 600 / 300)


def test_redimensionner_ecrete_lanczos():
    # Bord net noir / blanc agrandi : Lanczos déborde, l'écrêtage le ramène dans [0, 1].
    img = np.ones((20, 20, 3), np.float32)
    img[:, :10] = 0.0
    out = redimensionner(img, 73, 73)
    assert out.shape == (73, 73, 3)
    assert out.min() >= 0.0 and out.max() <= 1.0
    # Même taille : image renvoyée telle quelle.
    assert redimensionner(img, 20, 20) is img


# --- Étape 13 : fichiers PDF / TIFF et commande `lissa export` --------------------

import hashlib  # noqa: E402
import io as _io  # noqa: E402
import json  # noqa: E402

import pikepdf  # noqa: E402
import tifffile  # noqa: E402
from typer.testing import CliRunner  # noqa: E402

from lissa.cli import app  # noqa: E402
from lissa.export import chemin_export, ecrire_pdf, ecrire_tiff, pdf_octets  # noqa: E402
from lissa.io import ecrire_master, profil_srgb  # noqa: E402

A4_PT = (595.28, 841.89)


def _image_pdf(chemin_ou_octets):
    src = _io.BytesIO(chemin_ou_octets) if isinstance(chemin_ou_octets, bytes) else chemin_ou_octets
    pdf = pikepdf.open(src)
    assert len(pdf.pages) == 1
    pg = pdf.pages[0]
    (img,) = list(pg.get_images().values()) if hasattr(pg, "get_images") else list(pg.images.values())
    return pdf, pg, img


def test_pdf_format_exact_sans_perte_icc():
    p = rendre_page(_master(300, 400), "A4", "creme", R)
    pdf, pg, img = _image_pdf(pdf_octets(p, R.export_ppp))
    box = [float(v) for v in pg.MediaBox]
    assert box[:2] == [0, 0] and box[2:] == pytest.approx(A4_PT, abs=0.01)
    assert str(img.Filter) == "/FlateDecode"  # pas de JPEG
    cs = img.ColorSpace
    assert str(cs[0]) == "/ICCBased" and int(cs[1].N) == 3
    assert cs[1].read_bytes() == profil_srgb()
    pix = np.asarray(pikepdf.PdfImage(img).as_pil_image())
    assert np.array_equal(pix, p.image)


def test_pdf_paysage_a3():
    p = rendre_page(_master(400, 300), "A3", "blanc", R)
    pdf, pg, _ = _image_pdf(pdf_octets(p, R.export_ppp))
    box = [float(v) for v in pg.MediaBox]
    assert box[2:] == pytest.approx((1190.55, 841.89), abs=0.01)


def test_tiff_tags(tmp_path):
    p = rendre_page(_master(300, 400), "A5", "#F2E8D0", R)
    c = ecrire_tiff(tmp_path / "A5" / "x.tif", p, R.export_ppp)
    assert not list(tmp_path.rglob("*.tmp"))
    with tifffile.TiffFile(c) as t:
        pg = t.pages[0]
        assert pg.dtype == np.uint8 and pg.shape == p.image.shape and pg.photometric == 2  # RGB
        assert pg.compression == 8  # deflate
        assert pg.tags[34675].value == profil_srgb()
        assert pg.tags["XResolution"].value == (300, 1) and pg.tags["ResolutionUnit"].value == 2
        assert np.array_equal(pg.asarray(), p.image)


def test_chemin_export():
    from pathlib import Path

    assert chemin_export(Path("exports"), "N_0001", "A4", "blanc", "pdf") == Path("exports/A4/N_0001_A4_blanc.pdf")
    assert chemin_export(Path("e"), "N", "A3", "#F2E8D0", "tif").name == "N_A3_F2E8D0.tif"


def _masters(tmp_path):
    d = tmp_path / "masters"
    ecrire_master(d, _master(300, 400))
    return d


def _empreintes(d):
    return {p.name: hashlib.sha256(p.read_bytes()).hexdigest() for p in sorted(d.iterdir())}


def _export(*args):
    return CliRunner().invoke(app, ["export", *map(str, args)])


def test_cli_export_bout_en_bout(tmp_path):
    d = _masters(tmp_path)
    avant = _empreintes(d)
    out = tmp_path / "exports"
    r = _export(d, "--formats", "a5,a4", "--fond", "blanc,creme", "-o", out)
    assert r.exit_code == 0, r.output
    attendus = {f"{f}/test_0001_{f}_{fd}.{t}" for f in ("A5", "A4") for fd in ("blanc", "creme") for t in ("pdf", "tif")}
    trouves = {p.relative_to(out).as_posix() for p in out.rglob("*") if p.suffix in (".pdf", ".tif")}
    assert trouves == attendus
    assert not list(out.rglob("*.tmp"))
    pdf, pg, _ = _image_pdf(out / "A4" / "test_0001_A4_creme.pdf")
    assert [float(v) for v in pg.MediaBox][2:] == pytest.approx(A4_PT, abs=0.01)
    rap = json.loads((out / "rapport.json").read_text(encoding="utf-8"))
    e = rap["test_0001"]
    assert set(e["pages"]) == {"A5_blanc", "A5_creme", "A4_blanc", "A4_creme"}
    assert e["pages"]["A4_blanc"]["mise_en_page"]["format"] == "A4"
    assert any("agrandissement" in a for a in e["avertissements"])  # 300 px natifs : très agrandi
    assert "agrandissement" in r.output
    assert _empreintes(d) == avant  # aucune écriture dans les masters


def test_cli_ignore_sans_force(tmp_path):
    d = _masters(tmp_path)
    out = tmp_path / "exports"
    assert _export(d, "--pdf", "-o", out).exit_code == 0
    pdf = out / "A4" / "test_0001_A4_blanc.pdf"
    pdf.write_bytes(b"ancien")
    r = _export(d, "--pdf", "-o", out)
    assert r.exit_code == 0 and "ignore" in r.output and pdf.read_bytes() == b"ancien"
    assert not (out / "A4" / "test_0001_A4_blanc.tif").exists()  # --pdf seul
    r = _export(d, "--pdf", "-o", out, "--force")
    assert r.exit_code == 0 and pdf.read_bytes().startswith(b"%PDF")


def test_cli_complete_les_manquants(tmp_path):
    d = _masters(tmp_path)
    out = tmp_path / "exports"
    assert _export(d, "--pdf", "-o", out).exit_code == 0
    pdf = out / "A4" / "test_0001_A4_blanc.pdf"
    pdf.write_bytes(b"ancien")
    assert _export(d, "-o", out).exit_code == 0  # PDF + TIFF : le TIFF manque
    assert pdf.read_bytes() == b"ancien" and (out / "A4" / "test_0001_A4_blanc.tif").is_file()


@pytest.mark.parametrize("opts", [["--fond", "rouge"], ["--formats", "a2"]])
def test_cli_parametres_invalides(tmp_path, opts):
    d = _masters(tmp_path)
    r = _export(d, *opts, "-o", tmp_path / "exports")
    assert r.exit_code != 0
    assert not (tmp_path / "exports").exists()


def test_cli_sortie_dans_masters_refusee(tmp_path):
    d = _masters(tmp_path)
    avant = _empreintes(d)
    r = _export(d, "-o", d / "exports")
    assert r.exit_code != 0 and _empreintes(d) == avant


def test_cli_marge(tmp_path):
    d = _masters(tmp_path)
    out = tmp_path / "exports"
    assert _export(d, "--tiff", "--marge", "0.2", "-o", out).exit_code == 0
    rap = json.loads((out / "rapport.json").read_text(encoding="utf-8"))
    assert rap["test_0001"]["marge"] == 0.2
    assert rap["test_0001"]["pages"]["A4_blanc"]["mise_en_page"]["marges_px"]["gauche"] >= round(0.2 * 2480)


# --- Tons (étape 14b) ----------------------------------------------------------------

def _page_sans_tons(m, fmt, fond, r):
    """Chemin d'avant l'étape 14b : composer → redimensionner → collage, sans correction."""
    h, w = m.alpha.shape
    mp = mettre_en_page(w, h, fmt, r, ppp_reel=m.meta.get("ppp_reel"))
    page = np.empty((*mp.page_px[::-1], 3), np.uint8)
    page[...] = _f8(fond, m)
    x, y = mp.position_px
    iw, ih = mp.image_px
    page[y : y + ih, x : x + iw] = vers_u8(redimensionner(composer(m, fond), iw, ih))
    return page


@pytest.mark.parametrize("fond", FONDS)
def test_tons_neutres_identiques_a_l_export_d_avant(fond):
    m = _master(*TAILLES[1])
    page = rendre_page(m, "A5", fond, R)
    assert page.tons == {"eclaircir": 0.0, "point_noir": None}
    assert np.array_equal(page.image, _page_sans_tons(m, "A5", fond, R))


@pytest.mark.parametrize("fond", FONDS)
def test_tons_fond_et_marges_exacts(fond):
    from dataclasses import replace

    m = _master(*TAILLES[1])
    r = replace(R, tons_eclaircir=0.26, point_noir=0.5)
    page = rendre_page(m, "A5", fond, r)
    neutre = rendre_page(m, "A5", fond, R)
    f8 = _f8(fond, m)
    assert page.tons == {"eclaircir": 0.26, "point_noir": 0.5}
    # Marges et papier loin de l'encre (rectangle central [1/4, 3/4], réduction INTER_AREA) :
    # fond exact. Près de l'encre, un lavis arrondi à 255 en neutre peut s'en écarter : normal.
    x, y = page.mise_en_page.position_px
    iw, ih = page.mise_en_page.image_px
    yy, xx = np.mgrid[0 : page.image.shape[0], 0 : page.image.shape[1]]
    d = 7
    loin = ((xx < x + iw / 4 - d) | (xx > x + 3 * iw / 4 + d) | (yy < y + ih / 4 - d) | (yy > y + 3 * ih / 4 + d))
    assert loin.mean() > 0.5 and np.all(page.image[loin] == f8)
    assert not np.array_equal(page.image, neutre.image)


def test_cli_tons_rapport_et_tons_differents_signales(tmp_path):
    d = _masters(tmp_path)
    out = tmp_path / "exports"
    assert _export(d, "--tiff", "-o", out).exit_code == 0
    rap = json.loads((out / "rapport.json").read_text(encoding="utf-8"))
    assert rap["test_0001"]["pages"]["A4_blanc"]["tons"] == {"eclaircir": 0.0, "point_noir": None}
    tif = out / "A4" / "test_0001_A4_blanc.tif"
    avant = tif.read_bytes()

    r = _export(d, "--tiff", "--eclaircir", "0.26", "--point-noir", "0.5", "-o", out)
    assert r.exit_code == 0 and "autres tons" in r.output and tif.read_bytes() == avant

    r = _export(d, "--tiff", "--eclaircir", "0.26", "--point-noir", "0.5", "-o", out, "--force")
    assert r.exit_code == 0 and tif.read_bytes() != avant
    rap = json.loads((out / "rapport.json").read_text(encoding="utf-8"))
    assert rap["test_0001"]["pages"]["A4_blanc"]["tons"] == {"eclaircir": 0.26, "point_noir": 0.5}
    r = _export(d, "--tiff", "--eclaircir", "0.26", "--point-noir", "0.5", "-o", out)
    assert r.exit_code == 0 and "autres tons" not in r.output  # mêmes tons : simplement ignoré


@pytest.mark.parametrize("opts", [["--eclaircir", "0.5"], ["--point-noir", "60"]])
def test_cli_tons_invalides(tmp_path, opts):
    d = _masters(tmp_path)
    r = _export(d, *opts, "-o", tmp_path / "exports")
    assert r.exit_code != 0
    assert not list((tmp_path / "exports").rglob("*.tif"))
