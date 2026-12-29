"""Circuit « master retouché dans GIMP » : un master réenregistré par GIMP (TIFF 16 bits RGBA)
est relu par `lire_master` et exporté comme l'original (fond exact, même échelle).

Les fichiers « façon GIMP » sont simulés avec tifffile (vignette 8 bits en 2e page, pas de
description, alpha non associé ou associé). Le test réel lance GIMP 3 en mode batch s'il est installé.
"""

import json
import shutil
import subprocess
from pathlib import Path

import numpy as np
import pytest
import tifffile

from lissa.config import Reglages
from lissa.couleur import rgb_vers_hex, vers_u16
from lissa.export import rendre_page
from lissa.gimp import trouver_gimp
from lissa.io import Master, ecrire_master, lire_master, profil_srgb

R = Reglages()
PAPIER = (0.93, 0.87, 0.71)
CREME = (1.0, 0.84, 0.66)
GOMME = (slice(40, 90), slice(60, 160))  # zone effacée (lignes, colonnes)


def _master(w=240, h=320, graine=0) -> Master:
    rng = np.random.default_rng(graine)
    rgb = rng.random((h, w, 3), dtype=np.float32) * 0.5
    alpha = np.zeros((h, w), np.float32)
    alpha[h // 8 : 7 * h // 8, w // 8 : 7 * w // 8] = rng.random((3 * h // 4, 3 * w // 4), dtype=np.float32)
    alpha[h // 4 : 3 * h // 4, w // 4 : 3 * w // 4] = 1.0
    meta = {
        "nom": "essai_0001",
        "ppp_reel": 325.0,
        "dimensions": [w, h],
        "papier": {"srgb": list(PAPIER), "hex": rgb_vers_hex(PAPIER), "creme": {"srgb": list(CREME)}},
    }
    return Master(rgb=rgb, alpha=alpha, meta=meta)


def _ecrire_facon_gimp(tif: Path, m: Master, associe: bool = False, compression=None) -> None:
    rgb = m.rgb * m.alpha[..., None] if associe else m.rgb
    rgba = vers_u16(np.concatenate([rgb, m.alpha[..., None]], axis=2))
    with tifffile.TiffWriter(tif) as t:
        t.write(
            rgba, photometric="rgb", extrasamples=["assocalpha" if associe else "unassalpha"],
            compression=compression, iccprofile=profil_srgb(), resolution=(325, 325),
            resolutionunit="INCH", software="GIMP 3.2.4", metadata=None,
        )
        t.write(np.zeros((96, 72, 3), np.uint8), photometric="rgb", metadata=None)  # vignette


def _retoucher(dossier: Path, m: Master, **kw) -> tuple[Master, Master]:
    """Master écrit par lissa (relu : `avant`), « retouché » (gomme : alpha = 0), puis réenregistré façon GIMP."""
    tif, js = ecrire_master(dossier, m)
    avant = lire_master(tif)
    alpha = avant.alpha.copy()
    alpha[GOMME] = 0.0
    _ecrire_facon_gimp(tif, Master(rgb=avant.rgb, alpha=alpha, meta=m.meta), **kw)
    return avant, lire_master(dossier, m.nom)


def _verifier_export(orig: Master, relu: Master, tol_page: int) -> None:
    for fond in ("blanc", "creme"):
        po, pr = rendre_page(orig, "A4", fond, R), rendre_page(relu, "A4", fond, R)
        assert pr.mise_en_page == po.mise_en_page  # même échelle (ppp_reel de NOM.json)
        # Fond exact dans la zone gommée (rendu à la résolution du master, avant mise en page).
        aplat = rendre_page(Master(relu.rgb[GOMME], relu.alpha[GOMME], relu.meta), "A4", fond, R)
        x, y = aplat.mise_en_page.position_px
        iw, ih = aplat.mise_en_page.image_px
        assert (aplat.image[y : y + ih, x : x + iw] == pr.fond_u8).all()
        # Hors zone gommée, la page est celle de l'original (à l'arrondi près).
        hors = orig.alpha.copy()
        hors[GOMME] = 0.0
        pg = rendre_page(Master(orig.rgb, hors, orig.meta), "A4", fond, R)
        assert np.abs(pr.image.astype(int) - pg.image.astype(int)).max() <= tol_page


def test_gimp_alpha_non_associe(tmp_path):
    avant, r = _retoucher(tmp_path, _master())
    assert r.alpha.shape == avant.alpha.shape and r.meta["ppp_reel"] == 325.0
    hors = np.ones(avant.alpha.shape, bool)
    hors[GOMME] = False
    np.testing.assert_array_equal(r.alpha[hors], avant.alpha[hors])
    np.testing.assert_array_equal(r.rgb, avant.rgb)
    assert (r.alpha[GOMME] == 0).all()
    _verifier_export(avant, r, tol_page=0)


def test_gimp_alpha_associe_deflate(tmp_path):
    """« Enregistrer les valeurs de couleur des pixels transparents » décoché : alpha prémultiplié."""
    avant, r = _retoucher(tmp_path, _master(), associe=True, compression="zlib")
    visible = avant.alpha > 0.05
    visible[GOMME] = False
    assert np.abs(r.rgb - avant.rgb)[visible].max() < 2e-3
    _verifier_export(avant, r, tol_page=1)


def test_compression_illisible_message_clair(tmp_path, monkeypatch):
    m = _master()
    tif, _ = ecrire_master(tmp_path, m)

    def refuse(self, *a, **k):
        raise ValueError("<COMPRESSION.LZW: 5> requires the 'imagecodecs' package")

    monkeypatch.setattr(tifffile.TiffPage, "asarray", refuse)
    with pytest.raises(ValueError, match="sans compression ou en Deflate"):
        lire_master(tif)


# --- GIMP réel (ignoré s'il n'est pas installé) -----------------------------------

def _gimp_console() -> Path | None:
    return trouver_gimp(console=True)  # LISSA_GIMP_CONSOLE, PATH, C:\Program Files\GIMP 3\bin


SCRIPT_GIMP = """
import gi
gi.require_version('Gimp', '3.0')
from gi.repository import Gimp, Gio
img = Gimp.file_load(Gimp.RunMode.NONINTERACTIVE, Gio.File.new_for_path({src!r}))
img.select_rectangle(Gimp.ChannelOps.REPLACE, {x}, {y}, {w}, {h})
img.get_layers()[0].edit_clear()
Gimp.Selection.none(img)
p = Gimp.get_pdb().lookup_procedure('file-tiff-export')
c = p.create_config()
c.set_property('run-mode', Gimp.RunMode.NONINTERACTIVE)
c.set_property('image', img)
c.set_property('file', Gio.File.new_for_path({dst!r}))
c.set_property('compression', 'adobe_deflate')
c.set_property('save-transparent-pixels', True)
c.set_property('include-color-profile', True)
p.run(c)
"""


@pytest.mark.skipif(_gimp_console() is None, reason="GIMP 3 non installé")
def test_gimp_reel(tmp_path):
    m = _master()
    src, js = ecrire_master(tmp_path / "masters", m)
    dst = tmp_path / "retouche" / src.name
    dst.parent.mkdir()
    shutil.copy(js, dst.with_suffix(".json"))
    script = tmp_path / "gimp.py"
    script.write_text(SCRIPT_GIMP.format(
        src=src.as_posix(), dst=dst.as_posix(), x=GOMME[1].start, y=GOMME[0].start,
        w=GOMME[1].stop - GOMME[1].start, h=GOMME[0].stop - GOMME[0].start,
    ), encoding="utf-8")
    subprocess.run(
        [str(_gimp_console()), "-i", "--batch-interpreter", "python-fu-eval",
         "-b", f"exec(open({script.as_posix()!r}).read())", "--quit"],
        check=True, timeout=300, capture_output=True,
    )
    assert json.loads(dst.with_suffix(".json").read_text(encoding="utf-8"))["ppp_reel"] == 325.0
    with tifffile.TiffFile(dst) as t:
        assert t.pages[0].dtype == np.uint16 and t.pages[0].shape == (320, 240, 4)
    r = lire_master(dst)
    assert (r.alpha[GOMME] == 0).all()
    _verifier_export(lire_master(src), r, tol_page=0)
