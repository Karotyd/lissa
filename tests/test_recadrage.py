"""Recadrage : planche synthétique tournée sur fond noir, scans déjà recadrés, surcharges."""

import cv2
import numpy as np
import pytest

from lissa.config import Reglages
from lissa.etapes.recadrage import normaliser_angle, recadrer

PAPIER = np.array([0.93, 0.87, 0.71], np.float32)


def _page_tournee(angle: float, H=1200, W=1000, ph=900, pw=700):
    """Page crème (avec une bande d'encre horizontale) tournée de `angle`° (convention cv2) sur fond noir."""
    img = np.zeros((H, W, 3), np.float32) + 0.04
    y0, x0 = (H - ph) // 2, (W - pw) // 2
    img[y0 : y0 + ph, x0 : x0 + pw] = PAPIER
    img[y0 + 400 : y0 + 410, x0 + 100 : x0 + pw - 100] = 0.2  # trait horizontal
    M = cv2.getRotationMatrix2D((W / 2, H / 2), angle, 1.0)
    return cv2.warpAffine(img, M, (W, H), flags=cv2.INTER_LINEAR, borderValue=(0.04, 0.04, 0.04)), (pw, ph)


def _angle_trait(img):
    """Angle (degrés) du trait sombre horizontal, mesuré par moindres carrés."""
    gris = img.mean(axis=2)
    ys, xs = np.nonzero((gris > 0.1) & (gris < 0.4))
    return np.degrees(np.arctan(np.polyfit(xs, ys, 1)[0]))


@pytest.mark.parametrize("angle", [-3.0, -1.0, 1.0, 3.0])
def test_page_tournee_redressee_et_recadree(angle):
    img, (pw, ph) = _page_tournee(angle)
    out, g = recadrer(img, Reglages())
    assert g.bord_detecte and not g.manuel
    assert g.rotation == pytest.approx(-angle, abs=0.2)  # sens : on annule la rotation
    assert abs(_angle_trait(out)) < 0.15
    # Plus de fond noir : tout le résultat est de la page.
    assert out.mean(axis=2).min() > 0.15
    m = Reglages().mm_vers_px(Reglages().marge_interieure_mm)
    assert out.shape[1] == pytest.approx(pw - 2 * m, abs=6)
    assert out.shape[0] == pytest.approx(ph - 2 * m, abs=6)


def test_petit_angle_non_redresse():
    img, _ = _page_tournee(0.05)
    out, g = recadrer(img, Reglages())
    assert g.bord_detecte and g.rotation == 0.0
    assert out.mean(axis=2).min() > 0.15


def test_scan_deja_recadre_inchange():
    rng = np.random.default_rng(0)
    img = PAPIER + rng.normal(0, 0.01, (600, 500, 3)).astype(np.float32)
    img[200:260, 100:400] = 0.05  # grande encre noire, pas au bord
    out, g = recadrer(img, Reglages())
    assert not g.bord_detecte and g.rotation == 0.0 and g.crop is None
    assert np.array_equal(out, img)


def test_recadrage_auto_desactive():
    img, _ = _page_tournee(3.0)
    out, g = recadrer(img, Reglages(recadrage_auto=False))
    assert not g.bord_detecte and np.array_equal(out, img)


def test_surcharge_crop_et_rotation():
    img, _ = _page_tournee(2.0)
    out, g = recadrer(img, Reglages(crop=[10, 20, 300, 400], rotation=-2.0))
    assert g.manuel and g.rotation == -2.0 and g.crop == [10, 20, 300, 400]
    assert out.shape[:2] == (400, 300)


def test_surcharge_rotation_seule():
    img, _ = _page_tournee(2.0)
    out, g = recadrer(img, Reglages(rotation=-2.0))
    assert g.manuel and g.crop is None and out.shape == img.shape


def test_surcharge_crop_hors_image_refuse():
    img, _ = _page_tournee(0.0)
    with pytest.raises(ValueError):
        recadrer(img, Reglages(crop=[900, 0, 300, 100]))


@pytest.mark.parametrize("ang_cv, attendu", [(88.0, -2.0), (2.0, 2.0), (90.0, 0.0), (-46.0, 44.0)])
def test_normaliser_angle(ang_cv, attendu):
    ang, w, h = normaliser_angle(((0, 0), (10, 20), ang_cv))
    assert ang == pytest.approx(attendu)
    assert -45 < ang <= 45


def test_surcharges_yaml_appliquees(tmp_path):
    from lissa.reglages import ErreurReglages, charger

    (tmp_path / "planche_0001.yaml").write_text("crop: [10, 20, 300, 400]\nrotation: -2.0\n", encoding="utf-8")
    r, chemin = charger("planche_0001", tmp_path)
    assert chemin == tmp_path / "planche_0001.yaml"
    img, _ = _page_tournee(2.0)
    out, g = recadrer(img, r)
    assert g.manuel and g.rotation == -2.0 and out.shape[:2] == (400, 300)

    (tmp_path / "planche_0002.yaml").write_text("crop: [1, 2, 3]\n", encoding="utf-8")
    with pytest.raises(ErreurReglages):
        charger("planche_0002", tmp_path)
    (tmp_path / "planche_0003.yaml").write_text("rotaton: 1\n", encoding="utf-8")
    with pytest.raises(ErreurReglages):
        charger("planche_0003", tmp_path)


def test_exemple_yaml_valide():
    from pathlib import Path

    from lissa.reglages import charger

    dossier = Path(__file__).resolve().parent.parent / "reglages"
    r, chemin = charger("exemple", dossier)
    assert chemin is not None and r.ppp_reel > 0
