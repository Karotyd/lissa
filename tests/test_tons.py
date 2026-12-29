"""Correction de tons de l'export (étape 14b) : neutre par défaut, fond exact, tons moyens éclaircis,
point noir, encres pâles protégées (ΔE au fond ≥ 90 %)."""

import numpy as np
import pytest

from lissa.config import Reglages
from lissa.couleur import rgb_vers_hex
from lissa.fond import ECLAIRCIR_MAX, composer, corriger_tons, couleur_fond, courbe_tons, valider_tons
from lissa.io import Master
from lissa.reglages import ErreurReglages, charger

PAPIER = (0.93, 0.87, 0.71)
CREME = (1.0, 0.84, 0.66)
FONDS = ["blanc", "creme", "#F2E8D0"]
A_GAMMA_110 = 0.26  # intensité retenue pour la variante « éclaircie » (≈ γ 1,10)


def _master(h=64, w=80, graine=0):
    rng = np.random.default_rng(graine)
    rgb = rng.random((h, w, 3), dtype=np.float32)
    alpha = rng.random((h, w), dtype=np.float32)
    alpha[: h // 4] = 0.0
    alpha[-4:] = 1.0
    meta = {"nom": "test_0001", "papier": {"srgb": list(PAPIER), "hex": rgb_vers_hex(PAPIER),
                                           "creme": {"srgb": list(CREME)}}}
    return Master(rgb=rgb, alpha=alpha, meta=meta)


def _lab(rgb):
    """Lab D65 exact (numpy) : cv2 en float s'écarte de ~0,1 de L, trop pour mesurer de petits ΔE."""
    c = np.asarray(rgb, np.float64)
    lin = np.where(c <= 0.04045, c / 12.92, ((c + 0.055) / 1.055) ** 2.4)
    m = np.array([[0.4124564, 0.3575761, 0.1804375], [0.2126729, 0.7151522, 0.0721750],
                  [0.0193339, 0.1191920, 0.9503041]])
    xyz = lin @ m.T / np.array([0.95047, 1.0, 1.08883])
    e = 216 / 24389
    t = np.where(xyz > e, np.cbrt(xyz), (24389 / 27 * xyz + 16) / 116)
    return np.stack([116 * t[..., 1] - 16, 500 * (t[..., 0] - t[..., 1]), 200 * (t[..., 1] - t[..., 2])], -1)


def _delta_e(a, b):
    return np.sqrt(((a - b) ** 2).sum(-1))


def _f(fond, m):
    return np.asarray(couleur_fond(fond, m), np.float32)


# --- courbe -----------------------------------------------------------------------

def test_courbe_points_fixes_pente_un_et_croissante():
    x = np.linspace(0, 1, 10001, dtype=np.float32)
    for a in (0.1, A_GAMMA_110, ECLAIRCIR_MAX):
        g = courbe_tons(x, a)
        assert g[0] == 0.0 and g[-1] == 1.0
        assert np.all(np.diff(g) >= 0)
        assert np.all(g >= x - 1e-7)  # n'assombrit jamais
        pente = (g[-1] - g[-11]) / (x[-1] - x[-11])
        assert pente == pytest.approx(1.0, abs=2e-3)


def test_courbe_comparable_gamma_110_sur_les_tons_moyens():
    x = np.linspace(0.25, 0.75, 51)
    gain = courbe_tons(x, A_GAMMA_110) - x
    gamma = x ** (1 / 1.10) - x
    assert np.abs(gain - gamma).max() < 0.008
    assert gain[25] == pytest.approx(gamma[25], abs=1e-3)  # x = 0,5


def test_courbe_plus_clair_que_le_fond_inchange():
    x = np.array([1.0, 1.05, 1.3], np.float32)
    assert np.array_equal(courbe_tons(x, 0.5), x)


# --- corriger_tons ----------------------------------------------------------------

@pytest.mark.parametrize("fond", FONDS)
def test_neutre_renvoie_l_image_telle_quelle(fond):
    m = _master()
    img = composer(m, fond)
    assert corriger_tons(img, m, fond) is img
    assert corriger_tons(img, m, fond, 0.0, None) is img


@pytest.mark.parametrize("fond", FONDS + ["#000000"])
@pytest.mark.parametrize("tons", [(A_GAMMA_110, None), (0.0, 0.5), (ECLAIRCIR_MAX, 2.0)])
def test_fond_exact(fond, tons):
    m = _master()
    img = composer(m, fond)
    out = corriger_tons(img, m, fond, *tons)
    nul = m.alpha <= 0
    assert np.array_equal(out[nul], np.broadcast_to(_f(fond, m), out[nul].shape))
    assert out.min() >= 0.0 and out.max() <= 1.0 and out.dtype == np.float32
    assert np.array_equal(img, composer(m, fond))  # entrée non modifiée


@pytest.mark.parametrize("fond", FONDS)
def test_tons_moyens_eclaircis(fond):
    m = _master()
    img = composer(m, fond)
    out = corriger_tons(img, m, fond, A_GAMMA_110)
    x = img / _f(fond, m)
    moyens = (x > 0.3) & (x < 0.7)
    assert np.all(out[moyens] > img[moyens])
    assert np.all(out >= img - 1e-6)


def test_point_noir_au_percentile():
    m = _master(256, 256)
    m.rgb[...] = m.rgb[..., :1]  # encres grises : l'écrêtage au noir touche les 3 canaux ensemble
    img = composer(m, "blanc")
    out = corriger_tons(img, m, "blanc", point_noir=1.0)
    encre = m.alpha > 0.5
    lum = out @ np.array([0.2126, 0.7152, 0.0722], np.float32)
    noirs = (lum[encre] <= 0.5 / 255).mean()
    assert 0.005 < noirs <= 0.012  # ≈ 1 % des encres au noir, pas davantage
    assert out[encre].mean() < img[encre].mean()


@pytest.mark.parametrize("fond", FONDS)
@pytest.mark.parametrize("tons", [(A_GAMMA_110, None), (ECLAIRCIR_MAX, None), (A_GAMMA_110, 0.5), (0.0, 0.5)])
def test_encres_pales_gardent_90_pourcent_de_leur_ecart_au_fond(fond, tons):
    """Lavis pâles (rapport au fond ≥ 0,75 sur chaque canal) de teintes variées."""
    m = _master(128, 128)
    rng = np.random.default_rng(3)
    f = _f(fond, m)
    pale = rng.uniform(0.75, 0.99, (128, 64, 3)).astype(np.float32)
    # Encre opaque de la couleur visée (gain crème compris) : composition = fond · x.
    from lissa.fond import gain_creme

    g = gain_creme(m) if fond == "creme" else np.ones(3, np.float32)
    m.rgb[:, :64] = np.clip(pale * f / g, 0, 1)
    m.alpha[:, :64] = 1.0
    img = composer(m, fond)
    out = corriger_tons(img, m, fond, *tons)
    lab_f = _lab(f)
    avant = _delta_e(_lab(img[:, :64]), lab_f)
    apres = _delta_e(_lab(out[:, :64]), lab_f)
    ok = avant > 0.5
    assert (apres[ok] / avant[ok]).min() >= 0.90


# --- réglages ---------------------------------------------------------------------

def test_neutre_par_defaut():
    r = Reglages()
    assert r.tons_eclaircir == 0.0 and r.point_noir is None


@pytest.mark.parametrize("tons", [(-0.1, None), (0.45, None), (0.2, -1.0), (0.2, 50.0)])
def test_valeurs_invalides_refusees(tons):
    with pytest.raises(ValueError):
        valider_tons(*tons)


def test_reglages_nom_yaml_et_surcharge(tmp_path):
    (tmp_path / "test_0001.yaml").write_text("tons_eclaircir: 0.2\npoint_noir: 0.5\n", encoding="utf-8")
    r, _ = charger("test_0001", tmp_path)
    assert (r.tons_eclaircir, r.point_noir) == (0.2, 0.5)
    r, _ = charger("test_0001", tmp_path, {"tons_eclaircir": 0.3, "point_noir": None})
    assert (r.tons_eclaircir, r.point_noir) == (0.3, 0.5)
    (tmp_path / "test_0001.yaml").write_text("tons_eclaircir: 0.9\n", encoding="utf-8")
    with pytest.raises(ErreurReglages):
        charger("test_0001", tmp_path)
