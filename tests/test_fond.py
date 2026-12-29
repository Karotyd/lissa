"""composer() : fond exact là où alpha = 0, parsing des fonds, point noir."""

import numpy as np
import pytest

from lissa.couleur import hex_vers_rgb, rgb_vers_hex, vers_u8, vers_u16
from lissa.fond import composer, couleur_fond, valider_fond
from lissa.io import Master

PAPIER = (0.93, 0.87, 0.71)  # crème non représentable exactement en 8 bits


def _master(h=32, w=40, graine=0):
    rng = np.random.default_rng(graine)
    rgb = rng.random((h, w, 3), dtype=np.float32)
    alpha = rng.random((h, w), dtype=np.float32)
    alpha[: h // 2] = 0.0  # moitié haute transparente
    alpha[-2:] = 1.0
    meta = {"nom": "test_0001", "papier": {"srgb": list(PAPIER), "hex": rgb_vers_hex(PAPIER)}}
    return Master(rgb=rgb, alpha=alpha, meta=meta)


@pytest.mark.parametrize("fond", ["blanc", "creme", "#F2E8D0", "#000000"])
def test_alpha_nul_donne_fond_exact_8_et_16_bits(fond):
    m = _master()
    out = composer(m, fond)
    f = np.asarray(couleur_fond(fond, m), np.float32)
    nul = m.alpha <= 0
    assert out.dtype == np.float32 and out.shape == m.rgb.shape
    assert np.array_equal(out[nul], np.broadcast_to(f, out[nul].shape))
    f8 = vers_u8(f[None, None])[0, 0]
    f16 = vers_u16(f[None, None])[0, 0]
    assert np.all(vers_u8(out)[nul] == f8)
    assert np.all(vers_u16(out)[nul] == f16)
    # 8 et 16 bits cohérents : la valeur 16 bits du fond est exactement 257 × la valeur 8 bits.
    assert np.array_equal(f16.astype(np.int64), f8.astype(np.int64) * 257)


def test_blanc_est_255():
    m = _master()
    out = vers_u8(composer(m, "blanc"))
    assert np.all(out[m.alpha <= 0] == 255)


def test_creme_vaut_couleur_papier_arrondie_8_bits():
    m = _master()
    f = couleur_fond("creme", m)
    assert rgb_vers_hex(f) == rgb_vers_hex(PAPIER)
    assert np.allclose(f, PAPIER, atol=0.5 / 255 + 1e-6)


def test_alpha_un_donne_couleur_encre():
    m = _master()
    out = composer(m, "blanc")
    plein = m.alpha >= 1
    assert np.allclose(out[plein], m.rgb[plein], atol=1e-6)


def test_melange_lineaire():
    m = _master()
    out = composer(m, "#000000")
    assert np.allclose(out, m.rgb * m.alpha[..., None], atol=1e-6)


def test_creme_sans_master_refuse():
    with pytest.raises(ValueError):
        couleur_fond("creme")


@pytest.mark.parametrize(
    "entree, attendu",
    [("blanc", "blanc"), (" Blanc ", "blanc"), ("creme", "creme"), ("crème", "creme"),
     ("#f2e8d0", "#F2E8D0"), ("f2e8d0", "#F2E8D0"), (" #f2e8d0 ", "#F2E8D0")],
)
def test_valider_fond(entree, attendu):
    assert valider_fond(entree) == attendu


@pytest.mark.parametrize("mauvais", ["", "gris", "#FFF", "#GGGGGG", "#1234567"])
def test_valider_fond_refuse(mauvais):
    with pytest.raises(ValueError):
        valider_fond(mauvais)


def test_hex_aller_retour():
    assert rgb_vers_hex(hex_vers_rgb("#F2E8D0")) == "#F2E8D0"


def test_point_noir_garde_le_fond_et_assombrit_les_encres():
    m = _master()
    sans = composer(m, "creme")
    avec = composer(m, "creme", point_noir=1.0)
    nul = m.alpha <= 0
    assert np.array_equal(avec[nul], sans[nul])
    encre = m.alpha > 0.5
    assert avec[encre].mean() < sans[encre].mean()
    assert avec.min() >= 0.0 and avec.max() <= 1.0


def test_point_noir_desactive_par_defaut():
    from lissa.config import Reglages

    assert Reglages().point_noir is None


def test_creme_utilise_papier_creme_si_present():
    # Option B (17/11) : `creme` prend papier.creme (canaux écrêtés reconstruits), pas papier.srgb.
    m = _master()
    creme = (1.0, 0.87, 0.675)
    m.meta["papier"]["creme"] = {"srgb": list(creme), "hex": rgb_vers_hex(creme)}
    assert couleur_fond("creme", m) == hex_vers_rgb(rgb_vers_hex(creme))
    out = composer(m, "creme")
    assert np.all(vers_u8(out[m.alpha <= 0]) == vers_u8(np.asarray(hex_vers_rgb(rgb_vers_hex(creme)), np.float32)))


def _master_creme_b():
    """Papier cible écrêté (R = 1) et crème B plus sombre, comme 0331."""
    m = _master()
    papier = (1.0, 0.957, 0.745)  # ≈ #FFF4BE
    creme = (1.0, 0.878, 0.682)  # ≈ #FFE0AE
    m.meta["papier"] = {"srgb": list(papier), "hex": rgb_vers_hex(papier),
                        "creme": {"srgb": list(creme), "hex": rgb_vers_hex(creme)}}
    return m


def test_creme_decale_papier_et_encres_pales_ensemble():
    # Ancien point ouvert 0, tranché le 17/11 (docs/archive/historique-alpha.md) : une zone de couleur papier, même partiellement opaque,
    # doit se fondre dans la crème au lieu de ressortir plus claire.
    m = _master_creme_b()
    p = np.asarray(m.papier_srgb, np.float32)
    m.rgb[:] = p  # encre = couleur papier, quel que soit alpha
    out = composer(m, "creme")
    f = np.asarray(couleur_fond("creme", m), np.float32)
    assert np.allclose(out, f, atol=1e-6)
    assert np.array_equal(out[m.alpha <= 0], np.broadcast_to(f, out[m.alpha <= 0].shape))


def test_creme_egale_gain_fois_composition_sur_papier():
    m = _master_creme_b()
    from lissa.fond import gain_creme

    g = gain_creme(m)
    p = np.asarray(m.papier_srgb, np.float32)
    a = m.alpha[..., None]
    sur_papier = m.rgb * a + p * (1 - a)
    attendu = np.clip(sur_papier * g, 0, 1)
    out = composer(m, "creme")
    assert np.allclose(out, attendu, atol=1e-5)
    # Fond exact à la crème B, à 8 bits.
    f8 = vers_u8(np.asarray(couleur_fond("creme", m), np.float32))
    assert rgb_vers_hex(f8 / 255.0) == m.meta["papier"]["creme"]["hex"]
    assert np.all(vers_u8(out)[m.alpha <= 0] == f8)


def test_blanc_et_hex_non_decales():
    m = _master_creme_b()
    a = m.alpha[..., None]
    for fond, f in (("blanc", (1.0, 1.0, 1.0)), ("#102030", hex_vers_rgb("#102030"))):
        attendu = m.rgb * a + np.asarray(f, np.float32) * (1 - a)
        assert np.allclose(composer(m, fond), attendu, atol=1e-6)
