"""Profils ICC de test (v2, matrice + courbe), fabriqués à la main : pas de fichier ICC externe."""

import struct

import numpy as np

D50 = (0.9642, 1.0, 0.8249)
# Adobe RGB (1998), colorants adaptés à D50 (Bradford), gamma 563/256.
ADOBE_D50 = np.array([[0.60974, 0.20528, 0.14919],
                      [0.31111, 0.62567, 0.06322],
                      [0.01947, 0.06087, 0.74457]])
ADOBE_GAMMA = 563 / 256
# sRGB, colorants adaptés à D50 (ceux du profil sRGB de LittleCMS).
SRGB_D50 = np.array([[0.4360747, 0.3850649, 0.1430804],
                     [0.2225045, 0.7168786, 0.0606169],
                     [0.0139322, 0.0971045, 0.7141733]])


def _s15(v: float) -> bytes:
    return struct.pack(">i", int(round(v * 65536)))


def _xyz(x, y, z) -> bytes:
    return b"XYZ " + b"\0" * 4 + _s15(x) + _s15(y) + _s15(z)


def _desc(texte: str) -> bytes:
    a = texte.encode("ascii") + b"\0"
    return b"desc" + b"\0" * 4 + struct.pack(">I", len(a)) + a + b"\0" * 8 + b"\0" * 3 + b"\0" * 67


def _curv(gamma: float) -> bytes:
    return b"curv" + b"\0" * 4 + struct.pack(">IH", 1, int(round(gamma * 256))) + b"\0\0"


def _profil(espace: bytes, tags: list[tuple[bytes, bytes]]) -> bytes:
    n = len(tags)
    offset = 128 + 4 + 12 * n
    table, donnees = b"", b""
    for sig, contenu in tags:
        while len(contenu) % 4:
            contenu += b"\0"
        table += sig + struct.pack(">II", offset + len(donnees), len(contenu))
        donnees += contenu
    taille = offset + len(donnees)
    tete = (struct.pack(">I", taille) + b"lcms" + bytes([2, 0x10, 0, 0]) + b"mntr" + espace + b"XYZ "
            + b"\0" * 12 + b"acsp" + b"\0" * 4 + b"\0" * 4 + b"\0" * 8 + b"\0" * 8 + b"\0" * 4
            + _s15(D50[0]) + _s15(D50[1]) + _s15(D50[2]) + b"\0" * 4 + b"\0" * 44)
    assert len(tete) == 128
    return tete + struct.pack(">I", n) + table + donnees


def profil_adobe_rgb() -> bytes:
    m = ADOBE_D50
    courbe = _curv(ADOBE_GAMMA)
    return _profil(b"RGB ", [
        (b"desc", _desc("Adobe RGB (1998) test")),
        (b"wtpt", _xyz(*D50)),
        (b"rXYZ", _xyz(*m[:, 0])), (b"gXYZ", _xyz(*m[:, 1])), (b"bXYZ", _xyz(*m[:, 2])),
        (b"rTRC", courbe), (b"gTRC", courbe), (b"bTRC", courbe),
    ])


def profil_gris(gamma: float = 1.8) -> bytes:
    return _profil(b"GRAY", [(b"desc", _desc(f"Gris gamma {gamma} test")), (b"wtpt", _xyz(*D50)),
                             (b"kTRC", _curv(gamma))])


def _encoder_srgb(lin: np.ndarray) -> np.ndarray:
    lin = np.clip(lin, 0.0, 1.0)
    return np.where(lin <= 0.0031308, 12.92 * lin, 1.055 * lin ** (1 / 2.4) - 0.055)


def adobe_vers_srgb(rgb: np.ndarray) -> np.ndarray:
    """Conversion de référence (calcul direct) Adobe RGB → sRGB, intention colorimétrique relative."""
    lin = np.asarray(rgb, np.float64) ** ADOBE_GAMMA
    xyz = lin @ ADOBE_D50.T
    return _encoder_srgb(xyz @ np.linalg.inv(SRGB_D50).T)


def gris_vers_srgb(g: np.ndarray, gamma: float = 1.8) -> np.ndarray:
    """Gris (gamma) → sRGB neutre : même luminance Y."""
    return _encoder_srgb(np.asarray(g, np.float64) ** gamma)
