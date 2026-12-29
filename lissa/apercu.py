"""Aperçu avant / après pour l'interface (étape 18), sans Qt.

- Vue ajustée : master **réduit** par moyenne de blocs sur les valeurs prémultipliées
  (rgb·α et α), puis composé par `composer` : la composition est linéaire en (rgb·α, α),
  donc composer le master réduit revient à réduire la composition pleine. Un bloc
  entièrement transparent garde α = 0, donc le fond exact.
- Vue 1:1 : master et source à pleine résolution, pour la planche courante seulement.
- Cache : masters et sources réduits (clé : chemin + date + taille du fichier).
"""

from __future__ import annotations

from collections import OrderedDict
from pathlib import Path

import numpy as np

from lissa.couleur import vers_u8
from lissa.etapes import recadrage
from lissa.io import Master, chemins_master, lire_master, lire_source
from lissa.preview import composition

COTE_REDUIT = 1600  # grand côté des images de la vue ajustée (px)
TAILLE_CACHE = 6  # planches gardées en mémoire (≈ 25 Mo chacune)


def _moyenne_blocs(a: np.ndarray, k: int) -> np.ndarray:
    """Moyenne par blocs k×k ; les blocs incomplets du bord sont moyennés sur leurs seuls pixels."""
    if k <= 1:
        return a.astype(np.float32, copy=True)
    h, w = a.shape[:2]
    hh, ww = -(-h // k) * k, -(-w // k) * k
    reste = a.shape[2:]
    p = np.zeros((hh, ww, *reste), np.float32)
    p[:h, :w] = a
    n = np.zeros((hh, ww), np.float32)
    n[:h, :w] = 1.0
    s = p.reshape(hh // k, k, ww // k, k, *reste).sum(axis=(1, 3))
    c = n.reshape(hh // k, k, ww // k, k).sum(axis=(1, 3))
    return s / (c[..., None] if reste else c)


def facteur(h: int, w: int, cote: int = COTE_REDUIT) -> int:
    return max(1, int(np.ceil(max(h, w) / cote)))


def reduire_master(m: Master, cote: int = COTE_REDUIT) -> Master:
    k = facteur(*m.alpha.shape, cote)
    if k == 1:
        return m
    a = _moyenne_blocs(m.alpha, k)
    pre = _moyenne_blocs(m.rgb * m.alpha[..., None], k)
    rgb = np.where(a[..., None] > 0, pre / np.maximum(a[..., None], 1e-12), 0.0).astype(np.float32)
    return Master(rgb=np.clip(rgb, 0.0, 1.0), alpha=np.clip(a, 0.0, 1.0), meta=m.meta,
                  avertissements=m.avertissements)


def reduire_image(img: np.ndarray, cote: int = COTE_REDUIT) -> np.ndarray:
    return _moyenne_blocs(img, facteur(*img.shape[:2], cote))


def image_composee(m: Master, fond: str) -> np.ndarray:
    """Composition 8 bits affichée (même fonction que `lissa preview`, point noir du master compris)."""
    return vers_u8(composition(m, fond))


def _cle(p: Path) -> tuple:
    st = p.stat()
    return (str(p.resolve()), st.st_mtime_ns, st.st_size)


class CacheApercu:
    """Masters et sources réduits des dernières planches vues ; planche courante à pleine résolution."""

    def __init__(self, taille: int = TAILLE_CACHE, cote: int = COTE_REDUIT):
        self.taille, self.cote = taille, cote
        self._reduits: OrderedDict[tuple, object] = OrderedDict()
        self._plein: tuple[tuple, object] | None = None

    def _garder(self, cle: tuple, valeur):
        self._reduits[cle] = valeur
        self._reduits.move_to_end(cle)
        while len(self._reduits) > self.taille:
            self._reduits.popitem(last=False)
        return valeur

    def _master_plein(self, tif: Path) -> Master:
        cle = ("m", *_cle(tif))
        if self._plein is None or self._plein[0] != cle:
            self._plein = None  # libère l'ancien avant de lire le nouveau
            self._plein = (cle, lire_master(tif))
        return self._plein[1]  # type: ignore[return-value]

    def master(self, dossier: Path, nom: str, plein: bool = False) -> Master | None:
        tif, js = chemins_master(dossier, nom)
        if not (tif.is_file() and js.is_file()):
            return None
        if plein:
            return self._master_plein(tif)
        cle = ("m", *_cle(tif), *_cle(js)[1:])
        if cle in self._reduits:
            self._reduits.move_to_end(cle)
            return self._reduits[cle]  # type: ignore[return-value]
        return self._garder(cle, reduire_master(self._master_plein(tif), self.cote))

    def source(self, chemin: Path | None, master: Master | None, plein: bool = False) -> np.ndarray | None:
        """Source 8 bits, alignée sur le master (géométrie de NOM.json) s'il existe."""
        if chemin is None or not chemin.is_file():
            return None
        cle = ("s", *_cle(chemin), plein, repr((master.meta.get("geometrie") if master else None)))
        if cle in self._reduits:
            self._reduits.move_to_end(cle)
            return self._reduits[cle]  # type: ignore[return-value]
        img = lire_source(chemin)
        if master is not None:
            img = recadrage.appliquer(img, recadrage.Geometrie.depuis_dict(master.meta.get("geometrie", {})))
        img = vers_u8(img if plein else reduire_image(img, self.cote))
        if plein:  # une seule source pleine gardée
            for c in [c for c in self._reduits if c[0] == "s" and c[-2]]:
                del self._reduits[c]
        return self._garder(cle, img)

    def vider(self) -> None:
        self._reduits.clear()
        self._plein = None
