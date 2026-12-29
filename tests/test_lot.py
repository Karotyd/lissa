"""Étape 17 : `lissa.lot` (masters, exports, progression, annulation, état des planches)."""

import hashlib
import json

import numpy as np
import pytest
from PIL import Image

from lissa import lot
from lissa.io import ecrire_master, master_existe
from test_export import _master

PAPIER = (0.94, 0.87, 0.72)


def _sources(d, noms=("p_0001", "p_0002", "p_0003")):
    d.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(0)
    for n in noms:
        img = np.empty((160, 120, 3), np.float32)
        img[...] = PAPIER
        img[50:110, 30:90] = (0.2, 0.35, 0.15)
        img += rng.normal(0, 0.004, img.shape).astype(np.float32)
        Image.fromarray(np.clip(np.rint(img * 255), 0, 255).astype(np.uint8)).save(d / f"{n}.png")
    return d


def _sha(d):
    return {p.name: hashlib.sha256(p.read_bytes()).hexdigest() for p in sorted(d.iterdir())}


def _kw_masters(tmp_path, **kw):
    return dict(previews=tmp_path / "previews", reglages=tmp_path / "reglages", **kw)


def test_masters_progression_et_source_intacte(tmp_path):
    src = _sources(tmp_path / "src")
    avant = _sha(src)
    appels = []
    b = lot.masters(src, tmp_path / "m", **_kw_masters(tmp_path), progression=lambda *a: appels.append(a))
    assert [r.statut for r in b.resultats] == ["traite"] * 3 and not b.annule and not b.erreurs
    assert appels == [(0, 3, "p_0001"), (1, 3, "p_0002"), (2, 3, "p_0003"), (3, 3, "")]
    assert all(master_existe(tmp_path / "m", n) for n in ("p_0001", "p_0002", "p_0003"))
    assert _sha(src) == avant
    # Deuxième passage : ignorés sans force.
    b2 = lot.masters(src, tmp_path / "m", **_kw_masters(tmp_path))
    assert [r.statut for r in b2.resultats] == ["ignore"] * 3


def test_masters_annulation_entre_planches(tmp_path):
    src = _sources(tmp_path / "src")
    vus = []
    b = lot.masters(src, tmp_path / "m", **_kw_masters(tmp_path),
                    progression=lambda f, t, n: vus.append(n), annuler=lambda: len(vus) >= 2)
    assert b.annule and [r.nom for r in b.resultats] == ["p_0001", "p_0002"]
    assert not master_existe(tmp_path / "m", "p_0003")


@pytest.mark.parametrize("cas", ["source_absente", "sortie_dans_source", "previews_dans_source", "vide", "collision"])
def test_masters_parametres_refuses(tmp_path, cas):
    src = _sources(tmp_path / "src", noms=("p_0001",))
    sortie, previews = tmp_path / "m", tmp_path / "previews"
    if cas == "source_absente":
        src = tmp_path / "absent"
    elif cas == "sortie_dans_source":
        sortie = src / "m"
    elif cas == "previews_dans_source":
        previews = src / "pv"
    elif cas == "vide":
        (src / "p_0001.png").rename(tmp_path / "ailleurs.png")
    elif cas == "collision":
        (src / "p_0001.png").with_suffix(".jpg").write_bytes((src / "p_0001.png").read_bytes())
    attendu = lot.AucunePlanche if cas == "vide" else lot.ErreurLot
    with pytest.raises(attendu):
        lot.masters(src, sortie, previews=previews, reglages=tmp_path / "reglages")
    assert not sortie.exists()


def _masters_export(d, noms=("t_0001", "t_0002")):
    for n in noms:
        m = _master(120, 160)
        m.meta["nom"] = n
        ecrire_master(d, m)
    return d


def _kw_exports(tmp_path, **kw):
    return {"formats": ["A5", "A4"], "fonds": ["blanc", "creme"], "types": ["pdf"], "reglages": tmp_path / "reglages", **kw}


def test_exports_progression_et_rapport(tmp_path):
    d = _masters_export(tmp_path / "m")
    avant = _sha(d)
    appels = []
    b = lot.exports(d, tmp_path / "x", **_kw_exports(tmp_path), progression=lambda *a: appels.append(a))
    assert [r.statut for r in b.resultats] == ["traite", "traite"]
    assert appels == [(0, 2, "t_0001"), (1, 2, "t_0002"), (2, 2, "")]
    rap = json.loads(b.rapport.read_text(encoding="utf-8"))
    assert set(rap["t_0002"]["pages"]) == {"A5_blanc", "A5_creme", "A4_blanc", "A4_creme"}
    assert len(list((tmp_path / "x").rglob("*.pdf"))) == 8
    assert _sha(d) == avant


def test_exports_annulation_entre_pages(tmp_path):
    d = _masters_export(tmp_path / "m")
    n = {"appels": 0}

    def annuler():  # 1er appel : avant la planche 1 ; 2e et 3e : avant ses pages 1 et 2
        n["appels"] += 1
        return n["appels"] > 3

    b = lot.exports(d, tmp_path / "x", **_kw_exports(tmp_path), annuler=annuler)
    assert b.annule and [r.nom for r in b.resultats] == ["t_0001"]
    assert any("annulé après 2 page(s) sur 4" in a for a in b.resultats[0].avertissements)
    assert sorted(p.name for p in (tmp_path / "x").rglob("*.pdf")) == ["t_0001_A5_blanc.pdf", "t_0001_A5_creme.pdf"]
    rap = json.loads(b.rapport.read_text(encoding="utf-8"))
    assert set(rap) == {"t_0001"} and set(rap["t_0001"]["pages"]) == {"A5_blanc", "A5_creme"}
    # Reprise : seules les pages manquantes sont faites.
    b2 = lot.exports(d, tmp_path / "x", **_kw_exports(tmp_path))
    assert len(list((tmp_path / "x").rglob("*.pdf"))) == 8 and not b2.annule


def test_exports_parametres_refuses(tmp_path):
    d = _masters_export(tmp_path / "m")
    with pytest.raises(lot.ErreurLot):
        lot.exports(d, d / "x", **_kw_exports(tmp_path))
    with pytest.raises(lot.ErreurLot):
        lot.exports(tmp_path / "absent", tmp_path / "x", **_kw_exports(tmp_path))
    vide = tmp_path / "vide"
    vide.mkdir()
    with pytest.raises(lot.AucunePlanche):
        lot.exports(vide, tmp_path / "y", **_kw_exports(tmp_path))
    with pytest.raises(lot.ErreurLot):
        lot.exports(d, tmp_path / "y", **_kw_exports(tmp_path, fonds=[]))


def test_etat_planches(tmp_path):
    src = _sources(tmp_path / "src", noms=("p_0001", "p_0002"))
    (src / "notes.xml").write_text("<x/>", encoding="utf-8")
    m = tmp_path / "m"
    for n in ("p_0002", "p_0009"):  # p_0009 : master sans source
        mm = _master(40, 50)
        mm.meta["nom"] = n
        ecrire_master(m, mm)
    (m / "p_0001.tif").write_bytes(b"incomplet")  # master incomplet (sans .json)
    x = tmp_path / "x"
    for rel in ("A4/p_0002_A4_blanc.pdf", "A4/p_0002_A4_blanc.tif", "A3/p_0002_A3_creme.pdf",
                "A5/p_0002_A5_F2E8D0.tif", "A4/rapport.txt"):
        (x / rel).parent.mkdir(parents=True, exist_ok=True)
        (x / rel).write_bytes(b"")
    (x / "rapport.json").write_text("{}", encoding="utf-8")
    avant = _sha(src)
    etats = {e.nom: e for e in lot.etat_planches(src, m, x)}
    assert list(etats) == ["p_0001", "p_0002", "p_0009"]
    assert etats["p_0001"].source.name == "p_0001.png" and not etats["p_0001"].master and etats["p_0001"].exports == []
    assert etats["p_0002"].master and etats["p_0002"].exports == ["A5_F2E8D0", "A4_blanc", "A3_creme"]
    assert etats["p_0009"].source is None and etats["p_0009"].master
    assert _sha(src) == avant
    assert lot.etat_planches(tmp_path / "absent", None, None) == []


def test_problemes_dossiers(tmp_path):
    src = tmp_path / "src"
    src.mkdir()
    assert lot.problemes_dossiers(src, tmp_path / "m", tmp_path / "x") == []
    pbs = lot.problemes_dossiers(src, src / "m", src / "x")
    assert len(pbs) == 2 and all("dossier source" in p for p in pbs)
    assert len(lot.problemes_dossiers(src, tmp_path / "m", tmp_path / "m" / "x")) == 1
    assert lot.problemes_dossiers(None, None, None) == []


# --- Étape 19 : masters puis exports (`lot.tout`), ppp du lot ------------------------

def _kw_tout(tmp_path, **kw):
    return {"previews": tmp_path / "previews", "reglages": tmp_path / "reglages", "formats": ["A5"],
            "fonds": ["blanc"], "types": ["pdf"], **kw}


def test_tout_masters_puis_exports(tmp_path):
    src = _sources(tmp_path / "src", noms=("p_0001", "p_0002"))
    avant = _sha(src)
    m, x = tmp_path / "m", tmp_path / "x"
    appels = []
    b = lot.tout(src, m, x, **_kw_tout(tmp_path), progression=lambda *a: appels.append(a))
    assert [r.statut for r in b.masters.resultats] == ["traite"] * 2
    assert [r.statut for r in b.exports.resultats] == ["traite"] * 2
    assert appels == [("masters", 0, 2, "p_0001"), ("masters", 1, 2, "p_0002"), ("masters", 2, 2, ""),
                      ("exports", 0, 2, "p_0001"), ("exports", 1, 2, "p_0002"), ("exports", 2, 2, "")]
    assert sorted(p.name for p in x.rglob("*.pdf")) == ["p_0001_A5_blanc.pdf", "p_0002_A5_blanc.pdf"]
    assert _sha(src) == avant and not b.erreurs and not b.annule

    # Deuxième passage : rien à refaire.
    b2 = lot.tout(src, m, x, **_kw_tout(tmp_path))
    assert {r.statut for r in b2.masters.resultats} == {"ignore"} == {r.statut for r in b2.exports.resultats}

    # Master refait : ses exports sont refaits, même sans « refaire les exports ».
    pdf = x / "A5" / "p_0001_A5_blanc.pdf"
    pdf.write_bytes(b"ancien")
    b3 = lot.tout(src, m, x, **_kw_tout(tmp_path), refaire_masters=True)
    assert [r.statut for r in b3.masters.resultats] == ["traite"] * 2
    assert [r.statut for r in b3.exports.resultats] == ["traite"] * 2
    assert pdf.read_bytes() != b"ancien"


def test_tout_sans_source_et_annulation(tmp_path):
    src = _sources(tmp_path / "src", noms=("p_0001", "p_0002"))
    m, x = tmp_path / "m", tmp_path / "x"
    b = lot.tout(src, m, x, **_kw_tout(tmp_path), annuler=lambda: master_existe(m, "p_0001"))
    assert b.annule and [r.nom for r in b.masters.resultats] == ["p_0001"] and b.exports is None
    assert not x.exists()
    # Sans source : exports des masters présents seulement.
    b2 = lot.tout(None, m, x, **_kw_tout(tmp_path))
    assert b2.masters is None and "Pas de dossier source" in b2.notes[0]
    assert [r.nom for r in b2.exports.resultats] == ["p_0001"]
    # Ni source ni master : rien, sans erreur.
    b3 = lot.tout(None, tmp_path / "vide", tmp_path / "y", **_kw_tout(tmp_path))
    assert b3.exports is None and b3.notes


@pytest.mark.parametrize("cas", ["exports_dans_source", "reglages_dans_source", "exports_dans_masters", "sans_fond"])
def test_tout_parametres_refuses(tmp_path, cas):
    src = _sources(tmp_path / "src", noms=("p_0001",))
    m, x, kw = tmp_path / "m", tmp_path / "x", _kw_tout(tmp_path)
    if cas == "exports_dans_source":
        x = src / "x"
    elif cas == "reglages_dans_source":
        kw["reglages"] = src / "reglages"
    elif cas == "exports_dans_masters":
        x = m / "x"
    else:
        kw["fonds"] = []
    avant = _sha(src)
    with pytest.raises(lot.ErreurLot):
        lot.tout(src, m, x, **kw)
    assert not m.exists() and _sha(src) == avant


def test_ppp_du_lot(tmp_path):
    from lissa.reglages import ErreurReglages, charger, ecrire_ppp_lot, ppp_du_lot

    d = tmp_path / "reglages" / "kohler"
    assert ppp_du_lot(d) is None and ppp_du_lot(None) is None
    c = ecrire_ppp_lot(d, 400)
    assert c == d / "_defaut.yaml" and ppp_du_lot(d) == 400
    assert charger("x", d)[0].ppp_reel == 400
    # Les autres lignes (commentaires, autres clés) sont gardées.
    c.write_text("# lot Kohler\nppp_reel: 400  # mesuré\nmarge: 0.1\n", encoding="utf-8")
    ecrire_ppp_lot(d, 350.5)
    assert c.read_text(encoding="utf-8") == "# lot Kohler\nppp_reel: 350.5\nmarge: 0.1\n"
    c.write_text("marge: 0.1", encoding="utf-8")
    ecrire_ppp_lot(d, 300)
    assert c.read_text(encoding="utf-8") == "marge: 0.1\nppp_reel: 300\n" and charger("x", d)[0].marge == 0.1
    with pytest.raises(ErreurReglages):
        ecrire_ppp_lot(d, 5)
