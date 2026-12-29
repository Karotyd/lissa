# LISSA

**Planches botaniques anciennes, prêtes à imprimer.**

LISSA transforme les scans de planches anciennes (JP2 d'archive.org / Biodiversity Heritage Library, JPG, PNG, TIFF) en fichiers d'impression propres. Le papier jauni, taché et inégalement éclairé disparaît, et les encres sont conservées, y compris les plus pâles. On obtient une page A5, A4 ou A3 à 300 ppp, sur fond blanc pur (pour imprimer sur papier crème) ou sur une teinte crème uniforme (pour imprimer sur papier blanc).

![Interface de LISSA : à gauche les dossiers, les réglages d'export et la liste des planches ; à droite le scan d'origine et la planche nettoyée sur fond blanc](docs/images/interface.png)

*Köhler's Medizinal-Pflanzen (1887), planche du pavot : le scan d'origine à gauche, le résultat sur fond blanc à droite.*

## Ce que fait LISSA

1. **Master** : pour chaque scan, LISSA
   - recadre la page et la redresse automatiquement ;
   - estime la couleur du papier, puis aplatit le fond : dégradés, jaunissement inégal et ombre de reliure sont supprimés ;
   - retire la teinte du papier par un « couleur vers alpha » (comme dans GIMP) : l'encre garde sa couleur, le papier devient transparent ;
   - efface prudemment les petites taches isolées du fond, sans jamais toucher à l'illustration ni aux textes imprimés ;
   - écrit un master TIFF 16 bits RGBA, accompagné d'un fichier JSON qui note les réglages, la couleur du papier et les statistiques.
2. **Export** : le master est composé sur le fond choisi (`blanc`, `creme` ou `#RRGGBB`), mis à l'échelle et centré optiquement dans la page avec des marges propres. Sortie en PDF et/ou en TIFF RGB 8 bits, 300 ppp, profil sRGB intégré.
3. **Aperçu** : une planche-contact avant/après repère vite les planches qui demandent une retouche manuelle.

Les fichiers source ne sont jamais modifiés, et tout le traitement est reproductible : on peut relancer l'export avec d'autres réglages sans refaire les masters.

### Retouche dans GIMP

Un master peut être ouvert dans GIMP 3 depuis l'interface, retouché, puis réenregistré. LISSA le détecte par son empreinte :
- il ne l'écrase jamais sans demande explicite (et en garde alors une copie) ;
- il refait automatiquement les exports devenus périmés.

## Installation

Il faut Python 3.12 et [uv](https://docs.astral.sh/uv/).

```bash
git clone https://github.com/Karotyd/lissa.git
cd lissa
uv sync
```

LISSA a été développé sous Windows 11 et reste multiplateforme.

## Utilisation

### Interface graphique

```bash
uv run lissa ui
```

L'écran se lit de haut en bas : on choisit les dossiers (sources, masters, exports), on coche les formats et les fonds, puis on clique sur **Traiter**. LISSA fait alors les masters manquants, puis les exports. L'aperçu compare la source et le résultat sur le fond choisi, planche par planche.

### Ligne de commande

```bash
# 1. Nettoyage : un master par scan
uv run lissa master source -o masters

# 2. Planche-contact avant/après, sur les deux fonds
uv run lissa preview masters --source source --fond blanc,creme

# 3. Pages prêtes à imprimer
uv run lissa export masters --formats a5,a4,a3 --fond blanc,creme --pdf --tiff -o exports
```

Options utiles :

| Option | Rôle |
|---|---|
| `--only NOM` | traiter une seule planche |
| `--ppp 325` | résolution réelle du scan (le ppp déclaré dans les JP2 est souvent faux) |
| `--reglages reglages/<lot>` | réglages propres à un lot |
| `--marge`, `--taille` | mise en page (marge en fraction du petit côté, taille de la planche dans la zone utile) |
| `--force` | refaire ce qui existe déjà |

Les exports sont rangés par format : `exports/A4/NOM_A4_blanc.pdf`.

## Réglages

Les valeurs par défaut sont dans `lissa/config.py`. On peut les surcharger :
- pour un lot : `reglages/<lot>/_defaut.yaml` ;
- pour une planche : `reglages/NOM.yaml` (par exemple un recadrage forcé ou un angle de rotation).

Ordre de priorité : `config.py` < réglages du lot < options de la ligne de commande < réglages de la planche.

## Tests

```bash
uv run pytest
```

## Formats acceptés

- **Entrée** : JP2, JPG, PNG, TIFF, en 8 ou 16 bits, couleur ou niveaux de gris. Les profils ICC sont convertis en sRGB. Les fichiers CMYK et les TIFF multipages sont refusés, avec un message clair.
- **Sortie** : PDF et TIFF RGB 8 bits, 300 ppp, profil sRGB. Formats A5, A4 et A3, en portrait, ou en paysage si la planche est plus large que haute.

## Feuille de route

- Compositions de plusieurs planches d'une même famille sur une page A3 ou A2, à la même échelle et aux teintes harmonisées.
- Réglage des seuils par curseurs dans l'interface.
- Agrandissement par IA sur le GPU pour les scans de faible résolution.

## Remerciements

Les planches d'exemple proviennent de *Köhler's Medizinal-Pflanzen* (1887), numérisé par le Missouri Botanical Garden et diffusé par la [Biodiversity Heritage Library](https://www.biodiversitylibrary.org/).

## Licence

[MIT](LICENSE). Les dépendances gardent leurs propres licences : PySide6 et img2pdf sont sous LGPL, pikepdf sous MPL 2.0.
