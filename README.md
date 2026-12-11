# Photogrammétrie – laboratoire d'Is-sur-Tille (Groupe SEB)

Reconstruction 3D d'une pièce à partir de photos, de la prise de vue automatique
sur un banc motorisé jusqu'au fichier STL, puis mesure de la précision.
La chaîne tourne **sur processeur seul** (pas de carte graphique NVIDIA) et
n'utilise que des outils gratuits : COLMAP (via pycolmap), OpenMVS et Open3D.

```
Photos/ ──► main.py ──► densification_openmvs.py ──► maillage.py ──► modele_pour_impression.stl
            (SfM)       (nuage dense, OpenMVS)       (Poisson)
                                    └──────────────► mesure_cube.py (validation de précision)
```

## Contenu du dépôt

| Fichier / dossier | Rôle |
|---|---|
| `interface_pipeline.py` | Interface graphique (Tkinter) : réglages, lancement des 3 étapes, journal, affichage 3D |
| `main.py` | Étape 1 – reconstruction SfM : redimensionnement à 1600 px, masquage du fond (option), SIFT, appariement, reconstruction incrémentale |
| `masquage_fond.py` | Masques de fond GrabCut et lecture/écriture d'images (chemins avec accents sous Windows) – utilisé par `main.py` |
| `densification_openmvs.py` | Étape 2 – correction de la distorsion, conversion COLMAP → OpenMVS, nuage dense, maillage texturé OpenMVS |
| `maillage.py` | Étape 3 – maillage de Poisson (Open3D), nettoyage, export STL |
| `nuage.py` | Affiche le nuage dense (bouton « Afficher le nuage dense en 3D ») |
| `interface_maillage.py` | Affiche le STL final (bouton « Afficher l'objet ») |
| `mesure_cube.py` | Mesure d'un cube de calibration sur le nuage dense (dimensions, angles, planéité) |
| `arduino/banc_photogrammetrie/` | Programme du banc de capture (Arduino Mega) |
| `kicad/PCB_banc_photog.kicad_sch` | Schéma électrique du banc (shield Arduino Mega) |
| `Photos/` | Photos de la séance en cours (non versionnées) |
| `colmap_workspace/` | Fichiers générés (non versionnés, effacés à chaque reconstruction) |

## Installation

1. **Python 3.10 à 3.12 (64 bits)**. Sous Windows, cocher « tcl/tk and IDLE »
   à l'installation, sinon l'interface ne s'ouvre pas.
2. `pip install -r requirements.txt` (pas besoin de droits administrateur).
3. **OpenMVS** (pas sur pip) : télécharger les binaires Windows sur
   <https://github.com/cdcseacave/openMVS/releases>, les dézipper (ex.
   `C:\OpenMVS`) et indiquer le dossier des `.exe` dans l'interface ou dans
   `OPENMVS_BIN` en haut de `densification_openmvs.py`.

## Utilisation

**Avec l'interface (recommandé)** : `python interface_pipeline.py`, choisir le
dossier de photos et le dossier de travail, puis lancer les étapes.

**En ligne de commande** :

```
python main.py                    # lit le dossier Photos/
python densification_openmvs.py
python maillage.py
python mesure_cube.py --cote 50.0 # côté du cube mesuré au pied à coulisse, en mm
```

⚠️ `main.py` **efface `colmap_workspace/`** à chaque lancement. Copier les
résultats à garder (STL, `openmvs/scene_dense.ply`, photos) dans un dossier à
part, par exemple `Resultats/<objet>/` (ignoré par git), avant de scanner un
autre objet.

### Fichiers produits dans `colmap_workspace/`

| Fichier | Contenu |
|---|---|
| `images_redimensionnees/`, `database.db`, `sparse/` | Intermédiaires de l'étape 1 |
| `sparse_final/` | Positions des caméras retenues (entrée de l'étape 2) |
| `modele_3d_propre.ply` | Nuage épars (aperçu) |
| `openmvs/scene_dense.ply` | **Nuage dense** (≈ 1 million de points) : entrée du maillage et de la mesure |
| `openmvs/scene_dense_mesh_texture.ply` | Maillage texturé calculé par OpenMVS (pour comparaison) |
| `modele_pour_impression.stl` | **Résultat final** |

## Banc de capture

Arduino Mega 2560, driver A4988 (micro-pas 1/16, soit 3200 pas par tour),
moteur NEMA 17 Moons 17HD1008 (0,8 A/phase), alimentation 24 V avec
condensateur de 100 µF, caméra Arducam Mega 5 MP (SPI, CS → D53) et module
microSD (CS → D49) sur le même bus SPI (D50, D51, D52). Câblage complet en
tête du programme et dans le schéma KiCad.

**Avant toute mise sous tension d'un nouveau moteur ou driver** : régler
V<sub>ref</sub> = I<sub>max</sub> × 8 × R<sub>s</sub> = 0,6 V, moteur
débranché, Arduino alimenté par l'USB seul. Brancher le 24 V en dernier.

**Programme** (`arduino/banc_photogrammetrie/banc_photogrammetrie.ino`) :

- vide la carte SD au démarrage, puis prend une photo de chauffe (jetée) pour
  laisser la balance des blancs se stabiliser ;
- fait `nbTours` tours de `nbPhotosParTour` photos (2 × 30 par défaut). Entre
  deux tours, il s'arrête pour qu'on **repositionne l'objet** (couché sur une
  autre face) : envoyer une lettre dans le moniteur série (115200 bauds) ou
  appuyer sur un bouton entre D2 et GND ;
- vérifie chaque JPEG (marqueurs 0xFFD8 / 0xFFD9) et recommence jusqu'à 3 fois ;
- nomme les fichiers `T1_001.JPG`, `T1_002.JPG`… puis `T2_001.JPG`…

Copier ensuite toutes les photos de la carte dans `Photos/` (vidé avant).

## Protocole de prise de vue validé

Réglages qui ont donné un cube net (essais de décembre 2026) :

- **Objet texturé** : sur une pièce unie (noire, blanche, bleue…), SIFT ne
  trouve rien à apparier. Couvrir toutes les faces de marques au feutre
  irrégulières (points, traits, gribouillis, jamais de motif régulier) et
  ajouter des pointillés irréguliers à 1-2 mm des arêtes.
- **Fond uni et contrasté avec l'objet** : il ne doit fournir aucun point, et
  les contours de l'objet doivent être nets (un objet blanc sur fond blanc
  crée des bourrelets le long des arêtes).
- **Lumière diffuse, un peu latérale** : moins de reflets, faces de luminosité
  différente, exposition plus courte (moins de flou).
- **2 tours de 30 photos**, l'objet couché sur une autre face au 2e tour, pour
  voir toutes les faces.
- **Contrôle** : la console de l'étape 1 affiche « X caméras positionnées (sur
  N photos) ». Viser au moins 90 % avant de regarder le maillage.

## En cas de défaut

| Symptôme | Réglage |
|---|---|
| Peu de caméras positionnées | Ajouter des marques sur l'objet, plus de photos par tour, plus de lumière |
| Petites boules détachées autour de l'objet | `maillage.py` : `garder_plus_gros_morceau=True` (par défaut) |
| Voile ou « jupe » autour de l'objet | `maillage.py` : `quantile_faible_densite=0.03` (ouvre des trous) |
| Bourrelets le long des arêtes | Fond plus contrasté ; `densification_openmvs.densifier(..., nb_vues_fusion=4)` |
| Arêtes trop arrondies | `densifier(..., niveau_resolution=0)` (environ 4 fois plus long) |
| Traînées autour des marques sur les photos | Si le plateau vibre encore : allonger `pauseAvantPhoto` ; ajouter de la lumière |

## Mesure de la précision

`mesure_cube.py` ajuste un plan sur chaque face d'un cube de calibration
(RANSAC puis moindres carrés) dans le nuage dense, associe les faces opposées
et affiche les 3 dimensions, les angles entre faces et la planéité. Les
bourrelets près des arêtes n'interviennent pas. L'échelle est fixée par
`--cote` (la reconstruction SfM est définie à un facteur près) : ce sont donc
l'écart entre les 3 dimensions, les angles et la planéité qui évaluent la
précision.

Pour une pièce quelconque : comparaison au modèle CAO dans ParaView (STEP
converti en STL avec FreeCAD, mise à l'échelle avec l'outil Ruler et le filtre
Transform, puis recalage).

## Limites connues

- `reparer_etancheite=True` (`maillage.py`) a déjà fait planter Python sur un
  maillage dense simplifié : désactivé par défaut.
- Le support de la caméra et le câblage (sur breadboard) sont à fiabiliser ;
  le schéma KiCad sert de référence pour une carte définitive.
