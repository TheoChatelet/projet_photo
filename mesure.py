"""
Outil de mesure interactif sur le maillage final (modele_pour_impression.stl).

Pourquoi : avant de faire confiance au modèle 3D pour réusiner ou réimprimer
une pièce, il faut savoir de combien il s'écarte de la réalité.

Le modèle est à un facteur d'échelle près (la reconstruction ne connaît pas
la taille réelle) : une distance seule est donc en "unités du modèle", pas en
mm. D'où deux paires de points :
  - paire 1 = une cote CONNUE (mesurée au pied à coulisse) : elle donne l'échelle ;
  - paire 2 = la cote à VÉRIFIER : elle est convertie en mm grâce à l'échelle.
Le rapport paire 2 / paire 1 ne dépend pas de l'échelle : pour deux arêtes
d'un cube, il doit valoir 1.

Utilisation :
  Maj (Shift) + Clic sur un point du maillage pour le sélectionner
  (Maj + clic droit pour annuler le dernier point).
  2 points = une distance ; 4 points = deux distances (référence puis vérification).
  Fermer la fenêtre avec la touche Q.

Lancement seul :
  python mesure.py [dossier_de_travail] [cote_reference_mm] [cote_verification_mm]

  cote_reference_mm   : vraie longueur de la paire 1 (sert d'échelle)
  cote_verification_mm: vraie longueur de la paire 2 (pour calculer l'écart)
"""

import os
import sys

import numpy as np
import open3d as o3d


def calculer_mesures(p, cote_reference_mm=None, cote_verification_mm=None):
    """p : liste de points 3D choisis (2 ou 4). Affiche et renvoie les distances."""
    d1 = float(np.linalg.norm(p[1] - p[0]))
    print(f"\nDistance 1 : {d1:.6f} (unités du modèle)")
    if len(p) < 4:
        if cote_reference_mm:
            print("Pour vérifier une cote, il faut 4 points : la paire 1 (cote connue) "
                  "donne l'échelle, la paire 2 est la cote à vérifier.")
        return d1, None

    d2 = float(np.linalg.norm(p[3] - p[2]))
    rapport = d2 / d1
    print(f"Distance 2 : {d2:.6f} (unités du modèle)")
    print(f"Rapport distance 2 / distance 1 : {rapport:.4f}")
    if cote_reference_mm:
        echelle = cote_reference_mm / d1
        d2_mm = d2 * echelle
        print(f"Échelle (paire 1 = {cote_reference_mm} mm) : {echelle:.4f} mm par unité")
        print(f"Distance 2 mise à l'échelle : {d2_mm:.2f} mm")
        if cote_verification_mm:
            ecart = d2_mm - cote_verification_mm
            print(f"Cote réelle de la paire 2 : {cote_verification_mm} mm")
            print(f"Écart : {ecart:+.2f} mm ({100 * ecart / cote_verification_mm:+.2f} %)")
        return d1, d2_mm
    print("Sans cote de référence, seules les distances en unités du modèle et "
          "leur rapport sont donnés (relance avec les cotes en mm pour l'écart).")
    return d1, d2


def mesurer_sur_maillage(dossier_travail="colmap_workspace", cote_reference_mm=None,
                         cote_verification_mm=None):
    chemin_modele = os.path.join(dossier_travail, "modele_pour_impression.stl")
    print(f"Chargement du maillage : {chemin_modele}")
    mesh = o3d.io.read_triangle_mesh(chemin_modele)
    if mesh.is_empty():
        print("Erreur : maillage introuvable ou vide (lance d'abord maillage.py).")
        return None

    # VisualizerWithEditing et pas O3DVisualizer : c'est la seule fenêtre
    # Open3D qui permet de cliquer des points et de récupérer leurs
    # coordonnées ensuite, via get_picked_points()
    vis = o3d.visualization.VisualizerWithEditing()
    vis.create_window(
        window_name="Mesure - Maj+Clic sur 2 ou 4 points, puis Q pour fermer",
        width=1280, height=720,
    )
    # Un STL stocke 3 sommets par triangle : on fusionne les doublons (3 fois
    # moins de points, et un ombrage lisse)
    mesh.remove_duplicated_vertices()
    # Sans normales, Open3D affiche le maillage sans ombrage : une silhouette
    # grise uniforme où on ne voit ni les faces ni les arêtes
    mesh.compute_vertex_normals()
    mesh.paint_uniform_color([0.6, 0.6, 0.65])
    # Le clic (Maj + clic) ne fonctionne que sur un NUAGE de points dans
    # VisualizerWithEditing : sur un maillage, Open3D répond "No point has
    # been picked". On affiche donc les sommets du maillage sous forme de
    # nuage (mêmes numéros de points que mesh.vertices)
    nuage = o3d.geometry.PointCloud(mesh.vertices)
    nuage.normals = mesh.vertex_normals
    nuage.colors = mesh.vertex_colors
    vis.add_geometry(nuage)
    print("Maj + clic : 2 points (une distance) ou 4 points (cote connue puis cote à vérifier), puis Q.")
    vis.run()
    vis.destroy_window()

    points_choisis = vis.get_picked_points()
    nb = len(points_choisis)
    if nb < 2:
        print(f"Erreur : seulement {nb} point(s) sélectionné(s), il en faut 2 ou 4.")
        return None
    if nb not in (2, 4):
        garde = 4 if nb > 4 else 2
        print(f"{nb} points sélectionnés : seuls les {garde} derniers sont utilisés.")
        points_choisis = points_choisis[-garde:]

    sommets = np.asarray(mesh.vertices)
    points = [sommets[i] for i in points_choisis]
    return calculer_mesures(points, cote_reference_mm, cote_verification_mm)


if __name__ == "__main__":
    dossier = sys.argv[1] if len(sys.argv) > 1 else "colmap_workspace"
    reference = float(sys.argv[2]) if len(sys.argv) > 2 else None
    verification = float(sys.argv[3]) if len(sys.argv) > 3 else None
    mesurer_sur_maillage(dossier, reference, verification)