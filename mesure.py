"""
Outil de mesure interactif sur le maillage final (modele_pour_impression.stl).

Pourquoi : avant de faire confiance au modèle 3D pour réusiner ou réimprimer
une pièce, il faut savoir de combien il s'écarte de la réalité. On clique
2 points sur le maillage, l'outil donne la distance entre eux, à comparer
à une vraie mesure au pied à coulisse sur la pièce physique.

Utilisation :
  Maj (Shift) + Clic sur un point du maillage pour le sélectionner.
  Sélectionne exactement 2 points, puis ferme la fenêtre (touche Q).

Lancement seul :
  python mesure.py [dossier_de_travail] [distance_reference_mm]

  distance_reference_mm est optionnel : si fourni (mesure au pied à
  coulisse sur la pièce réelle), l'écart en % est calculé automatiquement.
"""

import os
import sys

import numpy as np
import open3d as o3d


def mesurer_sur_maillage(dossier_travail="colmap_workspace", distance_reference_mm=None):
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
        window_name="Mesure - Maj+Clic sur 2 points, puis Q pour fermer",
        width=1280, height=720,
    )
    vis.add_geometry(mesh)
    print(".")
    vis.run()
    vis.destroy_window()

    points_choisis = vis.get_picked_points()
    if len(points_choisis) < 2:
        print(f"Erreur : seulement {len(points_choisis)} point(s) sélectionné(s), il en faut 2.")
        return None
    if len(points_choisis) > 2:
        print(f"{len(points_choisis)} points sélectionnés : seuls les 2 derniers sont utilisés.")

    sommets = np.asarray(mesh.vertices)
    p1 = sommets[points_choisis[-2]]
    p2 = sommets[points_choisis[-1]]
    distance = float(np.linalg.norm(p2 - p1))

    print(f"\nPoint 1 : {p1}")
    print(f"Point 2 : {p2}")
    print(f"Distance mesurée : {distance:.6f} (unité du modèle)")

    if distance_reference_mm is not None:
        ecart = abs(distance - distance_reference_mm) / distance_reference_mm * 100
        print(f"Distance de référence (mesure physique) : {distance_reference_mm} mm")
        print(f"Écart : {ecart:.2f} %")
    else:
        print(
            "Pas de distance de référence fournie — relance avec "
            "`python mesure.py <dossier> <distance_reference_mm>` pour calculer "
            "l'écart une fois une mesure physique prise."
        )
    return distance


if __name__ == "__main__":
    dossier = sys.argv[1] if len(sys.argv) > 1 else "colmap_workspace"
    reference = float(sys.argv[2]) if len(sys.argv) > 2 else None
    mesurer_sur_maillage(dossier, reference)