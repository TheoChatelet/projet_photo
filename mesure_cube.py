"""
Mesure d'un cube de calibration sur le nuage dense (validation de la précision).

Principe : un plan est ajusté sur chaque face du cube (RANSAC puis moindres
carrés), les faces opposées sont associées et la distance entre elles donne les
3 dimensions. Les bourrelets du maillage et le bruit près des arêtes sont
ignorés, car seuls les points proches de chaque plan comptent.

La reconstruction SfM est à un facteur d'échelle près : l'échelle est fixée
avec la cote mesurée au pied à coulisse (--cote). Les résultats « sans
échelle » (écart entre les 3 dimensions, angles, planéité relative) ne
dépendent pas de ce choix.

Lancement :
    python mesure_cube.py --cote 50.0
    python mesure_cube.py colmap_workspace --cote 49.96
    python mesure_cube.py --fichier colmap_workspace/modele_pour_impression.stl --cote 50.0
"""

import argparse
import os

import numpy as np


def charger_points(chemin, nb_max=200000, graine=0):
    """Charge un nuage .ply (ou échantillonne un maillage .stl) avec Open3D."""
    import open3d as o3d

    if chemin.lower().endswith(".stl"):
        mesh = o3d.io.read_triangle_mesh(chemin)
        if mesh.is_empty():
            raise FileNotFoundError(f"{chemin} introuvable ou vide")
        pcd = mesh.sample_points_uniformly(number_of_points=nb_max)
    else:
        pcd = o3d.io.read_point_cloud(chemin)
        if pcd.is_empty():
            raise FileNotFoundError(f"{chemin} introuvable ou vide (as-tu lancé la densification ?)")
        # Points isolés : ils fausseraient la taille du cube et donc le seuil
        pcd, _ = pcd.remove_statistical_outlier(nb_neighbors=30, std_ratio=2.0)

    points = np.asarray(pcd.points, dtype=float)
    if len(points) > nb_max:
        rng = np.random.default_rng(graine)
        points = points[rng.choice(len(points), nb_max, replace=False)]
    return points


def ajuster_plan(points, seuil, iterations, rng):
    """RANSAC puis moindres carrés. Renvoie (normale, centre, masque des inliers)."""
    n = len(points)
    meilleur, meilleur_nb = None, 0
    for _ in range(iterations):
        p0, p1, p2 = points[rng.choice(n, 3, replace=False)]
        normale = np.cross(p1 - p0, p2 - p0)
        norme = np.linalg.norm(normale)
        if norme < 1e-12:
            continue
        normale /= norme
        masque = np.abs((points - p0) @ normale) < seuil
        nb = int(masque.sum())
        if nb > meilleur_nb:
            meilleur, meilleur_nb = masque, nb
    if meilleur is None:
        return None

    # Deux passes de moindres carrés : le plan RANSAC passe par 3 points bruités,
    # le plan ajusté sur tous les inliers est bien plus juste
    masque = meilleur
    for _ in range(2):
        centre = points[masque].mean(axis=0)
        _, _, vt = np.linalg.svd(points[masque] - centre, full_matrices=False)
        normale = vt[2]
        masque = np.abs((points - centre) @ normale) < seuil
    return normale, centre, masque


def trouver_faces(points, seuil, nb_faces_max=8, part_min=0.02, iterations=400, graine=0):
    rng = np.random.default_rng(graine)
    restants = points.copy()
    faces = []
    for _ in range(nb_faces_max):
        if len(restants) < 3:
            break
        res = ajuster_plan(restants, seuil, iterations, rng)
        if res is None:
            break
        normale, centre, masque = res
        if masque.sum() < part_min * len(points):
            break
        pts = restants[masque]
        rms = float(np.sqrt(np.mean(((pts - centre) @ normale) ** 2)))
        faces.append(dict(normale=normale, centre=centre, nb=int(masque.sum()), rms=rms))
        restants = restants[~masque]
    return faces


def associer_faces(faces, cote_modele, tol_angle_deg=10.0):
    """Regroupe les faces par direction et garde, pour chaque direction, les deux
    faces les plus fournies qui sont bien séparées (une face et son opposée)."""
    cos_tol = np.cos(np.radians(tol_angle_deg))
    groupes = []
    for f in sorted(faces, key=lambda f: -f["nb"]):
        for g in groupes:
            if abs(f["normale"] @ g[0]["normale"]) > cos_tol:
                g.append(f)
                break
        else:
            groupes.append([f])

    paires = []
    for g in groupes:
        ref = g[0]
        trouve = None
        for f in g[1:]:
            n = ref["normale"] + np.sign(ref["normale"] @ f["normale"]) * f["normale"]
            n /= np.linalg.norm(n)
            dist = abs(n @ (f["centre"] - ref["centre"]))
            if dist > 0.5 * cote_modele:
                trouve = (f, n, dist)
                break
        if trouve:
            f, n, dist = trouve
            paires.append(dict(faces=(ref, f), normale=n, dimension=dist))
        else:
            paires.append(dict(faces=(ref,), normale=ref["normale"], dimension=None))
    return paires


def mesurer(points, cote_mm, seuil_relatif=0.01):
    # Taille approximative du cube dans les unités du modèle : sert à régler le
    # seuil (1 % du côté par défaut) et à reconnaître les faces opposées
    centre = points.mean(axis=0)
    _, _, vt = np.linalg.svd(points - centre, full_matrices=False)
    proj = (points - centre) @ vt.T
    etendue = np.percentile(proj, 98, axis=0) - np.percentile(proj, 2, axis=0)
    cote_modele = float(np.median(etendue))
    seuil = seuil_relatif * cote_modele

    faces = trouver_faces(points, seuil)
    paires = associer_faces(faces, cote_modele)
    completes = [p for p in paires if p["dimension"] is not None][:3]
    if not completes:
        raise RuntimeError("Aucune paire de faces opposées trouvée : nuage trop bruité ou incomplet.")

    dims = np.array([p["dimension"] for p in completes])
    k = cote_mm / dims.mean()  # mm par unité du modèle

    print(f"\n{len(faces)} plan(s) trouvé(s), {len(completes)} paire(s) de faces opposées")
    print(f"Seuil d'appartenance à une face : {seuil * k:.2f} mm (≈ {seuil_relatif:.1%} du côté)\n")
    print("Dimension   Modèle (u.a.)   Mis à l'échelle (mm)   Écart à la moyenne")
    for i, d in enumerate(dims):
        print(f"   D{i + 1}       {d:10.4f}        {d * k:10.2f}             {100 * (d / dims.mean() - 1):+.2f} %")
    if len(dims) > 1:
        print(f"\nÉcart max entre dimensions : {(dims.max() - dims.min()) * k:.2f} mm "
              f"({100 * (dims.max() - dims.min()) / dims.mean():.2f} %)")

    print("\nAngles entre les faces (idéal 90°) :")
    for i in range(len(completes)):
        for j in range(i + 1, len(completes)):
            c = abs(completes[i]["normale"] @ completes[j]["normale"])
            print(f"   D{i + 1} / D{j + 1} : {np.degrees(np.arccos(np.clip(c, 0, 1))):.2f}°")

    print("\nPlanéité des faces (écart quadratique moyen au plan) :")
    for i, p in enumerate(completes):
        print("   D{} : ".format(i + 1) + ", ".join(f"{f['rms'] * k:.2f} mm" for f in p["faces"]))

    manquantes = [p for p in paires if p["dimension"] is None]
    if len(completes) < 3:
        print(f"\nAttention : {3 - len(completes)} dimension(s) non mesurée(s), face opposée "
              f"absente du nuage (face posée sur le plateau ?)")
    elif manquantes:
        print(f"\n({len(manquantes)} plan(s) isolé(s) ignoré(s) : plateau ou bruit)")
    print("\nNB : l'échelle vient de --cote, donc seule la dispersion entre les 3 dimensions,"
          "\nles angles et la planéité évaluent la précision de la reconstruction.")
    return dims * k


def main():
    parser = argparse.ArgumentParser(description="Mesure d'un cube de calibration sur le nuage dense")
    parser.add_argument("dossier_travail", nargs="?", default="colmap_workspace")
    parser.add_argument("--fichier", help="nuage .ply ou maillage .stl (par défaut : openmvs/scene_dense.ply)")
    parser.add_argument("--cote", type=float, required=True, help="côté du cube mesuré au pied à coulisse (mm)")
    parser.add_argument("--seuil", type=float, default=0.01, help="épaisseur d'une face, en fraction du côté (défaut 0.01)")
    args = parser.parse_args()

    chemin = args.fichier or os.path.join(args.dossier_travail, "openmvs", "scene_dense.ply")
    print(f"Chargement de {chemin}")
    points = charger_points(chemin)
    print(f"{len(points)} points utilisés")
    mesurer(points, args.cote, args.seuil)


if __name__ == "__main__":
    main()
