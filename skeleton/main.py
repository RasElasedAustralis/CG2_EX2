import polyscope as ps
import polyscope.imgui as psim
import numpy as np
from pathlib import Path
from tkinter import filedialog

import octree as oc
import parser as parse
import visualize as vs
import surface as sf

global fileLoaded
fileLoaded = False

ui_state = {
    "pointcloud": None,
    "off_loaded": False,
    "verts": None,
    "faces": None,
    "octree": None,
    "m": 10,
    "n": 10,
    "k": 2,
    "radius": 0.1,
    "show_ground_grid": False,
    "show_control_grid": False,
    "show_bezier_surface": False,
    "show_bezier_normals": False,
    "mls_radius": 0.100,
    "mls_k": 2,
    "show_mls_surface": False,
    "show_mls_normals":False
}


def load_off(path):
    verts, faces = parse.get_vertecies_faces(path)
    ui_state["verts"] = verts
    ui_state["faces"] = faces
    ui_state["off_loaded"] = True
    vs.show_pointcloud(verts)
    
    load_octree()

    global fileLoaded
    fileLoaded = True

def load_octree():
    if not ui_state["off_loaded"] or ui_state["octree"] != None: return
    ui_state["octree"] = oc.Octree(10, 50, ui_state["verts"])

def callback():
    io = psim.GetIO()

    psim.Text("Input Data")
    if psim.Button("Load Off-file"):
        path = filedialog.askopenfilename(title="Select OFF file", filetypes=[("OFF files", "*.off")], initialdir=Path.cwd())
        load_off(path)
        
    global fileLoaded
    if fileLoaded and psim.Button("Show Bounding Box"):
        bbox = sf.computeBoundingBox(ui_state["verts"])
        vs.draw_bbox_from_bounds(bbox)
        
    psim.Text("")
    psim.Text("Control Points")
    changed_m, ui_state["m"] = psim.SliderInt("m", ui_state["m"], 1, 30)
    changed_n, ui_state["n"] = psim.SliderInt("n", ui_state["n"], 1, 30)
    changed_k, ui_state["k"] = psim.SliderInt("k", ui_state["k"], 1, 10)

    radius_max = 3.0
    if fileLoaded:
        bbox = sf.computeBoundingBox(ui_state["verts"])
        dx = bbox[1] - bbox[0]
        dy = bbox[3] - bbox[2]
        radius_max = float(np.hypot(dx, dy))
        if ui_state["radius"] > radius_max:
            ui_state["radius"] = radius_max

    changed_radius, ui_state["radius"] = psim.SliderFloat("Radius", ui_state["radius"], 0.01, radius_max)
    changed_show_ground, ui_state["show_ground_grid"] = psim.Checkbox("Show ground grid", ui_state["show_ground_grid"])
    changed_show_control, ui_state["show_control_grid"] = psim.Checkbox("Show control grid", ui_state["show_control_grid"])
    
    psim.Text("")
    psim.Text("Bezier Surface")
    changed_show_surface, ui_state["show_bezier_surface"] = psim.Checkbox("Show bezier surface points", ui_state["show_bezier_surface"])
    changed_show_normals, ui_state["show_bezier_normals"] = psim.Checkbox("Show bezier surface normals", ui_state["show_bezier_normals"])

    psim.Text("")
    psim.Text("MLS Surface")
    changed_show_mls, ui_state["show_mls_surface"] = psim.Checkbox("Show MLS surface", ui_state["show_mls_surface"])
    changed_show_mls_normals, ui_state["show_mls_normals"] = psim.Checkbox("Show MLS normals", ui_state["show_mls_normals"])
    changed_mls_radius, ui_state["mls_radius"] = psim.SliderFloat("MLS Radius", ui_state["mls_radius"], 0.01, radius_max)
    changed_mls_k, ui_state["mls_k"] = psim.SliderInt("MLS k", ui_state["mls_k"], 1, 10)

    if fileLoaded and psim.Button("Refresh grids"):
        m = ui_state["m"]
        n = ui_state["n"]
        radius = ui_state["radius"]
        bbox = sf.computeBoundingBox(ui_state["verts"])

        if ui_state["show_ground_grid"]:
            vs.draw_ground_grid(bbox, m, n)
        elif ps.has_curve_network("ground_grid"):
            ps.remove_curve_network("ground_grid")

        if ui_state["show_control_grid"]:
            grid_xy = sf.createGrid(bbox[0], bbox[1], bbox[2], bbox[3], m, n)
            z_values, normals = sf.approximate_grid_z(grid_xy, ui_state["verts"], ui_state["octree"], radius)
            vs.draw_control_grid(bbox, m, n, z_values)
        elif ps.has_curve_network("control_grid"):
            ps.remove_curve_network("control_grid")

        if ui_state["show_bezier_surface"]:
            grid_xy = sf.createGrid(bbox[0], bbox[1], bbox[2], bbox[3], m, n)
            z_values, normals = sf.approximate_grid_z(grid_xy, ui_state["verts"], ui_state["octree"], radius)
            control_points = sf.create_control_points(grid_xy, z_values, m, n)
            surface_points = sf.create_bezier_surface(control_points, ui_state["k"] * m, ui_state["k"] * n)
            if ui_state["show_bezier_normals"]:
                surface_points, normals = sf.create_bezier_surface_with_normals(control_points, ui_state["k"] * m, ui_state["k"] * n)
                vs.draw_bezier_surface(surface_points, normals)
            else:
                vs.draw_bezier_surface(surface_points)
        elif ps.has_point_cloud("bezier_surface"):
            ps.remove_point_cloud("bezier_surface")

    if fileLoaded and changed_show_ground:
        bbox = sf.computeBoundingBox(ui_state["verts"])
        if ui_state["show_ground_grid"]:
            vs.draw_ground_grid(bbox, ui_state["m"], ui_state["n"])
        elif ps.has_curve_network("ground_grid"):
            ps.remove_curve_network("ground_grid")

    if fileLoaded and changed_show_control:
        bbox = sf.computeBoundingBox(ui_state["verts"])
        if ui_state["show_control_grid"]:
            grid_xy = sf.createGrid(bbox[0], bbox[1], bbox[2], bbox[3], ui_state["m"], ui_state["n"])
            z_values, normals = sf.approximate_grid_z(grid_xy, ui_state["verts"], ui_state["octree"], ui_state["radius"])
            vs.draw_control_grid(bbox, ui_state["m"], ui_state["n"], z_values)
        elif ps.has_curve_network("control_grid"):
            ps.remove_curve_network("control_grid")

    if fileLoaded and changed_show_surface:
        bbox = sf.computeBoundingBox(ui_state["verts"])
        if ui_state["show_bezier_surface"]:
            grid_xy = sf.createGrid(bbox[0], bbox[1], bbox[2], bbox[3], ui_state["m"], ui_state["n"])
            z_values, normals = sf.approximate_grid_z(grid_xy, ui_state["verts"], ui_state["octree"], ui_state["radius"])
            control_points = sf.create_control_points(grid_xy, z_values, ui_state["m"], ui_state["n"])
            surface_points = sf.create_bezier_surface(control_points, ui_state["k"] * ui_state["m"], ui_state["k"] * ui_state["n"])
            if ui_state["show_bezier_normals"]:
                surface_points, normals = sf.create_bezier_surface_with_normals(control_points, ui_state["k"] * ui_state["m"], ui_state["k"] * ui_state["n"])
                vs.draw_bezier_surface(surface_points, normals)
            else:
                vs.draw_bezier_surface(surface_points)
        else:
            if ps.has_curve_network("surface_normals"):
                ps.remove_curve_network("surface_normals")
            if ps.has_surface_mesh("bezier_surface"):
                ps.remove_surface_mesh("bezier_surface")

    if fileLoaded and changed_show_normals:
        if ps.has_curve_network("surface_normals"):
            ps.remove_curve_network("surface_normals")

    if fileLoaded and changed_show_mls:
        bbox = sf.computeBoundingBox(ui_state["verts"])
        if ui_state["show_mls_surface"]:
            grid_xy = sf.createGrid(bbox[0], bbox[1], bbox[2], bbox[3], ui_state["mls_k"] * ui_state["m"], ui_state["mls_k"] * ui_state["n"])
            z_values, normals = sf.approximate_grid_z(grid_xy, ui_state["verts"], ui_state["octree"], ui_state["mls_radius"])
            control_points = sf.create_control_points(grid_xy, z_values, ui_state["mls_k"] * ui_state["m"], ui_state["mls_k"] * ui_state["n"])
            if not ui_state["show_mls_normals"]: normals = None
            vs.draw_mls_surface(control_points, normals)

        else:
            if ps.has_surface_mesh("mls_surface"):
                ps.remove_surface_mesh("mls_surface")

    if fileLoaded and changed_show_mls_normals:
        if ps.has_curve_network("mls_normals"):
            ps.remove_curve_network("mls_normals")

    
ps.init()
ps.set_up_dir('z_up')
ps.set_front_dir('y_front')
ps.set_user_callback(callback)
ps.show()