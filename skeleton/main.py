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
    "n": 10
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

    if psim.Button("Load Off-file"):
        path = filedialog.askopenfilename(title="Select OFF file", filetypes=[("OFF files", "*.off")], initialdir=Path.cwd())
        load_off(path)
        
    global fileLoaded
    if fileLoaded and psim.Button("Show Bounding Box"):
        bbox = sf.computeBoundingBox(ui_state["verts"])
        vs.draw_bbox_from_bounds(bbox)
        
    changed_m, ui_state["m"] = psim.InputInt("m", ui_state["m"])
    changed_n, ui_state["n"] = psim.InputInt("n", ui_state["n"])  
    if fileLoaded and psim.Button("Reload grid"):
        m = ui_state["m"]
        n = ui_state["n"]
        bbox = sf.computeBoundingBox(ui_state["verts"])
        grid = sf.createGrid(bbox[0], bbox[1], bbox[2], bbox[3], m, n)
        ps.register_point_cloud("grid", np.hstack([grid, np.zeros((len(grid), 1))])) #NOTE: only temp display
    
ps.init()
ps.set_up_dir('z_up')
ps.set_front_dir('y_front')
ps.set_user_callback(callback)
ps.show()