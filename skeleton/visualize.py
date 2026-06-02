import polyscope as ps
import polyscope.imgui as psim
import numpy as np

def get_bounding_lines(center, half_size):
    corners = []
    for dx in [-half_size, half_size]:
        for dy in [-half_size, half_size]:
            for dz in [-half_size, half_size]:
                corners.append(center + np.array([dx, dy, dz]))

    corners = np.array(corners)
    
    edges = [
        [0,1], [0,2], [1,3], [2,3],
        [4,5], [4,6], [5,7], [6,7],
        [0,4], [1,5], [2,6], [3,7]
    ]

    return corners, edges

def draw_box_lines(all_nodes):
    curve_networks = []
    for i, node in enumerate(all_nodes):
        corners, edges = get_bounding_lines(node.center, node.half_size)
        curve_network = ps.register_curve_network(f'node_{i}', corners, edges)
        curve_network.set_color((1.0, 0.0, 0.0))
        curve_network.set_radius(0.001)
        curve_networks.append(curve_network)
    return curve_networks


def draw_bbox_from_bounds(bbox, name="bbox", color=(0.0, 1.0, 0.0), radius=0.001):
    xMin, xMax, yMin, yMax, zMin, zMax = bbox
    corners = np.array([
        [xMin, yMin, zMin], 
        [xMax, yMin, zMin],
        [xMin, yMax, zMin],
        [xMax, yMax, zMin],
        [xMin, yMin, zMax],
        [xMax, yMin, zMax],
        [xMin, yMax, zMax],
        [xMax, yMax, zMax]
    ])

    edges = [
        [0,1], [0,2], [1,3], [2,3],
        [4,5], [4,6], [5,7], [6,7],
        [0,4], [1,5], [2,6], [3,7]
    ]

    curve_network = ps.register_curve_network(name, corners, edges)
    curve_network.set_color(color)
    curve_network.set_radius(radius)
    return curve_network

#def draw_planes():
    

def show_pointcloud(verts):
    pointcloud = ps.register_point_cloud("my points", verts)
    return pointcloud

def show_mesh(verts, faces):
    ps.register_surface_mesh("my mesh", verts, faces, smooth_shade=True)
    
def draw_ground_grid(bbox, m, n): 
    xMin, xMax, yMin, yMax, _, _ = bbox
    x = np.linspace(xMin, xMax, m)
    y = np.linspace(yMin, yMax, n)

    nodes = []
    for yi in y:
        for xi in x:
            nodes.append([xi, yi, 0])
    nodes = np.array(nodes)

    edges = []
    for i in range(n):
        for j in range(m - 1):
            idx = i * m + j
            edges.append([idx, idx + 1])
            
    for i in range(n - 1):
        for j in range(m):
            idx = i * m + j
            edges.append([idx, idx + m])

    if ps.has_curve_network("ground_grid"):
        ps.remove_curve_network("ground_grid")

    curve_network = ps.register_curve_network("ground_grid", nodes, np.array(edges, dtype=int))
    curve_network.set_color((0.8, 0.2, 0.2))
    curve_network.set_radius(0.001)
    return curve_network

def draw_control_grid(bbox, m, n, z_values):
    xMin, xMax, yMin, yMax, _, _ = bbox
    x = np.linspace(xMin, xMax, m)
    y = np.linspace(yMin, yMax, n)

    nodes = []
    for yi in y:
        for xi in x:
            idx = len(nodes)
            z = float(z_values[idx]) if z_values is not None and len(z_values) == m * n else 0.0
            nodes.append([xi, yi, z])
    nodes = np.array(nodes)

    edges = []
    for i in range(n):
        for j in range(m - 1):
            idx = i * m + j
            edges.append([idx, idx + 1])
            
    for i in range(n - 1):
        for j in range(m):
            idx = i * m + j
            edges.append([idx, idx + m])

    if ps.has_curve_network("control_grid"):
        ps.remove_curve_network("control_grid")

    curve_network = ps.register_curve_network("control_grid", nodes, np.array(edges, dtype=int))
    curve_network.set_color((0.8, 0.2, 0.2))
    curve_network.set_radius(0.001)
    point_cloud = ps.register_point_cloud("control_points", nodes)
    point_cloud.set_color((0.8, 0.2, 0.2))
    return curve_network, point_cloud

def get_faces(n, m):
    faces = []
    for i in range(n - 1):
        for j in range(m - 1):
            idx = i * m + j
            faces.append([idx, idx + 1, idx + m])
            faces.append([idx + 1, idx + m + 1, idx + m])

    return np.array(faces)

def draw_bezier_surface(surface_points, normals=None):
    n, m, _ = surface_points.shape
    surface_nodes = surface_points.reshape(-1, 3)
    
    faces = get_faces(n, m)

    if ps.has_surface_mesh("bezier_surface"):
        ps.remove_surface_mesh("bezier_surface")
        
    mesh = ps.register_surface_mesh("bezier_surface", surface_nodes, faces)
    
    if normals is not None:
        flat_normals = normals.reshape(-1, 3)
        
        flat_normals = np.nan_to_num(flat_normals)
        
        arrow_len = 0.05
        all_nodes = np.zeros((2 * len(surface_nodes), 3))
        all_nodes[0::2] = surface_nodes
        all_nodes[1::2] = surface_nodes + flat_normals * arrow_len
        
        edges = np.array([[i*2, i*2 + 1] for i in range(len(surface_nodes))])
        
        if ps.has_curve_network("surface_normals"):
            ps.remove_curve_network("surface_normals")
            
        cn = ps.register_curve_network("surface_normals", all_nodes, edges)
        cn.set_color((1.0, 0.5, 0.0))
        cn.set_radius(0.001)

    mesh.set_color((0.4, 0.8, 0.5))
    mesh.set_smooth_shade(False)
    mesh.set_edge_width(1.0)
    mesh.set_edge_color((0.2, 0.2, 0.2))
    
    return mesh

def draw_mls_surface(surface_points, normals=None):
    n, m, _ = surface_points.shape
    surface_nodes = surface_points.reshape(-1, 3)

    faces = get_faces(n, m)

    surface = ps.register_surface_mesh("mls_surface", surface_nodes, faces)

    if normals is not None:
        flat_normals = normals.reshape(-1, 3)
        
        flat_normals = np.nan_to_num(flat_normals)
        
        arrow_len = 0.05
        all_nodes = np.zeros((2 * len(surface_nodes), 3))
        all_nodes[0::2] = surface_nodes
        all_nodes[1::2] = surface_nodes + flat_normals * arrow_len
        
        edges = np.array([[i*2, i*2 + 1] for i in range(len(surface_nodes))])
        
        if ps.has_curve_network("mls_normals"):
            ps.remove_curve_network("mls_normals")
            
        cn = ps.register_curve_network("mls_normals", all_nodes, edges)
        cn.set_color((1.0, 0.5, 0.0))
        cn.set_radius(0.001)

    return surface