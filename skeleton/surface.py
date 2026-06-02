import numpy as np

def computeBoundingBox(points):
    xMin = np.min(points[:, 0])
    xMax = np.max(points[:, 0])
    yMin = np.min(points[:, 1])
    yMax = np.max(points[:, 1])
    zMin = np.min(points[:, 2])
    zMax = np.max(points[:, 2])
    
    return xMin, xMax, yMin, yMax, zMin, zMax

def createGrid(xMin, xMax, yMin, yMax, m, n):
    x = np.linspace(xMin, xMax, m)
    y = np.linspace(yMin, yMax, n)
    
    grid = []
    for yi in y:
        for xi in x:
            grid.append([xi, yi])

    return np.array(grid)

def wendland_weight(distance, radius):
    if distance > radius:
        return 0.0
    ww = ((1-(distance / radius))**4)*(4.0 * (distance / radius) + 1.0)
    return ww

def collect_neighbors_xy(grid_point, points, octree, radius):
    radius_indices = octree.radius_wrapper_xy(grid_point, radius)
    if len(radius_indices) >= 6:
        return radius_indices, False
    knn_indices = octree.knn_wrapper_xy(grid_point, 6)
    return knn_indices, True

def approximate_z_for_point(grid_point, points, octree, radius):
    indices, used_knn = collect_neighbors_xy(grid_point, points, octree, radius)

    neighbors = points[indices]
    coords = neighbors[:, :2]
    zs = neighbors[:, 2]
    diff = coords - grid_point
    distances = np.linalg.norm(diff, axis=1)
    
    support_radius = radius
    if used_knn:
        support_radius = max(support_radius, float(np.max(distances)))
    weights = np.array([wendland_weight(d, support_radius) for d in distances])

    if np.count_nonzero(weights) == 0:
        weights = np.ones_like(distances)

    x = coords[:, 0]
    y = coords[:, 1]
    A = np.column_stack([np.ones(len(x)), x, y, x**2, x * y, y**2])
    sqrt_w = np.sqrt(weights)
    Aw = A * sqrt_w[:, None]
    bw = zs * sqrt_w

    coeffs, _, _, _ = np.linalg.lstsq(Aw, bw, rcond=None) #NOTE: this solves WSL

    a,b,c,d,e,f = coeffs

    x0, y0 = grid_point
    query = np.array([1.0, x0, y0, x0**2, x0 * y0, y0**2])
    estimated_z = float(query.dot(coeffs))

    fx = b + 2 * d * x0 + e * y0
    fy = c + e * x0 + 2 * f * y0

    normal = np.array([-fx, -fy, 1.0])
    normal /= np.linalg.norm(normal)

    return estimated_z, normal

def approximate_grid_z(grid, points, octree, radius=0.0):
    approx = [approximate_z_for_point(point, points, octree, radius) for point in grid]
    z_values = [app[0] for app in approx]
    normals = [app[1] for app in approx]
    return np.array(z_values), np.array(normals) 
    
def create_control_points(grid, z_values, m, n):
    control_points = []
    for i in range(len(grid)):
        x, y = grid[i]
        z = z_values[i]
        control_points.append([x, y, z])

    return np.array(control_points).reshape(n, m, 3)

def de_casteljau(control_points, t):
    while len(control_points) > 1:
        control_points = (1 - t) * control_points[:-1] + t * control_points[1:]
    return control_points[0]

def evaluate_tensor_bezier(control_points, u, v):
    row_points = np.array([de_casteljau(control_points[i], u) for i in range(control_points.shape[0])])
    return de_casteljau(row_points, v)

def create_bezier_surface(control_points, km, kn):
    u_values = np.linspace(0.0, 1.0, km)
    v_values = np.linspace(0.0, 1.0, kn)
    
    surface_points = []
    for v in v_values:
        for u in u_values:
            surface_points.append(evaluate_tensor_bezier(control_points, u, v))
    return np.array(surface_points).reshape(kn, km, 3)

def create_bezier_surface_with_normals(control_points, km, kn):
    u_values = np.linspace(0.0, 1.0, km)
    v_values = np.linspace(0.0, 1.0, kn)
    
    surface_points = np.zeros((kn, km, 3))
    normals = np.zeros((kn, km, 3))
    for i, v in enumerate(v_values):
        for j, u in enumerate(u_values):
            point, normal = evaluate_bezier_tensor_with_normals(control_points, u, v)
            surface_points[i, j] = point
            normals[i, j] = normal
    return surface_points, normals

def evaluate_bezier_tensor_with_normals(control_points, u, v):
    #breakpoint()
    row_points = np.array([de_casteljau(control_points[i], u) for i in range(control_points.shape[0])])
    point = de_casteljau(row_points, v)
    
    tangent_u_rows = np.array([casteljau_derivative(control_points[i], u) for i in range(control_points.shape[0])])
    tangent_u = de_casteljau(tangent_u_rows, v)
    
    cols_points = control_points.transpose(1, 0, 2)
    tangent_v_cols = np.array([casteljau_derivative(cols_points[j], v) for j in range(cols_points.shape[0])])
    tangent_v = de_casteljau(tangent_v_cols, u)
    
    normal = np.cross(tangent_u, tangent_v)
    norm = np.linalg.norm(normal)
    if norm > 0:
        normal = normal / norm
        
    return point, normal

def casteljau_derivative(control_points, t):
    n = len(control_points) - 1
    derivative_control_points = n * (control_points[1:] - control_points[:-1])
    return de_casteljau(derivative_control_points, t)