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
    x0, y0 = grid_point
    query = np.array([1.0, x0, y0, x0**2, x0 * y0, y0**2])
    estimated_z = float(query.dot(coeffs))
    return estimated_z

def approximate_grid_z(grid, points, octree, radius=0.0):
    z_values = [approximate_z_for_point(point, points, octree, radius) for point in grid]
    return np.array(z_values)
    