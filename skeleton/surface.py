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

def collectNeighbors(gridPoint, octree, radius):
    x, y = gridPoint
    