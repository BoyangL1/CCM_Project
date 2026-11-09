"""A* translation of release ASTARPATH.m, with explicit edge-case fixes.

The public maze uses the release encoding (-1 blocked, >=0 open). States are
zero-based row-major. The original returns NODE count, including both endpoints.
Its unreachable-path and start-at-goal bugs are intentionally not propagated.
"""
from __future__ import annotations
import heapq
import math
import numpy as np


def path(maze: np.ndarray, start: int, goal: int = 33) -> list[int] | None:
    """Return shortest path including endpoints; None means unreachable.

    Match MATLAB's Euclidean float32 heuristic/F-score, column-major tie order,
    and west/north/south/east neighbor enumeration. Unit cardinal movement only.
    """
    maze = np.asarray(maze)
    if maze.ndim != 2:
        raise ValueError('maze must be two-dimensional')
    height, width = maze.shape
    n = height * width
    if not 0 <= start < n or not 0 <= goal < n:
        raise ValueError('start and goal must index the maze')
    if maze.flat[start] < 0 or maze.flat[goal] < 0:
        return None
    if start == goal:
        return [int(start)]
    gy, gx = divmod(goal, width)
    h = np.array([math.hypot(s % width-gx, s//width-gy) for s in range(n)], dtype=np.float32)
    gs = np.full(n, np.inf)
    fs = np.full(n, np.inf, dtype=np.float32)
    parent = np.full(n, -1, dtype=np.int64)
    closed = maze.reshape(-1) < 0
    gs[start] = 0
    fs[start] = h[start]
    sy, sx = divmod(start, width)
    pending = [(float(fs[start]), sx*height+sy, int(start))]
    while pending:
        f, _, current = heapq.heappop(pending)
        if closed[current] or f != float(fs[current]):
            continue
        if current == goal:
            route = [current]
            while route[-1] != start:
                route.append(int(parent[route[-1]]))
            return route[::-1]
        closed[current] = True
        cy, cx = divmod(current, width)
        for dy, dx in ((0,-1), (-1,0), (1,0), (0,1)):
            ny, nx = cy + dy, cx + dx
            if not (0 <= ny < height and 0 <= nx < width):
                continue
            neighbor = ny*width+nx
            tentative = gs[current]+1
            if closed[neighbor] or tentative >= gs[neighbor]:
                continue
            parent[neighbor] = current
            gs[neighbor] = tentative
            fs[neighbor] = np.float32(tentative + float(h[neighbor]))
            heapq.heappush(pending, (float(fs[neighbor]), nx*height+ny, neighbor))
    return None


def path_length(maze: np.ndarray, start: int, goal: int = 33) -> float:
    """Return NODE count like MATLAB ASTARPATH, or inf if unreachable."""
    route = path(maze, start, goal)
    return float(len(route)) if route is not None else float('inf')


def distance(maze: np.ndarray, start: int, goal: int = 33) -> float:
    """Return edge count: node count minus one, or inf if unreachable."""
    return path_length(maze, start, goal)-1
