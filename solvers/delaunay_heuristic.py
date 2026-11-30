import heapq
import itertools
import math
import time

import numpy as np
from scipy.spatial import Delaunay

try:
    from scipy.spatial import QhullError
except ImportError:
    from scipy.spatial.qhull import QhullError

from shapely import prepare
from shapely.geometry import LineString, Point, Polygon
from shapely.strtree import STRtree

RED, BLUE = 1, 0


def convex_hull(points):
    pts = sorted(set(points))
    if len(pts) <= 2:
        return pts

    def cross(o, a, b):
        return (a[0] - o[0]) * (b[1] - o[1]) - (a[1] - o[1]) * (b[0] - o[0])

    lower = []
    for p in pts:
        while len(lower) >= 2 and cross(lower[-2], lower[-1], p) <= 0:
            lower.pop()
        lower.append(p)
    upper = []
    for p in reversed(pts):
        while len(upper) >= 2 and cross(upper[-2], upper[-1], p) <= 0:
            upper.pop()
        upper.append(p)
    return lower[:-1] + upper[:-1]


def hull_geometry(vertices):
    if len(vertices) == 1:
        return Point(vertices[0])
    if len(vertices) == 2:
        return LineString(vertices)
    geom = Polygon(vertices)
    prepare(geom)
    return geom


def twice_area(vertices):
    n = len(vertices)
    if n < 3:
        return 0
    s = 0
    for i in range(n):
        x1, y1 = vertices[i]
        x2, y2 = vertices[(i + 1) % n]
        s += x1 * y2 - x2 * y1
    return abs(s)


class AABBIndex:
    __slots__ = ("xmin", "ymin", "xmax", "ymax", "alive", "size")

    def __init__(self, capacity):
        capacity = max(int(capacity), 16)
        self.xmin = np.empty(capacity)
        self.ymin = np.empty(capacity)
        self.xmax = np.empty(capacity)
        self.ymax = np.empty(capacity)
        self.alive = np.zeros(capacity, dtype=bool)
        self.size = 0

    def add(self, bounds):
        if self.size == self.alive.shape[0]:
            self._grow()
        i = self.size
        self.xmin[i], self.ymin[i] = bounds[0], bounds[1]
        self.xmax[i], self.ymax[i] = bounds[2], bounds[3]
        self.alive[i] = True
        self.size = i + 1
        return i

    def _grow(self):
        cap = self.alive.shape[0] * 2
        for name in ("xmin", "ymin", "xmax", "ymax"):
            old = getattr(self, name)
            new = np.empty(cap)
            new[: self.size] = old
            setattr(self, name, new)
        old = self.alive
        new = np.zeros(cap, dtype=bool)
        new[: self.size] = old
        self.alive = new

    def kill(self, i):
        self.alive[i] = False

    def candidates(self, bounds):
        """Ids of live islands whose AABB overlaps `bounds` (touching counts)."""
        n = self.size
        idx = np.flatnonzero(
            self.alive[:n]
            & (self.xmin[:n] <= bounds[2])
            & (self.xmax[:n] >= bounds[0])
            & (self.ymin[:n] <= bounds[3])
            & (self.ymax[:n] >= bounds[1])
        )
        return idx.tolist()


class Island:
    __slots__ = (
        "id",
        "color",
        "point_indices",
        "hull_coords",
        "geom",
        "bounds",
        "area2",
        "length",
        "rep_xy",
    )

    def __init__(self, island_id, color, point_indices, hull_coords, geom):
        self.id = island_id
        self.color = color
        self.point_indices = point_indices
        self.hull_coords = hull_coords
        self.geom = geom
        self.bounds = geom.bounds
        self.area2 = twice_area(hull_coords)
        self.length = geom.length
        self.rep_xy = hull_coords[0]


def delaunay_heuristic(points_array):
    start = time.perf_counter()

    points_array = np.asarray(points_array)
    n = len(points_array)
    if n == 0:
        return 0, [], 0.0

    xy = points_array[:, :2].astype(np.int64)
    colors = points_array[:, 2].astype(np.int8)
    if not np.isin(colors, (0, 1)).all():
        raise ValueError("colour values must be 0 or 1")
    pts = [tuple(p) for p in xy.tolist()]

    # --- Phase 1: initial islands + opposite-colour point trees
    point_geoms = [Point(p) for p in pts]
    idx0 = np.flatnonzero(colors == BLUE)
    idx1 = np.flatnonzero(colors == RED)
    point_trees = {
        BLUE: STRtree([point_geoms[i] for i in idx0]) if idx0.size else None,
        RED: STRtree([point_geoms[i] for i in idx1]) if idx1.size else None,
    }

    active_islands = {}
    aabb = AABBIndex(2 * n + 1)
    for i in range(n):
        isl = Island(i, int(colors[i]), {i}, [pts[i]], point_geoms[i])
        active_islands[i] = isl
        aabb.add(isl.bounds)

    # --- Phase 2: same-colour adjacency from the Delaunay graph
    edges = None
    if n >= 3:
        try:
            tri = Delaunay(xy)
        except QhullError:
            try:
                tri = Delaunay(xy, qhull_options="QJ")
            except QhullError:
                tri = None
        if tri is not None:
            s = tri.simplices
            raw = np.concatenate((s[:, [0, 1]], s[:, [1, 2]], s[:, [2, 0]]))
            raw = np.sort(raw.astype(np.int64), axis=1)
            raw = raw[raw[:, 0] != raw[:, 1]]
            codes = np.unique(raw[:, 0] * n + raw[:, 1])
            u_arr, v_arr = codes // n, codes % n
            keep = colors[u_arr] == colors[v_arr]
            edges = list(zip(u_arr[keep].tolist(), v_arr[keep].tolist()))

    if edges is None:
        edges = [
            (u, v)
            for u, v in itertools.combinations(range(n), 2)
            if colors[u] == colors[v]
        ]

    neighbors = {i: set() for i in range(n)}
    for u, v in edges:
        neighbors[u].add(v)
        neighbors[v].add(u)

    # --- Phase 3: priority queue
    pq = []  # (key, tick, id_lo, id_hi)
    tick = itertools.count()
    # Every pair ever queued (normalised lo < hi). Islands are immutable and
    # only ever grow, so a pair's priority never changes and a REJECTED pair
    # can never become legal later
    attempted = set()

    def push_pair(a_id, b_id):
        lo, hi = (a_id, b_id) if a_id < b_id else (b_id, a_id)
        if (lo, hi) in attempted:
            return
        attempted.add((lo, hi))
        A = active_islands.get(lo)
        B = active_islands.get(hi)
        if A is None or B is None:
            return
        ax, ay = A.rep_xy
        bx, by = B.rep_xy
        key = (
            -(A.area2 + B.area2),
            math.hypot(ax - bx, ay - by) - A.length - B.length,
        )
        heapq.heappush(pq, (key, next(tick), lo, hi))

    for u, v in edges:
        push_pair(u, v)

    # --- Phase 4: greedy merge loop
    next_island_id = n

    while pq:
        _, _, a_id, b_id = heapq.heappop(pq)

        A = active_islands.get(a_id)
        B = active_islands.get(b_id)
        if A is None or B is None:
            continue

        # hull(A ∪ B) == hull(vertices(A) ∪ vertices(B))
        # merge the few hull vertices, never the full point sets
        hull = convex_hull(A.hull_coords + B.hull_coords)
        merged_geom = hull_geometry(hull)

        # Validity 1: no opposite-colour point inside / on the merged hull
        opp = point_trees[1 - A.color]
        if opp is not None and opp.query(merged_geom, predicate="intersects").size > 0:
            continue

        # Validity 2: disjoint from every other active island
        mb = merged_geom.bounds
        blocker = None
        for cid in aabb.candidates(mb):
            if cid == a_id or cid == b_id:
                continue
            other = active_islands.get(cid)
            if other is None or not merged_geom.intersects(other.geom):
                continue
            blocker = other
            break

        if blocker is not None:
            # A blocking same-colour island is geometrically adjacent now
            if blocker.color == A.color and blocker.id not in neighbors[a_id]:
                neighbors[a_id].add(blocker.id)
                neighbors[blocker.id].add(a_id)
                push_pair(a_id, blocker.id)
            continue

        # Merge approved
        # Small-to-large union: both source islands die immediately,
        # so mutating the larger set in place is safe
        big, small = (A, B) if len(A.point_indices) >= len(B.point_indices) else (B, A)
        merged_indices = big.point_indices
        merged_indices |= small.point_indices

        c_id = next_island_id
        next_island_id += 1
        C = Island(c_id, A.color, merged_indices, hull, merged_geom)
        active_islands[c_id] = C
        aabb.add(C.bounds)
        del active_islands[a_id], active_islands[b_id]
        aabb.kill(a_id)
        aabb.kill(b_id)

        # Transfer adjacency to the new island and queue merge attempts
        merged_neighbors = (neighbors[a_id] | neighbors[b_id]) - {a_id, b_id}
        neighbors[c_id] = {m for m in merged_neighbors if m in active_islands}
        for m in neighbors[c_id]:
            links = neighbors[m]
            links.discard(a_id)
            links.discard(b_id)
            links.add(c_id)
            push_pair(c_id, m)

    # --- Phase 4.5: exhaustive safety-net pass
    def post_process_merge():
        """Try remaining same-colour pairs the adjacency graph never surfaced.
        Rejected pairs are remembered in `attempted`."""
        nonlocal next_island_id

        while True:
            snapshot = list(active_islands.values())
            merged_any = False
            for i in range(len(snapshot)):
                A = snapshot[i]
                if A.id not in active_islands:
                    continue
                for j in range(i + 1, len(snapshot)):
                    B = snapshot[j]
                    if B.id not in active_islands:
                        continue
                    if A.color != B.color:
                        continue
                    lo, hi = (A.id, B.id) if A.id < B.id else (B.id, A.id)
                    if (lo, hi) in attempted:
                        continue
                    attempted.add((lo, hi))

                    hull = convex_hull(A.hull_coords + B.hull_coords)
                    merged_geom = hull_geometry(hull)

                    opp = point_trees[1 - A.color]
                    if (
                        opp is not None
                        and opp.query(merged_geom, predicate="intersects").size > 0
                    ):
                        continue

                    ok = True
                    for cid in aabb.candidates(merged_geom.bounds):
                        if cid == A.id or cid == B.id:
                            continue
                        other = active_islands.get(cid)
                        if other is None or not merged_geom.intersects(other.geom):
                            continue
                        ok = False
                        break
                    if not ok:
                        continue

                    big, small = (
                        (A, B)
                        if len(A.point_indices) >= len(B.point_indices)
                        else (B, A)
                    )
                    merged_indices = big.point_indices
                    merged_indices |= small.point_indices

                    c_id = next_island_id
                    next_island_id += 1
                    C = Island(c_id, A.color, merged_indices, hull, merged_geom)
                    active_islands[c_id] = C
                    aabb.add(C.bounds)
                    del active_islands[A.id], active_islands[B.id]
                    aabb.kill(A.id)
                    aabb.kill(B.id)

                    snapshot[i] = C
                    A = C
                    merged_any = True
            if not merged_any:
                return

    post_process_merge()

    # --- Phase 5: extraction
    formatted_islands = [
        {
            "color": "red" if isl.color == RED else "blue",
            "indices": sorted(isl.point_indices),
            "hull": list(isl.hull_coords),
        }
        for isl in active_islands.values()
    ]

    return len(formatted_islands), formatted_islands, time.perf_counter() - start
