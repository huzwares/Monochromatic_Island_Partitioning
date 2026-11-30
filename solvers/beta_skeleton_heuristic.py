import heapq
import time

import numpy as np

_AUGMENT_MIN_CAPACITY = 64
_SKELETON_ROW_BLOCK = 256
_SKELETON_DENSE_WITNESSES = 64
_AUG_WINDOW_MIN = 32
_AUG_WINDOW_MAX = 512


class DSU:
    __slots__ = ("parent", "size")

    def __init__(self, n: int):
        self.parent = list(range(n))
        self.size = [1] * n

    def find(self, x: int) -> int:
        p, root = self.parent, x
        while p[root] != root:
            root = p[root]
        while p[x] != root:
            p[x], x = root, p[x]
        return root

    def union(self, a: int, b: int) -> bool:
        ra, rb = self.find(a), self.find(b)
        if ra == rb:
            return False
        if self.size[ra] < self.size[rb]:
            ra, rb = rb, ra
        self.parent[rb] = ra
        self.size[ra] += self.size[rb]
        return True



def vec_cross_product(p1: np.ndarray, p2: np.ndarray, p3: np.ndarray) -> int:
    """Calculates the 2D cross product of vectors (p2 - p1) and (p3 - p1).
    > 0 if O -> A -> B is a counter-clockwise (left) turn.
    < 0 if O -> A -> B is a clockwise (right) turn.
    = 0 if O, A, B are collinear.
    """
    return (p2[0] - p1[0]) * (p3[1] - p1[1]) - (p2[1] - p1[1]) * (p3[0] - p1[0])


def convex_hull(points) -> list:
    """Computes the 2D convex hull of a set of points using Andrew's Monotone Chain algorithm."""
    pts = sorted(set(points))
    if len(pts) <= 1:
        return pts[:]

    lower = []
    for p in pts:
        while len(lower) >= 2 and vec_cross_product(lower[-2], lower[-1], p) < 0:
            lower.pop()
        lower.append(p)
    upper = []
    for p in reversed(pts):
        while len(upper) >= 2 and vec_cross_product(upper[-2], upper[-1], p) < 0:
            upper.pop()
        upper.append(p)
    return lower[:-1] + upper[:-1]


def point_on_line_segment_bounding_box(
    p: np.ndarray, q: np.ndarray, r: np.ndarray
) -> bool:
    """Checks if point 'r' lies within the bounding box defined by line segment 'pq'."""
    return min(p[0], q[0]) <= r[0] <= max(p[0], q[0]) and min(p[1], q[1]) <= r[
        1
    ] <= max(p[1], q[1])


def line_segments_intersect(
    p1: np.ndarray, p2: np.ndarray, q1: np.ndarray, q2: np.ndarray
) -> bool:
    """Determines whether line segment p1-p2 intersects line segment q1-q2."""
    d1 = vec_cross_product(q1, q2, p1)
    d2 = vec_cross_product(q1, q2, p2)
    d3 = vec_cross_product(p1, p2, q1)
    d4 = vec_cross_product(p1, p2, q2)

    if ((d1 > 0 and d2 < 0) or (d1 < 0 and d2 > 0)) and (
        (d3 > 0 and d4 < 0) or (d3 < 0 and d4 > 0)
    ):
        return True

    if d1 == 0 and point_on_line_segment_bounding_box(q1, q2, p1):
        return True
    if d2 == 0 and point_on_line_segment_bounding_box(q1, q2, p2):
        return True
    if d3 == 0 and point_on_line_segment_bounding_box(p1, p2, q1):
        return True
    return d4 == 0 and point_on_line_segment_bounding_box(p1, p2, q2)


def line_segments_intersect_batch(
    p1: np.ndarray,
    p2: np.ndarray,
    q1: np.ndarray,
    q2: np.ndarray,
    exclude_shared_endpoints: bool = False,
) -> np.ndarray:
    """Vectorized segment intersection test."""
    p1 = np.asarray(p1, dtype=int)
    p2 = np.asarray(p2, dtype=int)
    q1 = np.asarray(q1, dtype=int)
    q2 = np.asarray(q2, dtype=int)

    if p1.ndim == 1:
        p1 = p1[None, :]
    if p2.ndim == 1:
        p2 = p2[None, :]
    if q1.ndim == 1:
        q1 = q1[None, :]
    if q2.ndim == 1:
        q2 = q2[None, :]

    a = p1[:, None, :]
    b = p2[:, None, :]
    c = q1[None, :, :]
    d = q2[None, :, :]

    ab = b - a
    cd = d - c

    d1 = ab[..., 0] * (c - a)[..., 1] - ab[..., 1] * (c - a)[..., 0]
    d2 = ab[..., 0] * (d - a)[..., 1] - ab[..., 1] * (d - a)[..., 0]
    d3 = cd[..., 0] * (a - c)[..., 1] - cd[..., 1] * (a - c)[..., 0]
    d4 = cd[..., 0] * (b - c)[..., 1] - cd[..., 1] * (b - c)[..., 0]

    intersects = (((d1 > 0) & (d2 < 0)) | ((d1 < 0) & (d2 > 0))) & (
        ((d3 > 0) & (d4 < 0)) | ((d3 < 0) & (d4 > 0))
    )

    # Is p1 (a) on segment q1-q2 (c-d)?
    p1_on_q = (
        (d3 == 0)
        & (np.minimum(c[..., 0], d[..., 0]) <= a[..., 0])
        & (a[..., 0] <= np.maximum(c[..., 0], d[..., 0]))
        & (np.minimum(c[..., 1], d[..., 1]) <= a[..., 1])
        & (a[..., 1] <= np.maximum(c[..., 1], d[..., 1]))
    )

    # Is p2 (b) on segment q1-q2 (c-d)?
    p2_on_q = (
        (d4 == 0)
        & (np.minimum(c[..., 0], d[..., 0]) <= b[..., 0])
        & (b[..., 0] <= np.maximum(c[..., 0], d[..., 0]))
        & (np.minimum(c[..., 1], d[..., 1]) <= b[..., 1])
        & (b[..., 1] <= np.maximum(c[..., 1], d[..., 1]))
    )

    # Is q1 (c) on segment p1-p2 (a-b)?
    q1_on_p = (
        (d1 == 0)
        & (np.minimum(a[..., 0], b[..., 0]) <= c[..., 0])
        & (c[..., 0] <= np.maximum(a[..., 0], b[..., 0]))
        & (np.minimum(a[..., 1], b[..., 1]) <= c[..., 1])
        & (c[..., 1] <= np.maximum(a[..., 1], b[..., 1]))
    )

    # Is q2 (d) on segment p1-p2 (a-b)?
    q2_on_p = (
        (d2 == 0)
        & (np.minimum(a[..., 0], b[..., 0]) <= d[..., 0])
        & (d[..., 0] <= np.maximum(a[..., 0], b[..., 0]))
        & (np.minimum(a[..., 1], b[..., 1]) <= d[..., 1])
        & (d[..., 1] <= np.maximum(a[..., 1], b[..., 1]))
    )

    intersects |= p1_on_q | p2_on_q | q1_on_p | q2_on_p

    if exclude_shared_endpoints:
        shared = (
            np.all(a == c, axis=-1)
            | np.all(a == d, axis=-1)
            | np.all(b == c, axis=-1)
            | np.all(b == d, axis=-1)
        )
        intersects &= ~shared

    return intersects


def points_in_convex_polygon_batch(poly, points):
    """Vectorized equivalent of point_in_convex_polygon for many points."""
    pts = np.asarray(points)
    if len(pts) == 0:
        return np.zeros(0, dtype=bool)
    poly_arr = np.asarray(poly)
    m = len(poly_arr)
    if m == 0:
        return np.zeros(len(pts), dtype=bool)
    if m == 1:
        return np.all(pts == poly_arr[0], axis=1)
    if m == 2:
        a, b = poly_arr
        rel = pts - a
        edge = b - a
        cross = edge[0] * rel[:, 1] - edge[1] * rel[:, 0]
        collinear = cross == 0
        in_box = (
            (pts[:, 0] >= min(a[0], b[0]))
            & (pts[:, 0] <= max(a[0], b[0]))
            & (pts[:, 1] >= min(a[1], b[1]))
            & (pts[:, 1] <= max(a[1], b[1]))
        )
        return collinear & in_box

    a = poly_arr
    b = np.roll(poly_arr, -1, axis=0)
    edge = b - a
    rel = pts[:, None, :] - a[None, :, :]
    cross = edge[None, :, 0] * rel[:, :, 1] - edge[None, :, 1] * rel[:, :, 0]
    has_positive = np.any(cross > 0, axis=1)
    has_negative = np.any(cross < 0, axis=1)
    return ~(has_positive & has_negative)


def point_in_convex_polygon(poly, p) -> bool:
    """Checks if a point 'p' lies inside or on the boundary of a convex polygon."""
    if not poly:
        return False
    if len(poly) == 1:
        return poly[0][0] == p[0] and poly[0][1] == p[1]
    if len(poly) == 2:
        a, b = poly
        return vec_cross_product(a, b, p) == 0 and point_on_line_segment_bounding_box(
            a, b, p
        )

    has_positive, has_negative = False, False
    for i in range(len(poly)):
        a = poly[i]
        b = poly[(i + 1) % len(poly)]
        cross = vec_cross_product(a, b, p)
        if cross > 0:
            has_positive = True
        elif cross < 0:
            has_negative = True

        if has_positive and has_negative:
            return False
    return True


def polygons_intersect(poly1, poly2) -> bool:
    """Checks whether two convex polygons intersect in 2D space."""
    if not poly1 or not poly2:
        return False

    min1_x = min(p[0] for p in poly1)
    max1_x = max(p[0] for p in poly1)
    min1_y = min(p[1] for p in poly1)
    max1_y = max(p[1] for p in poly1)

    min2_x = min(p[0] for p in poly2)
    max2_x = max(p[0] for p in poly2)
    min2_y = min(p[1] for p in poly2)
    max2_y = max(p[1] for p in poly2)

    if max1_x < min2_x or max2_x < min1_x or max1_y < min2_y or max2_y < min1_y:
        return False

    L1, L2 = len(poly1), len(poly2)
    if L1 >= 2 and L2 >= 2:
        for i in range(L1):
            a = poly1[i]
            b = poly1[(i + 1) % L1]
            for j in range(L2):
                c = poly2[j]
                d = poly2[(j + 1) % L2]
                if line_segments_intersect(a, b, c, d):
                    return True

    if point_in_convex_polygon(poly1, poly2[0]):
        return True
    return point_in_convex_polygon(poly2, poly1[0])


def edges_intersect(e1: tuple, e2: tuple, pts: np.ndarray) -> bool:
    u1, v1 = e1
    u2, v2 = e2
    if u1 == u2 or u1 == v2 or v1 == u2 or v1 == v2:
        return False
    return line_segments_intersect(pts[u1], pts[v1], pts[u2], pts[v2])


def _build_cross_map(edges, points) -> list[set]:
    if len(edges) < 2:
        return [set() for _ in edges]

    E = np.asarray(edges, dtype=np.int64)
    P1 = points[E[:, 0]]
    P2 = points[E[:, 1]]

    e0x = np.minimum(P1[:, 0], P2[:, 0])
    e1x = np.maximum(P1[:, 0], P2[:, 0])
    e0y = np.minimum(P1[:, 1], P2[:, 1])
    e1y = np.maximum(P1[:, 1], P2[:, 1])

    cross_map = [set() for _ in range(len(E))]
    for i in range(len(E) - 1):
        lo = i + 1
        ov = (
            (e1x[i] >= e0x[lo:])
            & (e1x[lo:] >= e0x[i])
            & (e1y[i] >= e0y[lo:])
            & (e1y[lo:] >= e0y[i])
        )
        cand = np.flatnonzero(ov)
        if cand.size == 0:
            continue
        js = cand + lo
        u1, v1 = E[i]
        shares = (
            (E[js, 0] == u1) | (E[js, 0] == v1) | (E[js, 1] == u1) | (E[js, 1] == v1)
        )
        js = js[~shares]
        if js.size == 0:
            continue
        hit = line_segments_intersect_batch(P1[i], P2[i], P1[js], P2[js]).ravel()
        for t in np.flatnonzero(hit):
            j = int(js[t])
            cross_map[i].add(j)
            cross_map[j].add(i)
    return cross_map


def compute_beta_skeleton(points: np.ndarray, beta: float) -> list[tuple[int, int]]:
    if not (0.0 < beta <= 1.0):
        raise ValueError(f"beta must be in (0, 1], got {beta}")

    n = len(points)
    if n < 2:
        return []

    pts = np.asarray(points, dtype=float)
    t = 1.0 - beta**2

    if n:
        span = float(pts[:, 0].max() - pts[:, 0].min())
        span = max(span, float(pts[:, 1].max() - pts[:, 1].min()))
    else:
        span = 0.0
    if 2.0 * span * span <= 2.0**24:
        FDT = np.float32
    else:
        FDT = np.float64
    pxf = pts.astype(FDT)

    dead = np.zeros((n, n), dtype=bool)
    total_pairs = n * (n - 1) // 2

    R = _SKELETON_ROW_BLOCK
    K0 = min(n, _SKELETON_DENSE_WITNESSES)
    k_start = 0
    for k in range(K0):
        Ak = pxf - pxf[k]
        dx = pts[:, 0] - pts[k, 0]
        dy = pts[:, 1] - pts[k, 1]
        a = dx * dx + dy * dy
        for r0 in range(0, n, R):
            r1 = min(r0 + R, n)
            dot = Ak[r0:r1] @ Ak[r0:].T
            d64 = dot.astype(np.float64)
            ab = a[r0:r1, None] * a[None, r0:]
            blk = (dot < 0) & (d64 * d64 > t * ab) & (ab > 0)
            dead[r0:r1, r0:] |= blk
        k_start = k + 1
        if (k + 1) % 8 == 0 and k + 1 < n:
            alive_est = total_pairs - np.count_nonzero(dead) // 2
            if alive_est <= 4 * n:
                break

    iu = np.triu_indices(n, 1)
    alive_mask = ~dead[iu]
    I = iu[0][alive_mask]
    J = iu[1][alive_mask]

    px = pts[:, 0]
    py = pts[:, 1]
    for k in range(k_start, n):
        if I.size == 0:
            break
        pkx = pts[k, 0]
        pky = pts[k, 1]
        dxi = px[I] - pkx
        dyi = py[I] - pky
        dxj = px[J] - pkx
        dyj = py[J] - pky
        dot = dxi * dxj + dyi * dyj
        ai = dxi * dxi + dyi * dyi
        aj = dxj * dxj + dyj * dyj
        ab = ai * aj
        blk = (dot < 0) & (dot * dot > t * ab) & (ab > 0)
        if blk.any():
            keep = ~blk
            I = I[keep]
            J = J[keep]

    return [(int(i), int(j)) for i, j in zip(I.tolist(), J.tolist())]


def greedy_planar_heuristic(
    points: np.ndarray, initial_edges: list[tuple[int, int]]
) -> list[tuple[int, int]]:
    E = list(initial_edges)
    E_prime = []
    dsu = DSU(len(points))

    cross_map = _build_cross_map(E, points)
    active = set(range(len(E)))
    counts = [len(cross_map[i]) for i in range(len(E))]

    def _drop(removed):
        for r in removed:
            for x in cross_map[r]:
                if x in active:
                    counts[x] -= 1

    while active:
        invalid = {i for i in active if dsu.find(E[i][0]) == dsu.find(E[i][1])}
        active -= invalid
        if invalid:
            _drop(invalid)
        if not active:
            break

        best_idx = min(active, key=lambda i: counts[i])
        best_edge = E[best_idx]
        E_prime.append(best_edge)
        dsu.union(best_edge[0], best_edge[1])

        conflicts = (cross_map[best_idx] & active) | {best_idx}
        active -= conflicts
        _drop(conflicts)

    return E_prime


def augment_planar_graph(
    points: np.ndarray,
    colors: np.ndarray,
    existing_edges: list[tuple[int, int]],
):
    points = np.asarray(points, dtype=np.int64)
    colors = np.asarray(colors, dtype=np.int64)
    n = len(points)

    i_idx, j_idx = np.triu_indices(n, k=1)
    same_color = colors[i_idx] == colors[j_idx]
    if existing_edges:
        ekeys = np.asarray(
            [min(int(u), int(v)) * n + max(int(u), int(v)) for u, v in existing_edges],
            dtype=np.int64,
        )
        not_existing = ~np.isin(i_idx * n + j_idx, ekeys)
    else:
        not_existing = np.ones(len(i_idx), dtype=bool)

    keep = same_color & not_existing

    i_idx = i_idx[keep]
    j_idx = j_idx[keep]

    if len(i_idx) == 0:
        return list(existing_edges)

    delta = points[i_idx, :2] - points[j_idx, :2]
    dist2 = np.einsum("ij,ij->i", delta, delta)

    order = np.argsort(dist2, kind="stable")
    candidate_edges = [(int(i_idx[k]), int(j_idx[k])) for k in order]

    px = points[:, 0]
    py = points[:, 1]
    if n:
        fits = (
            int(px.max()) <= np.iinfo(np.int32).max
            and int(px.min()) >= np.iinfo(np.int32).min
            and int(py.max()) <= np.iinfo(np.int32).max
            and int(py.min()) >= np.iinfo(np.int32).min
        )
        CDT = np.int32 if fits else np.int64
    else:
        CDT = np.int64
    px_c = px.astype(CDT)
    py_c = py.astype(CDT)

    cap = max(_AUGMENT_MIN_CAPACITY, len(existing_edges))
    active = np.empty((cap, 2), dtype=np.int64)
    active_aabbs = np.empty((cap, 4), dtype=CDT)
    n_active = 0

    def _push(u: int, v: int) -> None:
        nonlocal cap, active, active_aabbs, n_active
        if n_active == cap:
            cap *= 2
            new_active = np.empty((cap, 2), dtype=np.int64)
            new_active[:n_active] = active[:n_active]
            active = new_active
            new_aabbs = np.empty((cap, 4), dtype=CDT)
            new_aabbs[:n_active] = active_aabbs[:n_active]
            active_aabbs = new_aabbs
        p1 = points[u, :2]
        p2 = points[v, :2]
        active[n_active] = (u, v)
        active_aabbs[n_active] = (
            min(p1[0], p2[0]),
            max(p1[0], p2[0]),
            min(p1[1], p2[1]),
            max(p1[1], p2[1]),
        )
        n_active += 1

    def _decide_exact(u: int, v: int) -> bool:
        if n_active == 0:
            _push(u, v)
            return True
        seg = active[:n_active]

        endpoint_shared = (
            (seg[:, 0] == u) | (seg[:, 0] == v) | (seg[:, 1] == u) | (seg[:, 1] == v)
        )
        test_mask = ~endpoint_shared
        if not np.any(test_mask):
            _push(u, v)
            return True

        p1 = points[u, :2]
        p2 = points[v, :2]
        cx_min, cx_max = min(p1[0], p2[0]), max(p1[0], p2[0])
        cy_min, cy_max = min(p1[1], p2[1]), max(p1[1], p2[1])

        a = active_aabbs[:n_active][test_mask]
        bbox_overlap = (
            (cx_max >= a[:, 0])
            & (a[:, 1] >= cx_min)
            & (cy_max >= a[:, 2])
            & (a[:, 3] >= cy_min)
        )
        if not np.any(bbox_overlap):
            _push(u, v)
            return True

        test_edges = seg[test_mask][bbox_overlap]

        intersects = line_segments_intersect_batch(
            p1,
            p2,
            points[test_edges[:, 0], :2],
            points[test_edges[:, 1], :2],
            exclude_shared_endpoints=False,
        )

        if not np.any(intersects):
            _push(u, v)
            return True
        return False

    total = len(candidate_edges)
    pos = 0
    W = _AUG_WINDOW_MIN
    for u, v in existing_edges:
        _push(int(u), int(v))
    while pos < total:
        if n_active == 0:
            u, v = candidate_edges[pos]
            _push(u, v)
            pos += 1
            continue

        S = n_active
        block = candidate_edges[pos : pos + W]
        B = len(block)
        base = pos
        pos += B

        cu = np.fromiter((e[0] for e in block), dtype=np.int64, count=B)
        cv = np.fromiter((e[1] for e in block), dtype=np.int64, count=B)
        ux = px_c[cu]
        uy = py_c[cu]
        vx = px_c[cv]
        vy = py_c[cv]
        bx0 = np.minimum(ux, vx)
        bx1 = np.maximum(ux, vx)
        by0 = np.minimum(uy, vy)
        by1 = np.maximum(uy, vy)

        sab = active_aabbs[:S]
        overlap = (
            (bx1[:, None] >= sab[None, :, 0])
            & (sab[None, :, 1] >= bx0[:, None])
            & (by1[:, None] >= sab[None, :, 2])
            & (sab[None, :, 3] >= by0[:, None])
        )
        flat = np.flatnonzero(overlap)

        rej = np.zeros(B, dtype=bool)
        degen: dict[int, list[int]] = {}
        if flat.size:
            mi = flat // S
            ei = flat - mi * S
            su = active[:S][ei, 0]
            sv = active[:S][ei, 1]
            keep_pair = (
                (su != cu[mi]) & (su != cv[mi]) & (sv != cu[mi]) & (sv != cv[mi])
            )
            mi = mi[keep_pair]
            ei = ei[keep_pair]
            su = su[keep_pair]
            sv = sv[keep_pair]
            if mi.size:
                ax1 = px[cu[mi]]
                ay1 = py[cu[mi]]
                ax2 = px[cv[mi]]
                ay2 = py[cv[mi]]
                ex1 = px[su]
                ey1 = py[su]
                ex2 = px[sv]
                ey2 = py[sv]

                d1 = (ex2 - ex1) * (ay1 - ey1) - (ey2 - ey1) * (ax1 - ex1)
                d2 = (ex2 - ex1) * (ay2 - ey1) - (ey2 - ey1) * (ax2 - ex1)
                d3 = (ax2 - ax1) * (ey1 - ay1) - (ay2 - ay1) * (ex1 - ax1)
                d4 = (ax2 - ax1) * (ey2 - ay1) - (ay2 - ay1) * (ex2 - ax1)

                proper = (((d1 > 0) & (d2 < 0)) | ((d1 < 0) & (d2 > 0))) & (
                    ((d3 > 0) & (d4 < 0)) | ((d3 < 0) & (d4 > 0))
                )

                on1 = (
                    (d1 == 0)
                    & (np.minimum(ex1, ex2) <= ax1)
                    & (ax1 <= np.maximum(ex1, ex2))
                    & (np.minimum(ey1, ey2) <= ay1)
                    & (ay1 <= np.maximum(ey1, ey2))
                )
                on2 = (
                    (d2 == 0)
                    & (np.minimum(ex1, ex2) <= ax2)
                    & (ax2 <= np.maximum(ex1, ex2))
                    & (np.minimum(ey1, ey2) <= ay2)
                    & (ay2 <= np.maximum(ey1, ey2))
                )
                on3 = (
                    (d3 == 0)
                    & (np.minimum(ax1, ax2) <= ex1)
                    & (ex1 <= np.maximum(ax1, ax2))
                    & (np.minimum(ay1, ay2) <= ey1)
                    & (ey1 <= np.maximum(ay1, ay2))
                )
                on4 = (
                    (d4 == 0)
                    & (np.minimum(ax1, ax2) <= ex2)
                    & (ex2 <= np.maximum(ax1, ax2))
                    & (np.minimum(ay1, ay2) <= ey2)
                    & (ey2 <= np.maximum(ay1, ay2))
                )

                hit = proper | on1 | on2 | on3 | on4
                if proper.any():
                    rej[mi[proper]] = True
                touch = hit & ~proper
                if touch.any():
                    for a_, b_ in zip(mi[touch].tolist(), ei[touch].tolist()):
                        degen.setdefault(a_, []).append(b_)

        rej_l = rej.tolist()
        ended_accept = False
        for m in range(B):
            if rej_l[m]:
                continue
            if m in degen:
                if _decide_exact(*block[m]):
                    pos = base + m + 1
                    W = _AUG_WINDOW_MIN
                    ended_accept = True
                    break
                continue
            _push(*block[m])
            pos = base + m + 1
            W = _AUG_WINDOW_MIN
            ended_accept = True
            break
        if not ended_accept:
            W = min(W * 2, _AUG_WINDOW_MAX)

    return [(int(u), int(v)) for u, v in active[:n_active]]


def get_faces(points, edges):
    if not edges:
        return []

    pts = np.asarray(points)
    adj = {}
    for u, v in edges:
        adj.setdefault(u, []).append(v)
        adj.setdefault(v, []).append(u)

    pos = {}
    for u, value in adj.items():
        nbrs = value
        ang = np.arctan2(pts[nbrs, 1] - pts[u, 1], pts[nbrs, 0] - pts[u, 0])
        adj[u] = [nbrs[k] for k in np.argsort(ang, kind="stable")]
        pos[u] = {v: i for i, v in enumerate(adj[u])}

    visited, faces = set(), []
    for u, value in adj.items():
        for v in value:
            if (u, v) in visited:
                continue
            cycle, curr = [], (u, v)
            while curr not in visited:
                visited.add(curr)
                cycle.append(curr[0])
                curr_u, curr_v = curr
                idx = pos[curr_v][curr_u]
                next_v = adj[curr_v][(idx - 1) % len(adj[curr_v])]
                curr = (curr_v, next_v)
            faces.append(cycle)

    valid_faces = []
    for f in faces:
        if len(f) < 3:
            continue
        x = pts[f, 0]
        y = pts[f, 1]
        area = int(np.dot(x, np.roll(y, -1)) - np.dot(y, np.roll(x, -1)))
        if area > 0:
            valid_faces.append(f)

    return valid_faces


def merge_decomposition_faces(pts, colors, faces):
    pts = np.asarray(pts, dtype=np.int64)
    colors = np.asarray(colors, dtype=np.int64)
    N = len(pts)

    assigned = set()
    clusters = []

    px = pts[:, 0]
    py = pts[:, 1]
    pxl = px.tolist()
    pyl = py.tolist()
    if N:
        gx_min, gx_max = int(px.min()), int(px.max())
        gy_min, gy_max = int(py.min()), int(py.max())
        _cell = max(
            1, int((((gx_max - gx_min + 1) * (gy_max - gy_min + 1)) ** 0.5) / (N**0.5))
        )
        cells_x = (gx_max - gx_min) // _cell + 1
        cells_y = (gy_max - gy_min) // _cell + 1
        grid: dict[tuple[int, int], list[int]] = {}
        for i in range(N):
            key = (
                int((pxl[i] - gx_min) // _cell),
                int((pyl[i] - gy_min) // _cell),
            )
            grid.setdefault(key, []).append(i)
    else:
        _cell = 1
        cells_x = cells_y = 1
        gx_min = gy_min = 0
        grid = {}

    def grid_query(x0, y0, x1, y1):
        """Indices of points with x0<=x<=x1, y0<=y<=y1 (exact bounds check)."""
        if N == 0:
            return []
        ix0 = max(0, (x0 - gx_min) // _cell)
        iy0 = max(0, (y0 - gy_min) // _cell)
        ix1 = (x1 - gx_min) // _cell
        iy1 = (y1 - gy_min) // _cell
        if ix1 < 0 or iy1 < 0:
            return []
        ix1 = min(ix1, cells_x - 1)
        iy1 = min(iy1, cells_y - 1)
        res = []
        if (ix1 - ix0 + 1) * (iy1 - iy0 + 1) > len(grid):
            for (gx, gy), lst in grid.items():
                if ix0 <= gx <= ix1 and iy0 <= gy <= iy1:
                    for i in lst:
                        if x0 <= pxl[i] <= x1 and y0 <= pyl[i] <= y1:
                            res.append(i)
        else:
            for gx in range(ix0, ix1 + 1):
                for gy in range(iy0, iy1 + 1):
                    lst = grid.get((gx, gy))
                    if lst:
                        for i in lst:
                            if x0 <= pxl[i] <= x1 and y0 <= pyl[i] <= y1:
                                res.append(i)
        return res

    for f in faces:
        c = set(f)
        idx = np.fromiter(c, dtype=int, count=len(c))
        p = pts[idx, :2]
        invalid = False
        if N > len(c):
            x0 = int(p[:, 0].min())
            x1 = int(p[:, 0].max())
            y0 = int(p[:, 1].min())
            y1 = int(p[:, 1].max())
            cand = [i for i in grid_query(x0, y0, x1, y1) if i not in c]
            if cand:
                hull = convex_hull([tuple(q) for q in p])
                if np.any(points_in_convex_polygon_batch(hull, pts[cand, :2])):
                    invalid = True
        if not invalid:
            clusters.append(c)
            assigned.update(c)

    for i in range(N):
        if i not in assigned:
            clusters.append({i})

    def _geometry(c):
        idx = np.fromiter(c, dtype=int, count=len(c))
        p = pts[idx, :2]
        hull = convex_hull([tuple(q) for q in p])
        aabb = (
            int(p[:, 0].min()),
            int(p[:, 0].max()),
            int(p[:, 1].min()),
            int(p[:, 1].max()),
        )
        sum_xy = np.sum(p, axis=0)
        count = len(idx)
        centroid = sum_xy / count
        return hull, aabb, centroid, sum_xy, count

    def outside_points_inside(hull, aabb, merged):
        x0, x1, y0, y1 = aabb
        cand = [i for i in grid_query(x0, y0, x1, y1) if i not in merged]
        if not cand:
            return False
        return bool(np.any(points_in_convex_polygon_batch(hull, pts[cand, :2])))

    m0 = len(clusters)
    aabb_cap = max(64, 2 * m0)
    cluster_aabbs_arr = np.zeros((aabb_cap, 4), dtype=np.int64)
    cluster_hulls, cluster_centroids, cluster_sums, cluster_counts = [], [], [], []
    cluster_colors = [int(colors[next(iter(c))]) for c in clusters]
    for t, c in enumerate(clusters):
        h, a, cent, s, cnt = _geometry(c)
        cluster_hulls.append(h)
        cluster_aabbs_arr[t] = a
        cluster_centroids.append(cent)
        cluster_sums.append(s)
        cluster_counts.append(cnt)

    def _append_aabb(a):
        nonlocal aabb_cap, cluster_aabbs_arr
        m = len(clusters)
        if m > aabb_cap:
            newcap = aabb_cap
            while m > newcap:
                newcap *= 2
            new = np.zeros((newcap, 4), dtype=np.int64)
            new[: m - 1] = cluster_aabbs_arr[: m - 1]
            cluster_aabbs_arr = new
            aabb_cap = newcap
        cluster_aabbs_arr[m - 1] = a

    def _rebuild_aabbs(keep):
        nonlocal aabb_cap, cluster_aabbs_arr
        m = len(keep)
        aabb_cap = max(64, 2 * m)
        new = np.zeros((aabb_cap, 4), dtype=np.int64)
        if keep:
            new[:m] = cluster_aabbs_arr[keep]
        cluster_aabbs_arr = new

    def merge_is_valid(i, j, alive_mask):
        c1, c2 = clusters[i], clusters[j]
        merged = c1 | c2
        hull_m, aabb_m, _, _, _ = _geometry(merged)

        if outside_points_inside(hull_m, aabb_m, merged):
            return None

        x0, x1, y0, y1 = aabb_m
        m_now = len(clusters)
        A = cluster_aabbs_arr[:m_now]
        overlap = (x1 >= A[:, 0]) & (A[:, 1] >= x0) & (y1 >= A[:, 2]) & (A[:, 3] >= y0)
        for k in np.flatnonzero(overlap):
            k = int(k)
            if k == i or k == j or not alive_mask[k]:
                continue
            if polygons_intersect(hull_m, cluster_hulls[k]):
                return None

        return merged, hull_m, aabb_m

    def run_merge_phase(require_shared: bool) -> None:
        m = len(clusters)
        alive = [True] * m
        creation = list(range(m))
        next_creation = m

        def pair_key(i, j):
            if cluster_colors[i] != cluster_colors[j]:
                return None
            if require_shared:
                c1, c2 = clusters[i], clusters[j]
                shared = len(c1 & c2)
                if shared == 0:
                    return None
            delta = cluster_centroids[i] - cluster_centroids[j]
            dist2 = float(delta @ delta)
            ci, cj = creation[i], creation[j]
            lo, hi = (ci, cj) if ci < cj else (cj, ci)
            if require_shared:
                return (-shared, dist2, lo, hi)
            return (dist2, lo, hi)

        heap = []
        for i in range(m):
            for j in range(i + 1, m):
                key = pair_key(i, j)
                if key is not None:
                    heap.append((key, i, j))
        heapq.heapify(heap)

        while heap:
            _, i, j = heapq.heappop(heap)
            if not (alive[i] and alive[j]):
                continue

            res = merge_is_valid(i, j, alive)
            if res is None:
                continue

            merged, h, a = res
            merged_sum = cluster_sums[i] + cluster_sums[j]
            merged_count = cluster_counts[i] + cluster_counts[j]
            cent = merged_sum / merged_count

            alive[i] = alive[j] = False
            clusters.append(merged)
            cluster_hulls.append(h)
            _append_aabb(a)
            cluster_centroids.append(cent)
            cluster_sums.append(merged_sum)
            cluster_counts.append(merged_count)
            cluster_colors.append(cluster_colors[i])
            creation.append(next_creation)
            next_creation += 1
            alive.append(True)

            new = len(clusters) - 1
            for t in range(new):
                if alive[t]:
                    key = pair_key(t, new)
                    if key is not None:
                        heapq.heappush(heap, (key, t, new))

        keep = [k for k in range(len(clusters)) if alive[k]]
        clusters[:] = [clusters[k] for k in keep]
        cluster_hulls[:] = [cluster_hulls[k] for k in keep]
        _rebuild_aabbs(keep)
        cluster_centroids[:] = [cluster_centroids[k] for k in keep]
        cluster_sums[:] = [cluster_sums[k] for k in keep]
        cluster_counts[:] = [cluster_counts[k] for k in keep]
        cluster_colors[:] = [cluster_colors[k] for k in keep]

    run_merge_phase(require_shared=True)

    conflict_heap = [
        (i, j)
        for i in range(len(clusters))
        for j in range(i + 1, len(clusters))
        if clusters[i] & clusters[j]
    ]
    heapq.heapify(conflict_heap)

    while conflict_heap:
        i, j = heapq.heappop(conflict_heap)
        shared_verts = clusters[i] & clusters[j]
        if not shared_verts:
            continue

        v = next(iter(shared_verts))
        d1v = pts[v, :2] - cluster_centroids[i]
        d2v = pts[v, :2] - cluster_centroids[j]
        d1 = float(d1v @ d1v)
        d2 = float(d2v @ d2v)

        loser = j if d1 <= d2 else i
        clusters[loser].remove(v)
        if clusters[loser]:
            hull, aabb, cent, s, cnt = _geometry(clusters[loser])
            cluster_hulls[loser] = hull
            cluster_aabbs_arr[loser] = aabb
            cluster_centroids[loser] = cent
            cluster_sums[loser] = s
            cluster_counts[loser] = cnt

        if clusters[i] & clusters[j]:
            heapq.heappush(conflict_heap, (i, j))

    keep2 = [t for t in range(len(clusters)) if clusters[t]]
    clusters[:] = [clusters[t] for t in keep2]
    cluster_hulls, cluster_centroids, cluster_sums, cluster_counts = [], [], [], []
    cluster_colors[:] = [cluster_colors[t] for t in keep2]
    aabb_cap = max(64, 2 * len(clusters))
    cluster_aabbs_arr = np.zeros((aabb_cap, 4), dtype=np.int64)
    for t, c in enumerate(clusters):
        h, a, cent, s, cnt = _geometry(c)
        cluster_hulls.append(h)
        cluster_aabbs_arr[t] = a
        cluster_centroids.append(cent)
        cluster_sums.append(s)
        cluster_counts.append(cnt)

    run_merge_phase(require_shared=False)

    return clusters


def beta_skeleton_heuristic(dataset, beta=0.5) -> tuple[int, list, float]:
    start = time.perf_counter()
    pts = dataset[:, :2].astype(np.int64)
    colors = dataset[:, 2].astype(int)

    full_edges = compute_beta_skeleton(pts, beta=beta)
    mono_edges = [(i, j) for i, j in full_edges if colors[i] == colors[j]]

    planar_edges = greedy_planar_heuristic(pts, mono_edges)
    augmented_edges = augment_planar_graph(pts, colors, planar_edges)

    faces = get_faces(pts, augmented_edges)
    disjoint_polygons = merge_decomposition_faces(pts, colors, faces)

    formatted_islands = []
    for cluster in disjoint_polygons:
        c_list = list(cluster)
        col = colors[c_list[0]]
        cluster_pts = [(pts[i][0], pts[i][1]) for i in c_list]
        hull_pts = convex_hull(cluster_pts)

        formatted_islands.append(
            {
                "color": "red" if col == 1 else "blue",
                "indices": set(c_list),
                "hull": hull_pts,
            }
        )

    elapsed = time.perf_counter() - start
    return len(formatted_islands), formatted_islands, elapsed
