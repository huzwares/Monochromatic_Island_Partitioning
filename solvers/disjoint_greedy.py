from __future__ import annotations

import math
import time

import numpy as np


def vec_cross_product(p, q, r):
    return (q[0] - p[0]) * (r[1] - p[1]) - (q[1] - p[1]) * (r[0] - p[0])


def convex_hull(points):
    pts = sorted({(int(p[0]), int(p[1])) for p in points})
    if len(pts) <= 2:
        return list(pts)
    lower: list = []
    for p in pts:
        while len(lower) >= 2 and vec_cross_product(lower[-2], lower[-1], p) <= 0:
            lower.pop()
        lower.append(p)
    upper: list = []
    for p in reversed(pts):
        while len(upper) >= 2 and vec_cross_product(upper[-2], upper[-1], p) <= 0:
            upper.pop()
        upper.append(p)
    return lower[:-1] + upper[:-1]


__all__ = [
    "is_point_in_triangle_ccw",
    "on_segment",
    "segments_intersect",
    "is_point_in_convex_polygon_ccw",
    "get_sorted_halfplane_candidates",
    "precompute_triangles",
    "solve_anchor_dp",
    "reconstruct_optimal_island",
    "find_largest_island_for_anchor_exact",
    "get_established_edges",
    "radial_sweep",
]

_ELEM_BUDGET = 1 << 20


def is_point_in_triangle_ccw(
    p0: np.ndarray, p1: np.ndarray, p2: np.ndarray, pt: np.ndarray
) -> bool:
    """Determines if 'pt' lies inside or on the boundary of CCW triangle (p0, p1, p2)."""

    c1 = vec_cross_product(p0, p1, pt)
    c2 = vec_cross_product(p1, p2, pt)
    c3 = vec_cross_product(p2, p0, pt)
    return (c1 >= 0) and (c2 >= 0) and (c3 >= 0)


def on_segment(p: np.ndarray, q: np.ndarray, r: np.ndarray) -> bool:
    """Checks if point q lies on segment pr (assuming p, q, r are collinear)."""

    return (
        q[0] >= min(p[0], r[0])
        and q[0] <= max(p[0], r[0])
        and q[1] >= min(p[1], r[1])
        and q[1] <= max(p[1], r[1])
    )


def segments_intersect(
    p1: np.ndarray, p2: np.ndarray, p3: np.ndarray, p4: np.ndarray
) -> bool:
    """Do line segments p1-p2 and p3-p4 intersect?"""

    if max(p1[0], p2[0]) < min(p3[0], p4[0]) or max(p3[0], p4[0]) < min(p1[0], p2[0]):
        return False
    if max(p1[1], p2[1]) < min(p3[1], p4[1]) or max(p3[1], p4[1]) < min(p1[1], p2[1]):
        return False

    d1 = vec_cross_product(p3, p4, p1)
    d2 = vec_cross_product(p3, p4, p2)
    d3 = vec_cross_product(p1, p2, p3)
    d4 = vec_cross_product(p1, p2, p4)

    if ((d1 > 0 and d2 < 0) or (d1 < 0 and d2 > 0)) and (
        (d3 > 0 and d4 < 0) or (d3 < 0 and d4 > 0)
    ):
        return True

    if d1 == 0 and on_segment(p3, p1, p4):
        return True
    if d2 == 0 and on_segment(p3, p2, p4):
        return True
    if d3 == 0 and on_segment(p1, p3, p2):
        return True
    return d4 == 0 and on_segment(p1, p4, p2)


def is_point_in_convex_polygon_ccw(polygon: list[np.ndarray], pt: np.ndarray) -> bool:
    """Is 'pt' inside or on boundary of CCW convex polygon?"""
    n = len(polygon)
    for i in range(n):
        p1 = polygon[i]
        p2 = polygon[(i + 1) % n]
        if vec_cross_product(p1, p2, pt) < 0:
            return False
    return True


def _tri_contains_rows(a, b, c, q) -> np.ndarray:
    """(is q_j inside/on CCW triangle (a, b_i, c_i)?"""
    ax, ay = int(a[0]), int(a[1])
    bx = b[:, 0] - ax
    by = b[:, 1] - ay
    cx = c[:, 0] - ax
    cy = c[:, 1] - ay
    qx = q[:, 0] - ax
    qy = q[:, 1] - ay
    qxs = qx[None, :]
    qys = qy[None, :]

    t1 = bx[:, None] * qys - by[:, None] * qxs  # cross(a, b, q) >= 0
    t2 = (cx - bx)[:, None] * (qys - by[:, None]) - (cy - by)[:, None] * (
        qxs - bx[:, None]
    )
    t3 = cy[:, None] * (qxs - cx[:, None]) - cx[:, None] * (qys - cy[:, None])
    return (t1 >= 0) & (t2 >= 0) & (t3 >= 0)


def _seg_intersect_mat(p1, p2, q1, q2) -> np.ndarray:
    """segments p1_i-p2_i vs q1_j-q2_j intersect?"""
    p1x0 = p1[:, 0]
    p1y0 = p1[:, 1]
    p2x0 = p2[:, 0]
    p2y0 = p2[:, 1]
    q1x0 = q1[:, 0]
    q1y0 = q1[:, 1]
    q2x0 = q2[:, 0]
    q2y0 = q2[:, 1]

    p1x = p1x0[:, None]
    p1y = p1y0[:, None]
    p2x = p2x0[:, None]
    p2y = p2y0[:, None]
    q1x = q1x0[None, :]
    q1y = q1y0[None, :]
    q2x = q2x0[None, :]
    q2y = q2y0[None, :]

    reject = (
        (np.maximum(p1x, p2x) < np.minimum(q1x, q2x))
        | (np.maximum(q1x, q2x) < np.minimum(p1x, p2x))
        | (np.maximum(p1y, p2y) < np.minimum(q1y, q2y))
        | (np.maximum(q1y, q2y) < np.minimum(p1y, p2y))
    )

    d1 = (q2x - q1x) * (p1y - q1y) - (q2y - q1y) * (p1x - q1x)
    d2 = (q2x - q1x) * (p2y - q1y) - (q2y - q1y) * (p2x - q1x)
    d3 = (p2x - p1x) * (q1y - p1y) - (p2y - p1y) * (q1x - p1x)
    d4 = (p2x - p1x) * (q2y - p1y) - (p2y - p1y) * (q2x - p1x)

    proper = (((d1 > 0) & (d2 < 0)) | ((d1 < 0) & (d2 > 0))) & (
        ((d3 > 0) & (d4 < 0)) | ((d3 < 0) & (d4 > 0))
    )

    res = (~reject) & proper

    # Collinear endpoint cases: only needed where some d is exactly zero
    leftover = (~reject) & (~proper) & ((d1 == 0) | (d2 == 0) | (d3 == 0) | (d4 == 0))
    if leftover.any():
        r, c = np.nonzero(leftover)

        def _os1(px, py, ax_, ay_, bx_, by_):
            # point (px, py) inside the closed box of a-b (collinear case)
            return (
                (px >= np.minimum(ax_, bx_))
                & (px <= np.maximum(ax_, bx_))
                & (py >= np.minimum(ay_, by_))
                & (py <= np.maximum(ay_, by_))
            )

        hit = np.zeros(r.shape[0], dtype=bool)
        m = d1[r, c] == 0
        if m.any():
            hit |= m & _os1(p1x0[r], p1y0[r], q1x0[c], q1y0[c], q2x0[c], q2y0[c])
        m = d2[r, c] == 0
        if m.any():
            hit |= m & _os1(p2x0[r], p2y0[r], q1x0[c], q1y0[c], q2x0[c], q2y0[c])
        m = d3[r, c] == 0
        if m.any():
            hit |= m & _os1(q1x0[c], q1y0[c], p1x0[r], p1y0[r], p2x0[r], p2y0[r])
        m = d4[r, c] == 0
        if m.any():
            hit |= m & _os1(q2x0[c], q2y0[c], p1x0[r], p1y0[r], p2x0[r], p2y0[r])
        res[r, c] |= hit
    return res


def _poly_contains_cols(poly, q) -> np.ndarray:
    """is q_j inside/on the CCW convex polygon 'poly' (h, 2)?"""
    e2x = np.roll(poly, -1, axis=0)[:, 0][:, None]
    e2y = np.roll(poly, -1, axis=0)[:, 1][:, None]
    e1x = poly[:, 0][:, None]
    e1y = poly[:, 1][:, None]
    cr = (e2x - e1x) * (q[:, 1][None, :] - e1y) - (e2y - e1y) * (q[:, 0][None, :] - e1x)
    return (cr >= 0).all(axis=0)


def get_sorted_halfplane_candidates(
    anchor_idx: int,
    remaining_indices: list[int],
    dataset: np.ndarray,
    *,
    xy: np.ndarray | None = None,
    colors: np.ndarray | None = None,
) -> list[int]:
    """Same-color candidates strictly above p_0 (screen: 'below') or same y
    and right of it, sorted by (polar angle, squared distance)."""
    if xy is None:
        xy = np.asarray(dataset[:, :2], dtype=np.int64)
    if colors is None:
        colors = np.asarray(dataset[:, 2]).astype(np.int64)

    anchor_pt = xy[anchor_idx]
    ax, ay = int(anchor_pt[0]), int(anchor_pt[1])
    target_color = colors[anchor_idx]

    rem = np.asarray(remaining_indices, dtype=np.int64)
    rxy = xy[rem]

    # Half-plane predicate: strictly above OR (same y and strictly right)
    below_mask = (rxy[:, 1] > ay) | ((rxy[:, 1] == ay) & (rxy[:, 0] > ax))
    valid_below = rem[below_mask]

    tmask = (colors[valid_below] == target_color) & (valid_below != anchor_idx)
    cands = valid_below[tmask]

    if cands.size == 0:
        return []

    dxs = xy[cands, 0] - ax
    dys = xy[cands, 1] - ay
    angles = np.array(
        [math.atan2(dy, dx) for dx, dy in zip(dxs.tolist(), dys.tolist())],
        dtype=np.float64,
    )
    dist = dxs * dxs + dys * dys
    order = np.lexsort((dist, angles))  # angle primary, distance secondary
    return cands[order].tolist()


def precompute_triangles(
    anchor_idx: int,
    target_indices: list[int],
    remaining_indices: list[int],
    dataset: np.ndarray,
    established_edges: list[tuple[int, int]],
    *,
    xy: np.ndarray | None = None,
    colors: np.ndarray | None = None,
    obstacle_pts: np.ndarray | None = None,
    est_p1: np.ndarray | None = None,
    est_p2: np.ndarray | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    if xy is None:
        xy = np.asarray(dataset[:, :2], dtype=np.int64)
    if colors is None:
        colors = np.asarray(dataset[:, 2]).astype(np.int64)

    anchor_pt = xy[anchor_idx]
    ax, ay = int(anchor_pt[0]), int(anchor_pt[1])
    target_color = colors[anchor_idx]
    k = len(target_indices)

    valid_triangles = np.zeros((k, k), dtype=bool)
    base_counts = np.full((k, k), -np.inf)

    if k < 2:
        return valid_triangles, base_counts

    if obstacle_pts is None:
        remaining_set = set(remaining_indices)
        obstacle_pts = xy[
            np.array(
                [
                    idx != anchor_idx
                    and (colors[idx] != target_color or idx not in remaining_set)
                    for idx in range(len(xy))
                ],
                dtype=bool,
            )
        ]
    obstacle_pts = np.asarray(obstacle_pts, dtype=np.int64)

    if est_p1 is None or est_p2 is None:
        if established_edges:
            est_arr = np.asarray(established_edges, dtype=np.int64)
            est_p1 = xy[est_arr[:, 0]]
            est_p2 = xy[est_arr[:, 1]]
        else:
            est_p1 = np.empty((0, 2), dtype=np.int64)
            est_p2 = np.empty((0, 2), dtype=np.int64)

    m = int(obstacle_pts.shape[0])
    e = int(est_p1.shape[0])

    tarr = np.asarray(target_indices, dtype=np.int64)
    pts = xy[tarr]

    # Strictly CCW pairs (i < j): cross(anchor, p_i, p_j) > 0
    dx = pts[:, 0] - ax
    dy = pts[:, 1] - ay
    ccw = dx[:, None] * dy[None, :] - dy[:, None] * dx[None, :]
    pair_mask = np.triu(np.ones((k, k), dtype=bool), 1) & (ccw > 0)
    ii, jj = np.nonzero(pair_mask)
    total_pairs = int(ii.shape[0])

    if total_pairs == 0:
        return valid_triangles, base_counts

    x0 = min(ax, int(pts[:, 0].min()))
    x1 = max(ax, int(pts[:, 0].max()))
    y0 = min(ay, int(pts[:, 1].min()))
    y1 = max(ay, int(pts[:, 1].max()))
    if m:
        keep = (
            (obstacle_pts[:, 0] >= x0)
            & (obstacle_pts[:, 0] <= x1)
            & (obstacle_pts[:, 1] >= y0)
            & (obstacle_pts[:, 1] <= y1)
        )
        obstacle_pts = obstacle_pts[keep]
        m = int(obstacle_pts.shape[0])
    if e:
        ex0 = np.minimum(est_p1[:, 0], est_p2[:, 0])
        ex1 = np.maximum(est_p1[:, 0], est_p2[:, 0])
        ey0 = np.minimum(est_p1[:, 1], est_p2[:, 1])
        ey1 = np.maximum(est_p1[:, 1], est_p2[:, 1])
        keep = (ex1 >= x0) & (ex0 <= x1) & (ey1 >= y0) & (ey0 <= y1)
        est_p1 = est_p1[keep]
        est_p2 = est_p2[keep]
        e = int(est_p1.shape[0])

    use_lookup = max(abs(ax), abs(ay), int(np.abs(pts).max()) if k else 0) < (1 << 29)

    if m and np.any((obstacle_pts[:, 0] == ax) & (obstacle_pts[:, 1] == ay)):
        return valid_triangles, base_counts

    oi = None
    if m and use_lookup:
        ox = obstacle_pts[:, 0] - ax
        oy = obstacle_pts[:, 1] - ay
        oi = dx[:, None] * oy[None, :] - dy[:, None] * ox[None, :]

    ray_any = None
    if e:
        anchor_rows = np.broadcast_to(np.array([[ax, ay]], dtype=np.int64), (k, 2))
        rayhit = _seg_intersect_mat(anchor_rows, pts, est_p1, est_p2)
        ray_any = rayhit.any(axis=1)

    ccw_t = np.ascontiguousarray(ccw.T)  # ccw_t[i, l] = cross(A, p_l, p_i)
    anchor_row = np.array([[ax, ay]], dtype=np.int64)
    pool = np.concatenate((anchor_row, pts))  # [anchor] + targets (k+1, 2)

    # --- Phase 1: obstacle containment
    # q inside <=> oi[i,q] >= 0 (q CCW of ray i) and oi[j,q] <= 0 (q CW of
    # ray j) and ccw[i,j] + oi[j,q] - oi[i,q] >= 0 (q below the chord)
    has_obs_all = np.zeros(total_pairs, dtype=bool)
    if m:
        block = max(1, min(_ELEM_BUDGET // max(m, 1), 8192))
        for s in range(0, total_pairs, block):
            i_c = ii[s : s + block]
            j_c = jj[s : s + block]
            if use_lookup:
                a = oi[i_c]
                c = oi[j_c]
                chord = ccw[i_c, j_c][:, None] + c - a
                has_obs_all[s : s + i_c.shape[0]] = (
                    (a >= 0) & (c <= 0) & (chord >= 0)
                ).any(axis=1)
            else:
                has_obs_all[s : s + i_c.shape[0]] = _tri_contains_rows(
                    anchor_row[0], pts[i_c], pts[j_c], obstacle_pts
                ).any(axis=1)

    alive = np.nonzero(~has_obs_all)[0]
    if alive.size == 0:
        return valid_triangles, base_counts

    # --- Phase 2: established-edge intersections
    # Ray edges (A, p_i) / (A, p_j) were resolved once per anchor: any pair
    # whose ray already hits an established edge is invalid. The remaining
    # pairs get the per-pair chord (p_i, p_j) test
    if e:
        ra = ray_any[ii[alive]] | ray_any[jj[alive]]
        alive = alive[~ra]
        if alive.size == 0:
            return valid_triangles, base_counts
        block = max(1, min(_ELEM_BUDGET // e, 8192))
        bad = []
        for s in range(0, alive.size, block):
            nb = alive[s : s + block]
            inter = _seg_intersect_mat(pts[ii[nb]], pts[jj[nb]], est_p1, est_p2).any(
                axis=1
            )
            if inter.any():
                bad.append(nb[inter])
        if bad:
            bad = np.concatenate(bad)
            keep = np.ones(alive.size, dtype=bool)
            keep[np.searchsorted(alive, bad)] = False
            alive = alive[keep]

    if alive.size == 0:
        return valid_triangles, base_counts

    # --- Phase 3: base counts
    # count = 1 (anchor) + #{l : ccw[i,l] >= 0, ccw[j,l] <= 0,
    #                      ccw[i,j] + ccw[j,l] + ccw[l,i] >= 0}
    block = max(1, min(_ELEM_BUDGET // max(k + 1, 1), 8192))
    for s in range(0, alive.size, block):
        sel = alive[s : s + block]
        i2 = ii[sel]
        j2 = jj[sel]
        if use_lookup:
            a = ccw[i2]
            c = ccw[j2]
            li = ccw_t[i2]
            chord = ccw[i2, j2][:, None] + c + li
            counts = ((a >= 0) & (c <= 0) & (chord >= 0)).sum(axis=1) + 1
        else:
            ins = _tri_contains_rows(anchor_row[0], pts[i2], pts[j2], pool)
            counts = ins.sum(axis=1)
        valid_triangles[i2, j2] = True
        base_counts[i2, j2] = counts

    return valid_triangles, base_counts


def solve_anchor_dp(
    target_indices: list[int],
    valid_triangles: np.ndarray,
    base_counts: np.ndarray,
    dataset: np.ndarray,
    *,
    xy: np.ndarray | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    """Computes the DP matrix and backtracking parent pointers."""
    if xy is None:
        xy = np.asarray(dataset[:, :2], dtype=np.int64)

    k = len(target_indices)
    dp = np.full((k, k), -np.inf)
    parent = np.full((k, k), -1, dtype=np.int64)

    if k < 2:
        return dp, parent

    dp[valid_triangles] = base_counts[valid_triangles]
    if not valid_triangles.any():
        return dp, parent

    tarr = np.asarray(target_indices, dtype=np.int64)
    pts = xy[tarr]
    x = pts[:, 0]
    y = pts[:, 1]

    for j in range(1, k - 1):
        kl = k - 1 - j
        if kl <= 0:
            continue
        valid_row = valid_triangles[j, j + 1 :]
        if not valid_row.any():
            continue
        col = dp[:j, j]
        if not np.isfinite(col).any():
            continue

        base_row = base_counts[j, j + 1 :]

        px = x[:j][:, None]
        py = y[:j][:, None]
        bx, by = x[j], y[j]
        lx = x[j + 1 :][None, :]
        ly = y[j + 1 :][None, :]
        cross_il = (bx - px) * (ly - py) - (by - py) * (lx - px)

        ok = (cross_il >= 0) & np.isfinite(col)[:, None]
        cand = np.where(ok, (col[:, None] - 2.0) + base_row[None, :], -np.inf)

        best_val = cand.max(axis=0)
        best_i = cand.argmax(axis=0)
        upd = valid_row & (best_val > base_row)

        if upd.any():
            dp[j, j + 1 :][upd] = best_val[upd]
            parent[j, j + 1 :][upd] = best_i[upd]

    return dp, parent


def reconstruct_optimal_island(
    anchor_idx: int,
    target_indices: list[int],
    dp: np.ndarray,
    parent: np.ndarray,
    dataset: np.ndarray,
    *,
    xy: np.ndarray | None = None,
) -> list[int]:
    """Verifies closing convexity at p_l back to p_0, reconstructs the
    optimal boundary and returns all enclosed target point indices."""
    if xy is None:
        xy = np.asarray(dataset[:, :2], dtype=np.int64)

    anchor_pt = xy[anchor_idx]
    ax, ay = int(anchor_pt[0]), int(anchor_pt[1])
    k = len(target_indices)

    if k < 2:
        return [anchor_idx]

    tarr = np.asarray(target_indices, dtype=np.int64)
    pts = xy[tarr]
    x = pts[:, 0]
    y = pts[:, 1]

    xj = x[:, None]
    yj = y[:, None]
    xl = x[None, :]
    yl = y[None, :]
    close = (xl - xj) * (ay - yj) - (yl - yj) * (ax - xj)

    upper = np.triu(np.ones((k, k), dtype=bool), 1)
    ok = upper & (close >= 0) & (dp > -np.inf)
    vals = np.where(ok, dp, -np.inf)

    flat = vals.ravel()
    best_flat = int(np.argmax(flat))
    if flat[best_flat] == -np.inf:
        return [anchor_idx]

    best_j, best_l = divmod(best_flat, k)

    chain_local = [best_l, best_j]
    curr_j, curr_l = best_j, best_l
    while parent[curr_j, curr_l] != -1:
        prev_i = int(parent[curr_j, curr_l])
        chain_local.append(prev_i)
        curr_l = curr_j
        curr_j = prev_i

    chain_local.reverse()

    boundary_indices = [anchor_idx] + [target_indices[idx] for idx in chain_local]
    polygon_pts = [xy[idx] for idx in boundary_indices]

    poly = np.asarray(polygon_pts, dtype=np.int64)
    pool_pts = np.concatenate((np.array([[ax, ay]], dtype=np.int64), pts))
    inside = _poly_contains_cols(poly, pool_pts)

    candidate_pool = [anchor_idx] + list(target_indices)
    enclosed = [candidate_pool[t] for t in np.nonzero(inside)[0].tolist()]
    return enclosed


class _RoundContext:
    """Per-round precomputed data shared by all anchor evaluations."""
    __slots__ = (
        "xy",
        "colors",
        "rem_arr",
        "rem_mask",
        "remaining_set",
        "est_p1",
        "est_p2",
        "_obs_cache",
    )

    def __init__(self, xy, colors, remaining, established_edges):
        self.xy = xy
        self.colors = colors
        rem = np.asarray(remaining, dtype=np.int64)
        self.rem_arr = rem
        mask = np.zeros(int(xy.shape[0]), dtype=bool)
        mask[rem] = True
        self.rem_mask = mask
        self.remaining_set = {int(i) for i in remaining}
        if established_edges:
            est_arr = np.asarray(established_edges, dtype=np.int64)
            self.est_p1 = xy[est_arr[:, 0]]
            self.est_p2 = xy[est_arr[:, 1]]
        else:
            self.est_p1 = np.empty((0, 2), dtype=np.int64)
            self.est_p2 = np.empty((0, 2), dtype=np.int64)
        self._obs_cache: dict = {}

    def obstacle_pts_for(self, color: int) -> np.ndarray:
        pts = self._obs_cache.get(color)
        if pts is None:
            pts = self.xy[(self.colors != color) | (~self.rem_mask)]
            self._obs_cache[color] = pts
        return pts


def find_largest_island_for_anchor_exact(
    anchor_idx: int,
    remaining_indices: list[int],
    dataset: np.ndarray,
    established_edges: list[tuple[int, int]],
    ctx: _RoundContext | None = None,
) -> list[int]:
    """solve for Single-anchor."""
    if ctx is not None:
        xy, colors = ctx.xy, ctx.colors
        obstacle_pts = ctx.obstacle_pts_for(int(ctx.colors[anchor_idx]))
        est_p1, est_p2 = ctx.est_p1, ctx.est_p2
    else:
        xy = np.asarray(dataset[:, :2], dtype=np.int64)
        colors = np.asarray(dataset[:, 2]).astype(np.int64)
        obstacle_pts = est_p1 = est_p2 = None

    # Step 1: Candidate Filtering & Polar Ordering
    target_indices = get_sorted_halfplane_candidates(
        anchor_idx, remaining_indices, dataset, xy=xy, colors=colors
    )
    if not target_indices:
        return [anchor_idx]

    # Step 2: Base Triangle Precomputation
    valid_triangles, base_counts = precompute_triangles(
        anchor_idx,
        target_indices,
        remaining_indices,
        dataset,
        established_edges,
        xy=xy,
        colors=colors,
        obstacle_pts=obstacle_pts,
        est_p1=est_p1,
        est_p2=est_p2,
    )

    # Fallback: 1-edge / 2-point candidates when no triangles are valid
    if not np.any(valid_triangles):
        anchor_pt = xy[anchor_idx]
        ax, ay = int(anchor_pt[0]), int(anchor_pt[1])
        target_color = colors[anchor_idx]

        rem = np.asarray(remaining_indices, dtype=np.int64)
        rxy = xy[rem]
        rcol = colors[rem]

        if est_p1 is None or est_p2 is None:
            if established_edges:
                est_arr = np.asarray(established_edges, dtype=np.int64)
                est_p1 = xy[est_arr[:, 0]]
                est_p2 = xy[est_arr[:, 1]]
            else:
                est_p1 = np.empty((0, 2), dtype=np.int64)
                est_p2 = np.empty((0, 2), dtype=np.int64)

        seg_p1 = np.array([[ax, ay]], dtype=np.int64)

        for idx in target_indices:
            p_i = xy[idx]
            pix, piy = int(p_i[0]), int(p_i[1])
            seg_p2 = np.array([[pix, piy]], dtype=np.int64)

            # 1. Opposite-color remaining points in the anchor->p_i box
            if rem.size:
                opp = rcol != target_color
                if opp.any():
                    rx = rxy[opp, 0]
                    ry = rxy[opp, 1]
                    in_box = (
                        (rx >= min(ax, pix))
                        & (rx <= max(ax, pix))
                        & (ry >= min(ay, piy))
                        & (ry <= max(ay, piy))
                    )
                    if in_box.any():
                        continue

            # 2. Segment vs established edges
            if int(est_p1.shape[0]):
                if _seg_intersect_mat(seg_p1, seg_p2, est_p1, est_p2).any():
                    continue

            return [anchor_idx, idx]

        return [anchor_idx]

    # Step 3: DP Transitions
    dp, parent = solve_anchor_dp(
        target_indices, valid_triangles, base_counts, dataset, xy=xy
    )

    # Step 4: Closing Check & Exact Chain Reconstruction
    return reconstruct_optimal_island(
        anchor_idx, target_indices, dp, parent, dataset, xy=xy
    )


def get_established_edges(
    island_indices: list[int], dataset: np.ndarray
) -> list[tuple[int, int]]:
    """Extracts perimeter boundary edges from an established island."""
    if len(island_indices) < 2:
        return []
    if len(island_indices) == 2:
        return [(island_indices[0], island_indices[1])]

    xy = np.asarray(dataset[:, :2], dtype=np.int64)
    pts = [xy[idx] for idx in island_indices]

    hull_pts = convex_hull([(int(p[0]), int(p[1])) for p in pts])

    # Map hull coordinates back to dataset indices
    first_index: dict = {}
    for idx in island_indices:
        first_index.setdefault((int(xy[idx][0]), int(xy[idx][1])), int(idx))

    hull_indices = []
    for hpt in hull_pts:
        idx = first_index.get((int(hpt[0]), int(hpt[1])))
        if idx is not None and idx not in hull_indices:
            hull_indices.append(idx)

    edges = []
    num_h = len(hull_indices)
    for k in range(num_h):
        edges.append((hull_indices[k], hull_indices[(k + 1) % num_h]))
    return edges


def disjoint_greedy(dataset: np.ndarray) -> tuple[int, list, float]:
    """Implementation (Bautista-Santiago et al.)
    Iteratively extracts the globally largest valid monochromatic island
    until all points are assigned."""
    start_time = time.perf_counter()
    dataset = np.asarray(dataset)
    n = int(dataset.shape[0]) if dataset.ndim == 2 else 0
    if n == 0:
        return 0, [], time.perf_counter() - start_time

    xy = np.asarray(dataset[:, :2], dtype=np.int64)
    colors = np.asarray(dataset[:, 2]).astype(np.int64)

    remaining = list(range(n))
    established_islands = []
    established_edges: list[tuple[int, int]] = []
    formatted_islands = []

    while remaining:
        # Hoisted per-round data (xy/colors casts, obstacle sets, est edges).
        ctx = _RoundContext(xy, colors, remaining, established_edges)

        best_island = []
        for anchor_idx in remaining:
            current_island = find_largest_island_for_anchor_exact(
                anchor_idx, remaining, dataset, established_edges, ctx=ctx
            )
            if len(current_island) > len(best_island):
                best_island = current_island

        # Fallback: single isolated point
        if not best_island:
            best_island = [remaining[0]]

        established_islands.append(best_island)

        new_edges = get_established_edges(best_island, dataset)
        established_edges.extend(new_edges)

        color_val = int(colors[best_island[0]])
        color_name = "blue" if color_val == 0 else "red"
        pts = [(int(xy[idx][0]), int(xy[idx][1])) for idx in best_island]
        hull = convex_hull(pts) if len(pts) >= 3 else pts

        formatted_islands.append(
            {
                "color": color_name,
                "indices": set(int(i) for i in best_island),
                "hull": hull,
            }
        )

        assigned = {int(i) for i in best_island}
        remaining = [i for i in remaining if i not in assigned]

    elapsed_time = time.perf_counter() - start_time
    return len(formatted_islands), formatted_islands, elapsed_time


if __name__ == "__main__":
    rng = np.random.default_rng(0)
    demo = np.column_stack([rng.integers(-500, 501, (120, 2)), rng.integers(0, 2, 120)])
    num, islands, elapsed = disjoint_greedy(demo)
    sizes = sorted(len(i["indices"]) for i in islands)
    print(f"points=120 islands={num} elapsed={elapsed:.3f}s island_sizes={sizes}")
