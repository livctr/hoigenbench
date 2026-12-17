"""Scene boxes from the constants and book sample points (plan-time clearance checks; reads only constants)."""
import numpy as np

BOOK_HALF = np.array([0.1175, 0.08, 0.014])


def q2R(q):
    w, x, y, z = q
    return np.array([[1 - 2 * (y * y + z * z), 2 * (x * y - w * z), 2 * (x * z + w * y)],
                     [2 * (x * y + w * z), 1 - 2 * (x * x + z * z), 2 * (y * z - w * x)],
                     [2 * (x * z - w * y), 2 * (y * z + w * x), 1 - 2 * (x * x + y * y)]])


def boxes(C):
    """[(name, lo, hi)] world AABBs: table top, hutch boards / side panels / back, bookends, the row's books."""
    h = C["objects"]["hutch"]
    px, py, pz = h["pos"]
    W, D, bd = h["width"], h["depth"], h["board"]
    out = [("table", np.array([-0.6, 0.0, 0.70]), np.array([0.6, 0.8, 0.74]))]
    out.append(("board", np.array([px - W / 2, py, h["boards"][0]["z_bottom_world"]]),
                np.array([px + W / 2, py + D, h["boards"][0]["z_top_world"]])))
    out.append(("top", np.array([px - W / 2, py, h["boards"][1]["z_bottom_world"]]),
                np.array([px + W / 2, py + D, h["boards"][1]["z_top_world"]])))
    xin = h["interior"]["x_hi"]
    out.append(("panel_R", np.array([px + xin, py, pz]), np.array([px + W / 2, py + D, pz + h["height"]])))
    out.append(("panel_L", np.array([px - W / 2, py, pz]), np.array([px - xin, py + D, pz + h["height"]])))
    p = h["params"]
    zt = h["boards"][0]["z_top_world"]
    for i, (a, b) in enumerate(h["bookends"]):
        y0 = py + p["bookend_inset"]
        out.append((f"bookend{i}", np.array([px + a, y0, zt]), np.array([px + b, y0 + p["bookend_depth"], zt + p["bookend_height"]])))
    for n, o in C["objects"].items():
        if n.startswith("nb_"):
            pos = np.array(o.get("pos", [0, 0, 0]), float)
            out.append((n, None, (pos, np.array(o.get("quat", [1, 0, 0, 0]), float))))
    return out


def book_points(bo, Rb, n=(7, 5, 2)):
    xs = np.linspace(-BOOK_HALF[0], BOOK_HALF[0], n[0])
    ys = np.linspace(-BOOK_HALF[1], BOOK_HALF[1], n[1])
    zs = np.linspace(0.0, 2 * BOOK_HALF[2], n[2])
    P = np.array([[x, y, z] for x in xs for y in ys for z in zs])
    return bo + P @ Rb.T


def sd_box(P, lo, hi):
    c, e = 0.5 * (lo + hi), 0.5 * (hi - lo)
    d = np.abs(P - c) - e
    out = np.linalg.norm(np.maximum(d, 0), axis=1)
    inside = np.minimum(d.max(axis=1), 0)
    return out + inside


def clearance(C, bo, Rb, skip=(), nb_pose=None):
    """min signed distance of book points to every box -> (d, name)."""
    P = book_points(bo, Rb)
    best = (np.inf, "")
    for name, lo, hi in boxes(C):
        if name in skip:
            continue
        if lo is None:
            pos, q = hi
            if nb_pose and name in nb_pose:
                pos, q = nb_pose[name]
            R = q2R(q)
            L = (P - pos) @ R
            d = sd_box(L, np.array([-0.1175, -0.08, 0.0]), np.array([0.1175, 0.08, 0.028]))
        else:
            d = sd_box(P, lo, hi)
        m = float(d.min())
        if m < best[0]:
            best = (m, name)
    return best
