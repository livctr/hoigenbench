"""The cup wrap's closure, kinematically (fast; the physics runs live in results/body_v3/smplx/grasp2):
the thumb on the body of the glass. The SMPL-X tests need the generated subject."""
import math

import numpy as np
import pytest

from hoigenbench.validation import cup_of_water as C
from hoigenbench.validation import grasp_wrap as W

SMPLX = {"set": "smplx", "version": "v1_1", "id": "neutral"}
THUMB = [f"R_{k}" for k in W.THUMB]


def _smplx_available() -> bool:
    try:
        from hoigenbench.sim import smplx_body as SB
        return all(p.exists() for p in SB.outputs("neutral"))
    except Exception:
        return False


smplx_only = pytest.mark.skipif(not _smplx_available(), reason="SMPL-X neutral assets not generated")


@pytest.fixture(scope="module")
def planned():
    """The controller's own plan (cached on disk like cup_of_water does it) and the planner's hand model."""
    from hoigenbench.sim.body import body_options
    from hoigenbench.sim.hand import build_hand
    body = C.resolved_body("v3")
    hp = build_hand("Right", SMPLX, options=body_options(body), limits=body.get("limits"), hand=str(body.get("hand", "v2")))
    w = C.CFG["wrap"]
    kw = {k: w[k] for k in ("rim_clear", "rim_band", "w_thumb_az", "az_tol_deg", "thumb_abd_max_deg", "thumb_pp_az_deg",
                            "pre_thumb", "thumb_flex_min_deg", "thumb_opp_min_deg") if w.get(k) is not None}
    cone = W.glass_cone()
    plan = W.cached_plan(SMPLX, body, cone, h_palm=w["h"], tilt_deg=w["tilt"], thumb_az_deg=w["thumb_az"],
                         thumb_z=tuple(w["thumb_z"]), table_clear=w["table_clear"], **kw)
    return hp, plan, cone, W.HandKin(hp)


def _solid_dist(cone, p):
    rho = math.hypot(p[0], p[1])
    if p[2] <= cone.z1:
        return (rho - float(cone.radius(max(p[2], 0.0)))) * math.cos(math.atan(cone.slope))
    return math.hypot(max(rho - float(cone.radius(cone.z1)), 0.0), p[2] - cone.z1)


def _thumb_clearance(kin, cone, q, T0, R):
    """Min clearance (m) of the thumb's capsules to the glass (wall + opening) with the hand at (T0, R)."""
    kin.set_q(q)
    worst = 1.0
    for p0, p1, r, bname in kin.capsules_world():
        if "Thumb" not in bname:
            continue
        for t in np.linspace(0, 1, 9):
            worst = min(worst, _solid_dist(cone, T0 + R @ (p0 + t * (p1 - p0))) - r)
    return worst


@smplx_only
def test_plan_thumb_on_the_body_and_off_its_stops(planned):
    """The pad is asked onto the body of the glass, on the far side of the palm, every thumb joint off its hard
    stop (the palmar abduction sits on the planner's 6 deg wall by design)."""
    hp, plan, cone, kin = planned
    rep = plan.report
    w = C.CFG["wrap"]
    assert w["thumb_z"][0] * 1e3 - 3 <= rep["thumb_pad_z_mm"] <= w["thumb_z"][1] * 1e3 + 3
    assert rep["thumb_pad_z_mm"] <= cone.z1 * 1e3 - 20          # at least 20 mm under the rim
    assert abs(rep["thumb_tip"]["az_from_palm_deg"] - w["thumb_az"]) <= w["az_tol_deg"] + 6
    assert min(rep["thumb_margin_deg"].values()) >= 4.5
    assert rep["thumb_deg"]["thumb_cmc_flex"] >= w["thumb_flex_min_deg"] - 6.5   # metacarpal round the glass
    assert rep["_pen_max_mm"] < 0.5


@smplx_only
def test_c_preshape_clears_the_oblique_approach_not_the_normal_one(planned):
    """The "c" preshape (CMC as closed, MCP / IP extended) stays >= 2 mm clear of the glass while the hand comes in
    40 deg off the palm normal toward the fingers until the last 10 mm (the thenar then grazes the near wall by
    <= 1 mm as the palm seats: measured 2-7 N and a 4-7 deg wobble in physics), and would meet the glass's near
    shoulder coming straight in along the palm normal: the reason the wrap approaches obliquely."""
    hp, plan, cone, kin = planned
    pos_h, R_h = plan.T_hand
    q = dict(plan.q_pre)
    for k in ("R_thumb_mcp_flex", "R_thumb_ip_flex"):
        assert abs(q[k]) < math.radians(1.0)
    assert abs(q["R_thumb_cmc_abd"] - plan.q_closed["R_thumb_cmc_abd"]) < 1e-9
    n_in = -R_h[:, 2]
    f_dist = -R_h[:, 0]
    a = math.radians(C.CFG["wrap"]["approach_deg"])
    d_obl = math.cos(a) * n_in + math.sin(a) * f_dist
    d_obl /= np.linalg.norm(d_obl)
    far = [_thumb_clearance(kin, cone, q, pos_h - s * 1e-3 * d_obl, R_h) for s in (15, 25, 40, 60)]
    near = [_thumb_clearance(kin, cone, q, pos_h - s * 1e-3 * d_obl, R_h) for s in (6, 10)]
    assert min(far) >= 0.0015, far
    assert min(near) >= -0.001, near
    normal = [_thumb_clearance(kin, cone, q, pos_h - s * 1e-3 * n_in, R_h) for s in (6, 10, 15, 25)]
    assert min(normal) < min(near) - 0.002, (normal, near)


@smplx_only
def test_wrap_shape_schedule(planned):
    """wrap_shape: fingers reach their closed posture by fingers_by, the thumb does not move before thumb_from, the
    index gets no squeeze, and every thumb target stays inside its hard range (the controller's set_hand / idx clip
    additionally keeps joint targets END_MARGIN inside; this bare policy has no actuator index)."""
    hp, plan, cone, kin = planned
    pol = object.__new__(C.CupPolicy)
    pol.cfg = {"grasp": "wrap", "wrap": C.CFG["wrap"]}
    pol.plan = plan
    pol.idx = {}
    w = C.CFG["wrap"]
    q0 = pol.wrap_shape(0.0)
    qf = pol.wrap_shape(w["fingers_by"])
    q1 = pol.wrap_shape(1.0)
    for n in THUMB:
        assert abs(q0[n] - plan.q_pre[n]) < 1e-9
        assert abs(pol.wrap_shape(w["thumb_from"] * 0.99)[n] - plan.q_pre[n]) < 1e-6
    for n in plan.q_closed:
        if "thumb" in n:
            continue
        assert abs(qf[n] - plan.q_closed[n]) < 1e-6, n
    assert abs(q1["R_index_curl"] - plan.q_closed["R_index_curl"]) < 1e-6          # no index squeeze
    assert q1["R_middle_curl"] > plan.q_closed["R_middle_curl"] + 1e-6              # the others squeeze
    assert q1["R_thumb_mcp_flex"] >= plan.q_closed["R_thumb_mcp_flex"] - 1e-9
    lo, hi = {}, {}
    for j in hp.joints:
        lo[j["name"]], hi[j["name"]] = j["range"]
    for n in THUMB:
        assert lo[n] - 1e-6 <= q1[n] <= hi[n] + 1e-6, (n, q1[n], lo[n], hi[n])
        assert lo[n] + math.radians(W.END_MARGIN_DEG) - math.radians(1.0) <= plan.q_closed[n] <= \
            hi[n] - math.radians(W.END_MARGIN_DEG) + math.radians(1.0), (n, plan.q_closed[n])


def test_fallback_configs_are_plannable_dicts():
    """The recorded fallbacks override CFG['wrap'] cleanly (their keys are the live ones)."""
    for fb in (C.WRAP_RIM, C.WRAP_SHOULDER):
        merged = {**C.CFG["wrap"], **fb}
        assert set(fb) <= set(merged)
        assert "thumb_az" in merged and "close_T" in merged
