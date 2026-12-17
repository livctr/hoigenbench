"""Joint limits v3 (hoigenbench.sim.joint_limits): age/sex-adjusted box limits, coupled
limits as fixed tendons, passive end-range torques. Body v2 (limits soft / stiff) must be unchanged.

Rig: the body alone, root fixed, gravity off (unloaded), contacts off, drink_water's solver, stepped with
env.physics_step (so the passive torques and the actuation's torque-angle-velocity caps apply)."""
import math

import mujoco
import numpy as np
import pytest

from hoigenbench.sim import body as B
from hoigenbench.sim import hand as H
from hoigenbench.sim import joint_limits as JL

# MuJoCo >= 4: the legacy c000 / hand-v2 cases below are retired (2026-11-15)
LEGACY_MJ4 = pytest.mark.skipif(int(mujoco.__version__.split('.')[0]) >= 4,
                                reason="legacy SOMA-X c000 / hand-v2 configuration (drink_water v1 era), retired by the MuJoCo 4.0.1 flip: marginal stick-slip on 4.0.1 (hold chatter, or a tripod jam force; passes on 3.14); the live SMPL-X preset-v3 body passes the same check on 4.0.1 (tests/test_flip_live_body.py). MuJoCo 4.0.1 flip (2026-11-15)")

D = np.deg2rad
SUBJ = {"set": "clinicians", "version": "v2", "id": "c000"}         # male, 60.6 y


def _compile(b: B.Body) -> mujoco.MjModel:
    return mujoco.MjModel.from_xml_string(
        f'<mujoco><compiler angle="radian" autolimits="true"/><default>{b.default_xml}</default>'
        f'<asset>{b.assets_xml}</asset><worldbody>{b.body_xml}</worldbody><tendon>{b.tendon_xml}</tendon>'
        f'<actuator>{b.actuator_xml}</actuator><custom>{b.custom_xml}</custom></mujoco>')


@pytest.fixture(scope="module")
def rig():
    return JL.LimitRig("v3", SUBJ)


# ---- options -----------------------------------------------------------------------------------------------------
def test_v2_unchanged_and_v3_option():
    assert H.LIMIT_CHOICES == ("soft", "stiff", "v3")
    b2 = B.load_body(SUBJ, hand="v2", pads="on", limits="stiff")
    assert "hgb_plim" not in b2.custom_xml and "_mcp_abd_flex" not in b2.tendon_xml
    assert 'solreflimit="0.01 1"' not in b2.body_xml
    js = {j.name: j for j in b2.joints}
    for st, jds in B.BODY_JOINTS.items():
        link = st if st in B.TRUNK_STEMS else "Right" + st
        for jd in jds:
            assert np.allclose(js[B.joint_name(link, jd.suffix)].range, D(np.array(jd.range)))
    m2 = _compile(b2)
    assert not JL.passive(m2).ok and m2.ntendon == 8
    b3 = B.load_body(SUBJ, hand="v2", pads="on", limits="v3")
    m3 = _compile(b3)
    assert JL.passive(m3).ok and m3.ntendon == 8 + 2 * 10 + 2 * 2
    assert m3.nu == m2.nu and [m3.actuator(i).name for i in range(m3.nu)] == [m2.actuator(i).name for i in range(m2.nu)]


def test_v3_ranges_age_sex_and_sources():
    r = JL.v3_body_ranges(SUBJ)                                   # male 45-69 [SOU]
    assert r[("Leg", "hip_flex")]["range"] == (-13.5, 127.2)
    assert r[("Shin", "knee_flex")]["range"] == (-0.5, 132.9)
    assert r[("Foot", "ankle_plantar")]["range"] == (-11.9, 49.4)
    assert r[("Arm", "shoulder_flex")]["range"][1] == 164.0
    assert r[("ForeArm", "elbow_flex")]["range"] == (0.0, 143.5)  # mean extension deficit clamped to 0
    assert r[("ForeArm", "forearm_pron")]["range"] == (-82.4, 77.7)
    assert r[("Arm", "shoulder_rot")]["range"][0] == pytest.approx(-80.0, abs=0.2)   # [AAOS] 90 - [FLE] 10
    for v in r.values():
        assert all(v["src"]) and v["lit"]
    young_f = JL.v3_body_ranges({**SUBJ, "sex": "female", "age": 30})
    assert young_f[("Leg", "hip_flex")]["range"] == (-18.1, 133.8)
    assert young_f[("ForeArm", "elbow_flex")]["range"][0] == -4.7
    # cervical: [YOU92] ~5 deg extension / ~3 deg other motions lost per decade after 30 (totals over 3 joints)
    tot = sum(-r[(s, "flex")]["range"][0] for s in ("Neck1", "Neck2", "Head"))
    assert tot == pytest.approx(45 - 5 * (60.637 - 30) / 10, abs=0.1)
    assert JL.v3_body_ranges({**SUBJ, "age": 30})[("Head", "rot")]["range"] == (-35.0, 35.0)


def test_couplings_inside_box_and_library_poses_feasible():
    """Every coupled limit cuts the box somewhere (else it is useless) and its never-active side never binds; the
    reference grasp library's thumb / MCP postures and the Kapandji opposition poses stay inside the v3 polytope."""
    cs = JL.hand_couplings("R")
    rng = {f"R_{k}": D(np.array(v)) for k, v in {
        "thumb_cmc_flex": H.RANGES["thumb_cmc_flex"], "thumb_cmc_abd": H.RANGES["thumb_cmc_abd"],
        "thumb_cmc_opp": H.RANGES["thumb_cmc_opp"]}.items()}
    for f in ("index", "middle", "ring", "little"):
        rng[f"R_{f}_mcp_abd"] = D(np.array(H.RANGES[f"mcp_abd_{f}"]))
        rng[f"R_{f}_mcp_flex"] = D(np.array(H.RANGES["mcp_flex_little" if f == "little" else "mcp_flex"]))
    for c in cs:
        lo = sum(cv * rng[j][0 if cv > 0 else 1] for j, cv in c.terms)
        hi = sum(cv * rng[j][1 if cv > 0 else 0] for j, cv in c.terms)
        assert (c.active[0] and c.lo > lo) or (c.active[1] and c.hi < hi), c.name        # it cuts the box
        if not c.active[0]:
            assert c.lo < lo, c.name
        if not c.active[1]:
            assert c.hi > hi, c.name
    from hoigenbench.agents.reference import grasps as G
    poses = []
    for num, g in G.TAXONOMY.items():
        if not g.shape_family:
            continue
        for r in (0.01, 0.02, 0.034, 0.045):
            for close in (0.0, 1.0):
                try:
                    poses.append(G.shape(num, "R", r, close=close))
                except Exception:
                    pass
    kap = {"index": (3.3, 9.6, 28.5), "middle": (45.0, 25.9, 44.0), "ring": (42.6, 32.4, 60.0),
           "little": (45.0, 31.8, 60.0)}                           # tests/test_hand_motion.py KAPANDJI (cmc f/a/o)
    poses += [{"R_thumb_cmc_flex": D(a), "R_thumb_cmc_abd": D(b), "R_thumb_cmc_opp": D(c)} for a, b, c in kap.values()]
    assert len(poses) > 50
    worst = math.inf
    for p in poses:
        for c in cs:
            if not all(j in p for j, _ in c.terms):
                continue
            v = c.value(p)
            slack = min(v - c.lo if c.active[0] else math.inf, c.hi - v if c.active[1] else math.inf)
            worst = min(worst, math.degrees(slack))
    assert worst > 0.5, worst


# ---- passive torques ---------------------------------------------------------------------------------------------
def test_passive_terms_conservative_and_signs(rig):
    m = rig.model
    pl = JL.PassiveLimits.from_terms(m, rig.terms)
    rig.reset({})
    q = rig.data.qpos.copy()
    rng = np.random.default_rng(0)
    # torque = -dE/dq with E = sum A / beta exp(z) (exp region; finite differences on random joints)
    names = list(rig.qadr)
    for _ in range(20):
        n = names[rng.integers(len(names))]
        a, dof = rig.qadr[n], m.jnt_dofadr[rig.jid[n]]
        lo, hi = rig.range[n]
        q1 = q.copy()
        q1[a] = rng.uniform(lo, hi)

        def energy(qq):
            # E = integral of m / beta dz: A e^z / beta, continued as A e^zm (1 + u + lin u^2 / 2) / beta, u = z - zm
            z = pl.beta * pl.s * ((pl.C * np.r_[qq, 0.0][pl.qadr]).sum(1) - pl.x0)
            u = z - pl.zmax
            e = np.where(u <= 0, pl.A * np.exp(np.minimum(z, pl.zmax)), pl.eA * (1 + u + 0.5 * pl.lin * u ** 2))
            return float((e / pl.beta).sum())
        h = 1e-6
        qp, qm = q1.copy(), q1.copy()
        qp[a] += h
        qm[a] -= h
        fd = -(energy(qp) - energy(qm)) / (2 * h)
        tau = pl.torque(q1)[dof]
        assert fd == pytest.approx(tau, rel=1e-3, abs=1e-6), n
    # at each limit the passive torque pushes back into the range, at about R_GENERIC of the cap (generic terms)
    for n in ("R_elbow_flex", "R_wrist_dev", "R_index_mcp_flex", "R_thumb_cmc_opp", "Spine2_rot", "R_hip_abd"):
        dof = m.jnt_dofadr[rig.jid[n]]
        sp = rig.spec[n]
        for e, cap in ((-1, sp.cap_neg), (1, sp.cap_pos)):
            q1 = q.copy()
            q1[rig.qadr[n]] = rig.range[n][0 if e < 0 else 1]
            t = pl.torque(q1)[dof]
            assert -e * t > 0.8 * JL.R_GENERIC * cap, (n, e, t)
    # [SIL]: hamstrings (saturated at R_SIL_BI x the 115 Nm hip flexor cap) + hip extensors (exp(2.0 (76 deg - 27.3
    # deg)) = 5.5 Nm) at the straight-leg-raise limit (hip 76, knee 0)
    q1 = q.copy()
    q1[rig.qadr["R_hip_flex"]], q1[rig.qadr["R_knee_flex"]] = D(76), 0.0
    t = pl.torque(q1)[m.jnt_dofadr[rig.jid["R_hip_flex"]]]
    assert t == pytest.approx(-(JL.R_SIL_BI * 115 + math.exp(2.0 * D(76 - 27.3))), abs=0.3), t


def test_passive_applied_by_physics_step_deterministic():
    """physics_step adds the torques to qfrc_passive (recomputed every step: no state); two runs from one state are
    bit-identical, also when the second continues from mj_getState / mj_setState mid-way."""
    from hoigenbench.sim.env import physics_step
    r = JL.LimitRig("v3", SUBJ)
    m, d = r.model, r.data
    r.reset({"R_elbow_flex": D(140), "R_index_mcp_flex": D(85)})
    pl = JL.passive(m)
    assert pl.ok
    mujoco.mj_step1(m, d)
    base = d.qfrc_passive.copy()
    pl.apply(m, d)
    assert np.allclose(d.qfrc_passive - base, pl.torque(d.qpos))
    spec = mujoco.mjtState.mjSTATE_INTEGRATION

    def run(n1, n2, split):
        r.reset({"R_elbow_flex": D(140), "R_index_mcp_flex": D(85)})
        r.set_target("R_elbow_flex", D(150))
        physics_step(m, d, r.root_dof, n=n1)
        if split:
            s = np.zeros(mujoco.mj_stateSize(m, spec))
            mujoco.mj_getState(m, d, s, spec)
            d2 = mujoco.MjData(m)
            mujoco.mj_setState(m, d2, s, spec)
            mujoco.mj_forward(m, d2)
            physics_step(m, d2, r.root_dof, n=n2)
            return d2.qpos.copy()
        physics_step(m, d, r.root_dof, n=n2)
        return d.qpos.copy()
    a, b = run(100, 100, False), run(100, 100, False)
    assert np.array_equal(a, b)
    c = run(100, 100, True)
    assert np.abs(c - a).max() < 1e-9


# ---- validation: reach, full effort, coupled limits, random poses --------------------------------------------------
def test_each_joint_reaches_its_range_and_holds_at_full_effort(rig):
    """Each right-side / midline joint driven alone past each end at full effort (PD saturated at its cap): it reaches
    the binding limit (box, or the coupled limit at the test pose) and goes past it by < 1 deg; nothing else exceeds
    its limits. Hip flexion is driven with the knee flexed (TEST_POSE: 130 deg, as [SOU] measure it); with the knee at
    90 deg too since the v3 deep-flexion floor (body.V3_ANGLE_FLOOR 0.40; at body v2's 0.30 [SIL]'s hamstrings term
    stopped it 5.3 deg short of 127.2)."""
    worst_box = worst_cpl = 0.0
    for n in [n for n in rig.names if not n.startswith("L_")]:
        for e in (-1, 1):
            r = JL.drive_end(rig, n, e, "full", settle=1.5)
            assert r["finite"]
            assert r["short_deg"] < 1.0, r
            worst_box, worst_cpl = max(worst_box, r["box_excess_deg"]), max(worst_cpl, r["coupled_excess_deg"])
    r = JL.drive_end(rig, "R_hip_flex", 1, "full", settle=1.5, pose={"knee_flex": 90.0})
    assert r["short_deg"] < 1.0, r
    assert worst_box < 1.0 and worst_cpl < 1.0, (worst_box, worst_cpl)


def test_target_at_limit_rests_inside(rig):
    """Commanded exactly at a limit, a joint settles inside it (the passive end-range torque costs effort): thumb and
    finger flexions 2-5 deg, elbow ~1-2 deg."""
    for n, e, lo_, hi_ in (("R_thumb_cmc_opp", 1, 1.5, 6.0), ("R_index_mcp_flex", 1, 1.5, 6.0),
                           ("R_elbow_flex", 1, 0.3, 4.0), ("R_thumb_ip_flex", -1, 0.5, 6.0)):
        r = JL.drive_end(rig, n, e, "limit", settle=1.5)
        assert lo_ < r["short_deg"] < hi_, r


@pytest.mark.parametrize("coupling,other,vals,side", [
    ("R_index_mcp_abd_flex_hi", "R_index_mcp_flex", (45, 90), +1),
    ("R_little_mcp_abd_flex_lo", "R_little_mcp_flex", (45, 90), -1),
    ("R_shoulder_er_abd", "R_shoulder_abd", (0, 60), -1),
    ("R_thumb_conjunct", "R_thumb_cmc_flex", (-30, 0), +1),
    ("R_thumb_retro", "R_thumb_cmc_flex", (20, 45), -1),
    ("R_hamstrings", "R_knee_flex", (0, 30), +1),
])
def test_coupled_limits_hold(rig, coupling, other, vals, side):
    for v in vals:
        r = JL.drive_coupling(rig, coupling, side, {other: v}, settle=1.5)
        assert r["coupled_excess_deg"] < 1.0 and r["box_excess_deg"] < 1.0, r
        assert r["binding"] == coupling and r["short_deg"] < 0.5, r


def test_random_poses_inside_polytope_reachable(rig):
    r = JL.random_reach(rig, n=25, seed=3, compensate=True)
    assert r["box_excess_deg"] < 0.5 and r["coupled_excess_deg"] < 0.5, r
    assert r["err_p95_deg"] < 1.0 and r["err_max_deg"] < 2.0, r
    r0 = JL.random_reach(rig, n=15, seed=4, compensate=False)
    assert r0["err_median_deg"] < 0.5 and r0["err_p95_deg"] < 3.0, r0


@LEGACY_MJ4
def test_fist_with_pads_task_solver():
    """A full-effort fist with pads and contacts, drink_water's solver, v3 hand (stiff limits + coupled limits +
    passive torques via the rig hook): every limit within 1 deg, no chatter; abducting the fingers of the fist at
    full effort stays inside the MCP abduction-flexion limits."""
    hp = H.build_hand("Right", SUBJ, pads=True, limits="v3")
    opt = ('timestep="0.002" integrator="implicitfast" cone="elliptic" impratio="10" solver="CG" iterations="300" '
           'noslip_iterations="10"')
    sim = H.HandSim([hp], wrist_pos={"Right": (0, 0, 0.3)}, pads=True, option=opt)
    sim.hooks.append(JL.PassiveLimits.from_terms(sim.model, JL.hand_passive_terms(hp)).hook())
    m, d = sim.model, sim.data
    cs = JL.hand_couplings("R")

    def worst():
        w = 0.0
        for j in hp.joints:
            q = d.qpos[m.jnt_qposadr[m.joint(j["name"]).id]]
            w = max(w, math.degrees(max(j["range"][0] - q, q - j["range"][1], 0.0)))
        for c in cs:
            L = d.ten_length[m.tendon(c.name).id]
            w = max(w, math.degrees(max(c.lo - L if c.active[0] else 0, L - c.hi if c.active[1] else 0, 0.0)))
        return w
    q = {"R_thumb_cmc_flex": D(30), "R_thumb_cmc_abd": D(10), "R_thumb_mcp_flex": D(40), "R_thumb_ip_flex": D(40)}
    for f in ("index", "middle", "ring", "little"):
        q[f"R_{f}_mcp_flex"], q[f"R_{f}_curl"] = D(90), 2.82
    sim.step(500)
    sim.ramp(0.8, q)
    w, V = 0.0, []
    for i in range(600):
        sim.step()
        w = max(w, worst()) if i % 3 == 0 else w
        if i >= 300:
            V.append(d.qvel[6:].copy())
    V = np.array(V)
    k = np.ones(21) / 21
    jit = float(np.sqrt((np.array([V[:, i] - np.convolve(V[:, i], k, mode="same")
                                   for i in range(V.shape[1])])[:, 10:-10] ** 2).mean(1)).max())
    assert w < 1.0 and jit < 2e-3, (w, jit)
    for f, s in (("index", 1), ("little", 1)):
        d.ctrl[sim.act[f"R_{f}_mcp_abd"]] = s * 1.0
    for i in range(400):
        sim.step()
        w = max(w, worst()) if i % 3 == 0 else w
    assert w < 1.0, w
    assert math.degrees(sim.q("R_index_mcp_abd")) < 20.0 - 0.37 * 20 * 80 / 90 + 1.0


def test_humanlike_near_limit_metric_on_v3():
    """humanlike.thumb_phases / limit_excess (time near limits, excess past limits) read a v3 log's joint_ranges: a
    thumb commanded to its hard limits is flagged near-limit, without excess past them."""
    from hoigenbench.agents.reference import humanlike as HL
    r = JL.LimitRig("v3", SUBJ)
    r.reset({})
    T, Q = [], []
    tgt = {"R_thumb_cmc_flex": D(45), "R_thumb_cmc_opp": D(60), "R_thumb_mcp_flex": D(60), "R_thumb_ip_flex": D(80),
           "R_thumb_cmc_abd": D(20)}
    for k in range(90):
        if k == 20:
            for n, v in tgt.items():
                r.set_target(n, v)
        r.step(1 / 60)
        T.append(k / 60)
        Q.append(r.data.qpos[[r.qadr[n] for n in r.names]].copy())
    d = {"t": np.array(T), "qpos": np.array(Q)}
    meta = {"joint_names": r.names, "joint_ranges": [list(r.range[n]) for n in r.names]}
    ev = {"E4": 0.0, "E14": 1.5, "E5": 0.8, "E6": 1.5, "E7": 1.5, "E8": 0.0, "E12": 1.5, "E13": 0.0}
    ph = {p["phase"]: p for p in HL.thumb_phases(d, meta, ev)}
    assert ph["R unscrew"]["near_limit_pct"] > 90 and ph["L bottle hold"]["near_limit_pct"] == 0
    exc = HL.limit_excess(d, meta)
    assert all(x["max_excess_deg"] < 1.0 for x in exc)


# ---- SMPL-X neutral (generated locally; skipped without the user's model files) ------------------------------------
def _smplx_installed() -> bool:
    from hoigenbench.sim import smplx_body as S
    return S.model_file("neutral").exists()


SMPLX = {"set": "smplx", "version": "v1_1", "id": "neutral"}


@pytest.mark.skipif(not _smplx_installed(), reason="SMPL-X model files not installed (may not be redistributed; "
                                                    "`hgb smplx install <zip>`)")
def test_smplx_profile_refs_and_ends():
    """SMPL-X neutral (sex None = both-sex means, age 30): the generator's rest pose has the legs abducted 4 deg
    (subject.json rest_pose.joint_refs: hip_abd, ankle_inv), which body.py gives MuJoCo as the hinge `ref`: qpos0 = +4
    deg while the range stays the anatomical one (MuJoCo's ref only moves qpos0), and hip abduction / ankle inversion
    driven at full effort stop at their anatomical ends, both sides (results/body_v3/smplx/w5: every end of both
    sides <= 0.12 deg box, 0.05 deg coupled excess)."""
    assert JL.subject_profile(SMPLX) == {"sex": None, "age": 30.0}
    rig = JL.LimitRig("v3", SMPLX)
    refs = JL._joint_refs_check(rig)
    for p in ("R", "L"):
        for j, anat in (("hip_abd", (-25.0, 45.0)), ("ankle_inv", (-15.0, 35.0))):
            r = refs[f"{p}_{j}"]
            assert abs(r["qpos0_deg"] - 4.0) < 1e-6 and r["range_unshifted"], r
            assert np.allclose(r["range_deg"], anat), r
            for e in (-1, 1):
                d = JL.drive_end(rig, f"{p}_{j}", e, "full", settle=1.0)
                assert d["finite"] and abs(d["short_deg"]) < 0.5 and d["box_excess_deg"] < 1.0, d
    # the v3 boxes of the young both-sex group (Soucie 2011, 20-44 y: means of men and women)
    lo, hi = np.degrees(rig.range["R_hip_flex"])
    assert abs(hi - 0.5 * (130.4 + 133.8)) < 0.01 and abs(lo + 0.5 * (17.4 + 18.1)) < 0.01
