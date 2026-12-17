"""The classified no-glue audit (hoigenbench/skills/audit.py) on a tiny hand-written scene: object-internal
mechanisms pass, anything between the body and an object fails, holders fail. The real drink_water scene is checked
by `python -m hoigenbench.agents.adl.devrun --audit` (audit OK on 2026-11-13: 54 object-internal items, 21
collision primitives inside the visible envelope, 3 proxies, the ThreadHook)."""
from __future__ import annotations

import mujoco
import numpy as np
import pytest

from hoigenbench.skills.audit import audit_run, object_groups

XML = """
<mujoco>
  <worldbody>
    <body name="table" pos="0 0 0.7"><geom name="table_top" type="box" size="0.5 0.4 0.02" rgba="0.6 0.4 0.2 1"/></body>
    <body name="Hips" pos="0 -0.5 0.8">
      <geom name="pelvis" type="sphere" size="0.1" rgba="1 0.8 0.7 1"/>
      <body name="RightHand" pos="0.2 0.3 0.1"><geom name="palm" type="sphere" size="0.03" rgba="1 0.8 0.7 1"/></body>
    </body>
    <body name="bottle" pos="0 0 0.75"><freejoint/>
      <geom name="bottle_vis" type="cylinder" size="0.034 0.075" rgba="0.5 0.5 1 0.5" contype="0" conaffinity="0"/>
      <geom name="bottle_col" type="cylinder" size="0.033 0.074" group="3" rgba="0 0 0 0"/>
      <body name="bottle_neck" pos="0 0 0.08"><geom name="bottle_neck_core" type="cylinder" size="0.013 0.01" group="3"/></body>
    </body>
    <body name="cap" pos="0 0 0.86"><freejoint/><geom name="cap_g" type="cylinder" size="0.015 0.008" rgba="1 0 0 1"/></body>
    <body name="cup" pos="0.2 0 0.75"><freejoint/><geom name="cup_g" type="cylinder" size="0.03 0.04" rgba="1 1 1 1"/></body>
    HOLDER
  </worldbody>
  <equality>
    <weld name="bottle_thread_weld" body1="bottle_neck" body2="cap"/>
    EXTRA
  </equality>
</mujoco>
"""
INFO = {"object_names": ["bottle", "cap", "cup"], "constants": {"objects": {"bottle": {"fill_count": 10}, "cup": {}}}}


class FakeEnv:
    def __init__(self, m, hooks=()):
        self.model, self.data, self.hooks, self.assist, self.info = m, mujoco.MjData(m), list(hooks), None, INFO
        mujoco.mj_forward(m, self.data)


def build(holder="", extra=""):
    m = mujoco.MjModel.from_xml_string(XML.replace("HOLDER", holder).replace("EXTRA", extra))
    return m, FakeEnv(m)


def test_groups_and_internal_mechanism_pass():
    m, env = build()
    g = object_groups(m, INFO)
    names = {mujoco.mj_id2name(m, mujoco.mjtObj.mjOBJ_BODY, b): v for b, v in g.items()}
    assert names["Hips"] == names["RightHand"] == "human" and names["table"] == "furniture"
    assert names["bottle_neck"] == "bottle" and names["cap"] == "bottle" and names["cup"] == "cup"
    rep = audit_run(m, env, INFO)
    assert rep["ok"], rep["violations"]
    kinds = {(i["kind"], i["verdict"]) for i in rep["items"]}
    assert ("equality", "allowed") in kinds and ("hidden_collider", "allowed") in kinds


def test_hand_weld_and_holder_fail():
    m, env = build(holder='<body name="assist_bottle" mocap="true" pos="0 0 1"><geom type="sphere" size="0.01" contype="0" conaffinity="0"/></body>',
                   extra='<weld name="hold" body1="RightHand" body2="cup"/><weld name="hb" body1="assist_bottle" body2="bottle"/>')
    rep = audit_run(m, env, INFO)
    assert not rep["ok"]
    reasons = " | ".join(i["reason"] for i in rep["violations"])
    assert "acts on the body" in reasons and "mocap" in reasons and "different objects" in reasons


def test_cross_object_weld_fails():
    m, env = build(extra='<weld name="glue" body1="cup" body2="bottle"/>')
    rep = audit_run(m, env, INFO)
    assert any("different objects" in i["reason"] for i in rep["violations"])


def test_assist_hook_fails():
    m, env = build()

    class Assist:
        pass
    env.assist = Assist()
    env.hooks = [env.assist]
    rep = audit_run(m, env, INFO)
    assert any("assist" in i["reason"] for i in rep["violations"])


# ---- rule 3p: particle-fill cohesion (2026-11-21; E6p variant B) --------------------------------------------------------
JAM_R, JAM_M = 0.004, 0.000362          # jam particle: r 4 mm, 0.36 g (weight 3.55 mN)


def fill_scene(n=3, mode="selective", s=0.0095, gap=0.0015, shrink=0.0005, child_bits='contype="256" conaffinity="256"',
               child_alpha="0", per_particle=None, skip=()):
    """A jar with an n-particle jam fill (entity "jam") next to a body (Hips + palm, contype / conaffinity 1); each
    particle's adhesion is either on a jointless child sphere selected by bitmask (selective) or on the particle's own
    collision sphere (plain)."""
    bodies, acts, specs = [], [], []
    for i in range(n):
        nm = f"jam_p{i:03d}"
        si = s if per_particle is None else per_particle[i]
        if mode == "selective":
            kid = (f'<body name="{nm}_c"><geom name="{nm}_c" type="sphere" size="{JAM_R - shrink}" mass="1e-9" condim="1" '
                   f'margin="0" gap="{gap}" {child_bits} group="3" rgba="0 0 0 {child_alpha}"/></body>')
            body, geom, extra = f"{nm}_c", f"{nm}_c", ""
        else:
            kid, body, geom, extra = "", nm, nm, f'margin="0" gap="{gap}"'
        bodies.append(f'<body name="{nm}" pos="{0.3 + 0.009 * i} 0 0.76"><freejoint/><geom name="{nm}" type="sphere" '
                      f'size="{JAM_R}" mass="{JAM_M}" contype="2" conaffinity="3" {extra} rgba="0.6 0 0.1 1"/>{kid}</body>')
        if i in skip:
            continue
        an = f"{body}_adh"
        acts.append(f'<general name="{an}" body="{body}" gainprm="0" biastype="affine" biasprm="{si} 0 0" ctrlrange="0 1"/>')
        specs.append({"actuator": an, "strength": si, "margin": 0.0, "gap": gap, "patch_geoms": [geom],
                      "kind": "cohesion" if mode == "selective" else "plain",
                      "patch": {"pos": [0, 0, 0], "size": [JAM_R] * 3}, "refs": ["Peinado 2012 T2 (tau_y 108-190 Pa)"]})
    xml = f"""
<mujoco>
  <worldbody>
    <body name="table" pos="0 0 0.7"><geom name="table_top" type="box" size="0.5 0.4 0.02" rgba="0.6 0.4 0.2 1"/></body>
    <body name="Hips" pos="0 -0.5 0.8">
      <geom name="pelvis" type="sphere" size="0.1" rgba="1 0.8 0.7 1"/>
      <body name="RightHand" pos="0.2 0.3 0.1"><geom name="palm" type="sphere" size="0.03" rgba="1 0.8 0.7 1"/></body>
    </body>
    <body name="jar" pos="0.3 0.1 0.75"><freejoint/><geom name="jar_g" type="cylinder" size="0.04 0.04" rgba="1 1 1 1"/></body>
    {''.join(bodies)}
  </worldbody>
  <actuator>{''.join(acts)}</actuator>
</mujoco>"""
    info = {"object_names": ["jar"], "particle_entity": "jam", "actuator_names": [],
            "constants": {"objects": {"jar": {"particles": {"entity": "jam", "N": n, "radius": JAM_R, "mass_each": JAM_M},
                                              "adhesion": specs}}}}
    m = mujoco.MjModel.from_xml_string(xml)
    env = FakeEnv(m)
    env.info = info
    return m, env, info


def _adh(rep):
    return [i for i in rep["items"] if i["kind"] == "adhesion"]


def test_fill_cohesion_selective_passes():
    m, env, info = fill_scene()
    rep = audit_run(m, env, info)
    adh = _adh(rep)
    assert len(adh) == 3 and all(i["verdict"] == "allowed" and "rule 3p" in i["reason"] for i in adh), adh
    assert rep["ok"], rep["violations"]


@pytest.mark.parametrize("kw, why", [
    (dict(mode="plain", gap=0.0005), "can touch the body"),                       # plain per-particle: meets the skin
    (dict(child_bits='contype="256" conaffinity="257"'), "can touch the body"),   # bitmask reaches the palm
    (dict(per_particle=[0.0095, 0.0095, 0.012]), "per-particle values"),
    (dict(skip=(1,)), "on 2 of the fill's 3 particles"),
    (dict(s=0.06), "x the particle's weight"),                                     # > 15 W (53 mN)
    (dict(gap=0.003), "reaches"),                                                  # pulls 2.5 mm past the surface
    (dict(child_alpha="1"), "condim 1 and invisible"),
])
def test_fill_cohesion_violations(kw, why):
    m, env, info = fill_scene(**kw)
    rep = audit_run(m, env, info)
    assert not rep["ok"]
    assert any(why in i["reason"] for i in rep["violations"]), [i["reason"] for i in rep["violations"]]


# ---- rule 3f: stress-driven fracture (2026-11-21; F7's FractureHook) -----------------------------------------------------
from hoigenbench.sim.objects._f7_fracture import Blade, FractureHook, Interface  # noqa: E402

LIG = [(0.02, y, z) for y in (-0.008, 0.008) for z in (-0.008, 0.008)]        # 4 ligaments on the interface x = 0.02
FIBERS = [f"loaf_f0_{i}" for i in range(len(LIG))]
SLIDES, BALL = ["loaf_i0_sx", "loaf_i0_sy", "loaf_i0_sz"], "loaf_i0_b"


def frac_scene(palm_bits='contype="1" conaffinity="1"', extra_body="", child_extra="", pair="", decl=None,
               kappa=5e6, blade=("knife", ["knife_blade"]), iface=None, hook_cls=FractureHook, hooks=None, mod=None):
    """A 2-cell loaf (root `loaf` + child `loaf_s1` on 3 slides + a ball, 4 ligament fibers on the root, conaffinity 32)
    next to a knife whose blade geom has contype 16 | 32, a cup and a body (Hips + palm). Returns (model, env, info, hook)."""
    fib = "".join(f'<geom name="{g}" type="capsule" size="0.0008 0.002" pos="{p[0]} {p[1]} {p[2]}" '
                  f'quat="0.70710678 0 0.70710678 0" mass="0" contype="0" conaffinity="32" condim="1" rgba="1 0 0 1"/>'
                  for g, p in zip(FIBERS, LIG))
    jn = "".join(f'<joint name="{j}" type="slide" axis="{a}" pos="-0.02 0 0" stiffness="100" armature="0.02" damping="1"/>'
                 for j, a in zip(SLIDES, ("1 0 0", "0 1 0", "0 0 1")))
    xml = f"""
<mujoco>
  <worldbody>
    <body name="table" pos="0 0 0.7"><geom name="table_top" type="box" size="0.5 0.4 0.02" rgba="0.6 0.4 0.2 1"/></body>
    <body name="Hips" pos="0 -0.5 0.8">
      <geom name="pelvis" type="sphere" size="0.1" rgba="1 0.8 0.7 1"/>
      <body name="RightHand" pos="0.2 0.3 0.1"><geom name="palm" type="sphere" size="0.03" {palm_bits} rgba="1 0.8 0.7 1"/></body>
    </body>
    <body name="loaf" pos="0 0 0.76"><freejoint/>
      <geom name="loaf_c0" type="box" size="0.02 0.02 0.02" mass="0.05" contype="16" conaffinity="17" rgba="0.8 0.6 0.3 1"/>
      {fib}
      <body name="loaf_s1" pos="0.04 0 0">{jn}<joint name="{BALL}" type="ball" pos="-0.02 0 0" stiffness="100" armature="0.01" damping="1"/>
        {child_extra}<geom name="loaf_c1" type="box" size="0.02 0.02 0.02" mass="0.05" contype="16" conaffinity="17" rgba="0.8 0.6 0.3 1"/>
      </body>
    </body>
    <body name="knife" pos="0.2 0 0.76"><freejoint/>
      <geom name="knife_blade" type="box" size="0.1 0.02 0.001" mass="0.1" contype="48" conaffinity="17" rgba="0.8 0.8 0.8 1"/>
    </body>
    <body name="cup" pos="-0.2 0 0.76"><joint name="cup_slide" type="slide" axis="1 0 0" stiffness="100"/>
      <geom name="cup_g" type="cylinder" size="0.03 0.04" rgba="1 1 1 1"/></body>
    {extra_body}
  </worldbody>
  <contact>{pair}</contact>
</mujoco>"""
    m = mujoco.MjModel.from_xml_string(xml)
    fr = {"model": "bonded lattice, blade-pressure criterion", "cell_bodies": ["loaf", "loaf_s1"], "n_ligaments": [4],
          "lig_pitch": 0.005, "kappa_N_m3": kappa, "sigma_skin_Pa": 0.5e6, "sigma_flesh_Pa": 0.18e6,
          "blades": [{"body": blade[0], "geoms": list(blade[1]), "edge_width": 1e-4}],
          "labels": {"sigma_skin": "sourced: Li 2012 exocarp tension failure 0.421-0.582 MPa",
                     "sigma_flesh": "sourced: Li 2012 mesocarp compression failure 0.122-0.229 MPa"}}
    if decl is not None:
        fr = decl(fr)
    loaf = {"parts": ["loaf"]} | ({"fracture": fr} if fr is not None else {})
    info = {"object_names": ["loaf", "knife", "cup"], "actuator_names": [],
            "constants": {"objects": {"loaf": loaf, "knife": {}, "cup": {}}}}
    it = dict(key="i0", parent="loaf", child="loaf_s1", slides=SLIDES, ball=BALL, anchor=(0.02, 0, 0), normal_axis=0,
              pts=np.asarray(LIG), area=np.full(4, 1e-4), sigma=np.array([0.5e6, 0.18e6, 0.18e6, 0.5e6]), fibers=FIBERS)
    it.update(iface or {})
    h = hook_cls("loaf", [Interface(**it)], [Blade(body=blade[0], geoms=list(blade[1]), p0=(-0.1, -0.02, 0),
                                                    p1=(0.1, -0.02, 0), cut_dir=(0, -1, 0), edge_width=1e-4)],
                 kappa=kappa, delta=0.005)
    env = FakeEnv(m)
    env.info = info
    h.bind(m, env.data)
    h.reset(m, env.data)
    env.hooks = [h] if hooks is None else hooks
    if mod is not None:
        mod(h, m, env)
    return m, env, info, h


def _frac(rep):
    return [i for i in rep["items"] if i["kind"] == "fracture"]


def test_fracture_declared_passes():
    m, env, info, h = frac_scene()
    rep = audit_run(m, env, info)
    fr = _frac(rep)
    assert rep["ok"], rep["violations"]
    assert len(fr) == 1 and fr[0]["verdict"] == "allowed" and "rule 3f" in fr[0]["reason"], fr


def test_fracture_after_cut_passes():
    """A ligament failed by the law (fiber bits 0, intact False, through the hook's own state path) stays allowed."""
    m, env, info, h = frac_scene()
    h.set_state(m, env.data, {"intact": [[0, 1, 1, 1]], "sep": [False], "Ff": [0.0] * 4})
    rep = audit_run(m, env, info)
    assert rep["ok"], rep["violations"]
    assert "1 ligaments failed" in _frac(rep)[0]["reason"]


class TimedCut(FractureHook):
    """A timer trigger: fails every ligament after 1 s, whatever the blade does."""
    def before_step(self, model, data):
        if data.time > 1.0:
            for o in self.intact:
                o[:] = False
        super().before_step(model, data)


class TimedFractureRelease:
    """Not the audited law: a hook that would separate the loaf on a timer."""
    obj = "loaf"

    def before_step(self, model, data):
        pass


def _set_sigma(h, m, env):
    h.sigma[:] = 0.01e6                                   # strength lowered at run time (criterion's copy)


def _set_both_sigma(h, m, env):
    h.sigma[:] = 0.01e6
    h.ifs[0].sigma[:] = 0.01e6


def _set_edge(h, m, env):
    h.B[0]["w"] = 1e-5                                    # the criterion's edge width (pressure x10) changed at run time


def _cut_by_script(h, m, env):
    g = m.geom(FIBERS[0]).id
    m.geom_contype[g] = m.geom_conaffinity[g] = 0         # a fiber 'cut' outside the blade-pressure law


def _patch(h, m, env):
    h._fracture = lambda model, data: None                # instance override of the law


@pytest.mark.parametrize("kw, why", [
    (dict(decl=lambda fr: None), "undeclared fracture"),
    (dict(hooks=[]), "no FractureHook runs it"),
    (dict(decl=lambda fr: fr | {"labels": {"sigma_skin": fr["labels"]["sigma_skin"], "sigma_flesh": "chosen"}}),
     "not a sourced material constant"),
    (dict(decl=lambda fr: fr | {"sigma_flesh_Pa": 0.25e6}), "not one of the declared sourced strengths"),
    (dict(hook_cls=TimedCut), "not the audited law"),
    (dict(mod=lambda h, m, env: env.hooks.__setitem__(0, TimedFractureRelease())), "not the audited law"),
    (dict(mod=_patch), "overridden"),
    (dict(palm_bits='contype="33" conaffinity="1"'), "can meet palm"),             # a fiber meets the hand
    (dict(pair='<pair geom1="loaf_f0_0" geom2="table_top"/>'), "explicit contact pair joins fiber"),
    (dict(blade=("RightHand", ["palm"])), "a blade must be a tool"),
    (dict(blade=("loaf", ["loaf_c0"])), "a blade must be a tool"),
    (dict(decl=lambda fr: fr | {"blades": []}), "not the declared constants.fracture.blades"),
    (dict(blade=("cup", ["cup_g"])), "not a thin blade"),                          # a 60 mm cup declared a blade
    (dict(iface={"slides": ["cup_slide", SLIDES[1], SLIDES[2]]}), "not exactly its own 3 slides"),
    (dict(iface={"child": "cup"}), "not loaf's own tree"),
    (dict(iface={"slides": [SLIDES[0], SLIDES[1], SLIDES[1]]}), "not exactly its own 3 slides"),   # z slide unbonded
    (dict(kappa=1e2), "pre-cut piece"),
    (dict(mod=_set_sigma), "not one of the declared sourced strengths"),
    (dict(mod=_set_both_sigma), "not one of the declared sourced strengths"),
    (dict(mod=_set_edge), "changed at run time"),
    (dict(mod=_cut_by_script), "do not follow the law's state"),
])
def test_fracture_violations(kw, why):
    m, env, info, h = frac_scene(**kw)
    rep = audit_run(m, env, info)
    assert not rep["ok"]
    assert any(why in i["reason"] for i in rep["violations"]), [i["reason"] for i in rep["violations"]]
