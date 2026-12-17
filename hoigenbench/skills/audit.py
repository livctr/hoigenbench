"""No-glue audit of a policy run's compiled scene, classified item by item.

    rep = audit_run(model, env=env, info=info)      # env: the hoigenbench Env (hooks, assist); info: env.info
    rep["ok"]            True iff no item has verdict "violation"
    rep["items"]         every flagged item: {"kind", "name", "bodies", "groups", "verdict", "reason"}
    rep["violations"]    the items with verdict "violation"
    rep["counts"]        per kind / verdict
    rep["base"]          hoigenbench/validation/cup_of_water.audit's raw report (its rules assume one guarded object)

The rule (2026-11-13):
* Allowed: an object-internal mechanism constraint that models a real mechanical joint of the object (thread,
  hinge, slider, latch). It may couple only the object's own parts (e.g. a bottle and its cap, its water), or the
  object to the fixture it is mounted on (a door to its frame) when the object declares that mounting.
* Forbidden: anything acting between the body and anything else (equalities, mocap welds, contact pairs that add
  grip, excludes that remove contact, gravity compensation on objects, actuators on non-human transmissions,
  runtime hooks that are not an object's own mechanism), holders or welds that stand in for a grasp, and anything
  on the world or furniture that is not that object's own mounting. The assist flag on is a violation.
* Invisible colliders (group >= 3 or alpha 0) are allowed when they belong to an object and can touch only that
  object's own parts (pair-only proxies), furniture or the floor, or when they are the object's ordinary collision
  primitives lying inside the envelope of its visible geoms (+3 mm; the MuJoCo convention of a visual mesh over
  group-3 primitives); a hidden collider sticking out of the visible shape that can touch a hand or another object
  is a violation (it would carry forces a person cannot see). The envelope test is done in the owning object's root-body
  frame (mesh geoms by their vertices, primitives by their local boxes), so it does not depend on how the object is
  turned in the world; it needs a posed MjData: given one that was never forwarded (all geom frames zero), audit_run
  poses a copy at the env's reset state (env.scene.initial_state(), else qpos0) with mj_kinematics.
* Human-object explicit pairs are allowed only as the skin's own contact with friction scaled by f <= 1 (contact v3's
  material table; the base audit's rule); human-human pairs / excludes are self-collision; human-furniture pairs
  are the seat tissue.
* Adhesion actuators (body transmission) are allowed only as an object's adhesive material (rule R1,
  2026-11-14): on a non-human object's own patch body, outside the policy's action vector, with a constant force (a
  constant bias, independent of ctrl), the patch exactly the declared geoms and box (not the whole object),
  strength / margin / gap equal to the declared, sourced
  spec in the object's constants (adhesion_verdict). Anything else (on the hand, drivable, unspecified) is a violation.
* Particle-fill cohesion (rule 3p, 2026-11-21): a declared, constant, sourced adhesion of an object's
  particle fill (jam, paste, yogurt) is allowed on fill-fill and fill-surface / tool contacts only, NEVER on body or
  skin geoms (bitmask-selective: the paste's variant B, jointless child spheres per particle). It replaces the patch-box /
  footprint test for fill bodies; see _fill_cohesion_verdict.
* Stress-driven fracture (rule 3f, 2026-11-21): a cuttable object's
  FractureHook (hoigenbench/sim/objects/_f7_fracture.py: a bonded lattice whose ligaments fail only where a blade's
  contact pressure exceeds a sourced strength) is allowed iff it is the unmodified audited law (no subclass, no patched
  method: no time / script trigger), declared in constants.objects[obj].fracture with constant, sourced strengths
  (each hook strength equals a declared sigma_<m>_Pa labelled "sourced: <ref>"), kappa / ligament pitch / blades as
  declared, its interfaces in the object's own kinematic tree (child hangs on parent by exactly its 3 slides + ball,
  bond holds the piece: no pre-cut piece), its fibers on the object's own cells and able to meet ONLY the declared blade
  geoms (thin, <= 5 mm) of another, non-human object (bitmask + explicit pairs), and its bound ids / fiber bits
  consistent with the law's state. A FractureHook that fails any of this, a fracture-like hook of another class, or a
  declared fracture that no FractureHook runs is a violation; see fracture_verdict.

Object groups: every entity in info["object_names"] is a body; parts of one object (a bottle's cap, its water) are
grouped by the object's constants (`constants["objects"][name]["parts"]` when published) or, failing that, by the
mechanism declarations themselves: an equality whose name starts with an object's name couples that object's parts,
and the particle bodies belong to the object whose constants list the particles. `mounts={"door": "frame"}` names
allowed object-to-fixture couplings. Furniture bodies are those named in constants ("table", "chair") and the floor.
"""
from __future__ import annotations

import re
from collections import Counter

import numpy as np

HUMAN_ROOT = "Hips"
FURNITURE = ("table", "chair", "floor", "world")
MECHANISM_HOOK_MODULES = ("hoigenbench.sim.objects",)
ENVELOPE_TOL = 0.003            # m: a hidden collision primitive may stick out of the visible shape by this much
# adhesion as a constrained material model (rule R1, 2026-11-14): see adhesion_verdict
ADHESION_NUM_RTOL = 1e-6        # gain / margin / gap / ctrl must equal the declared spec to this relative tolerance
ADHESION_PATCH_TOL = 0.001      # m: the patch geoms' extent may differ from the declared patch box by this much
ADHESION_MAX_COVER = 0.9        # a patch covering >= 90 % of the object's footprint is "the whole object"
FILL_ADHESION_MAX_W = 15.0       # rule 3p: a fill particle's adhesion <= 15 x its weight (jam 1.5-14 W)
# rule 3f (stress-driven fracture): see fracture_verdict
FRACTURE_MAX_SAG = 0.001        # m: an intact interface holds its piece's own weight within 1 mm (else a pre-cut piece)
FRACTURE_EDGE_MIN = 1e-6        # m: a declared blade edge is no sharper than 1 um (sharp edges 1-10 um, McCarthy 2007)
FRACTURE_BLADE_MAX_T = 0.005    # m: a blade geom is thin (knife spine 2 mm): no board, block or slab declared a blade
FRACTURE_LAW = ("bind", "reset", "before_step", "after_step", "get_state", "set_state", "_sums", "_apply",
                "_fiber_forces", "_fracture", "_separate")   # the audited methods: no instance or foreign override



def _flex_bodies(m, fi: int) -> list[int]:
    """The bodies a flex's vertices move with: its vertex bodies, or, for an interpolated flex (dof="trilinear" /
    "quadratic", flex_nodenum > 0), whose vertices are not bodies (flex_vertbodyid = -1), its node bodies."""
    va, vn = int(m.flex_vertadr[fi]), int(m.flex_vertnum[fi])
    out = {int(b) for b in m.flex_vertbodyid[va:va + vn] if int(b) >= 0}
    nn = int(m.flex_nodenum[fi]) if hasattr(m, "flex_nodenum") else 0
    if nn:
        na = int(m.flex_nodeadr[fi])
        out |= {int(b) for b in m.flex_nodebodyid[na:na + nn]}
    return sorted(out) if out else [0]

def _subtree(m, root: str) -> set[int]:
    import mujoco
    rid = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_BODY, root)
    if rid < 0:
        return set()
    out = {rid}
    changed = True
    while changed:
        changed = False
        for b in range(m.nbody):
            if b not in out and int(m.body_parentid[b]) in out:
                out.add(b)
                changed = True
    return out


def object_groups(m, info: dict | None) -> dict[int, str]:
    """body id -> group name ("human", an object name, "furniture", "world", or the body's own name)."""
    import mujoco
    bname = lambda b: mujoco.mj_id2name(m, mujoco.mjtObj.mjOBJ_BODY, int(b)) or f"body{int(b)}"
    g: dict[int, str] = {}
    for b in _subtree(m, HUMAN_ROOT):
        g[b] = "human"
    g[0] = "world"
    names = list((info or {}).get("object_names", []))
    consts = ((info or {}).get("constants") or {}).get("objects") or {}
    # parts declared by the constants, else by equality names (bottle_thread_weld couples bottle and cap)
    owner: dict[str, str] = {n: n for n in names}
    for n in names:
        for p in (consts.get(n) or {}).get("parts", []) or []:
            owner[p] = n
    for i in range(m.neq):
        en = mujoco.mj_id2name(m, mujoco.mjtObj.mjOBJ_EQUALITY, i) or ""
        for n in names:
            if en.startswith(n + "_") and int(m.eq_type[i]) in (int(mujoco.mjtEq.mjEQ_WELD), int(mujoco.mjtEq.mjEQ_CONNECT)):
                for o in (int(m.eq_obj1id[i]), int(m.eq_obj2id[i])):
                    if o >= 0:
                        pn = bname(o)
                        if pn in names and owner.get(pn, pn) == pn and pn != n:
                            owner[pn] = n
    particle_owner = next((n for n in names if (consts.get(n) or {}).get("fill_count") or (consts.get(n) or {}).get("particles")), None)
    if particle_owner is None and names:
        particle_owner = names[0]
    for part, own in owner.items():
        for b in _subtree(m, part):
            g.setdefault(b, own)
    for b in range(m.nbody):
        if b in g:
            continue
        n = bname(b)
        if re.fullmatch(r"water_p\d+", n) or n.startswith(((info or {}).get("particle_entity") or "water") + "_"):
            g[b] = particle_owner or "water"
        elif any(n == f or n.startswith(f + "_") for f in FURNITURE):
            g[b] = "furniture"
        else:
            part = next((pt for pt in sorted(owner, key=len, reverse=True) if n.startswith(pt + "_")), None)
            g[b] = owner[part] if part else n
    return g


def _posed_data(m, env):
    """(MjData with kinematics, how): env.data when it has been forwarded; otherwise a copy posed at the env's reset
    state (env.scene.initial_state()) or at qpos0, with mj_kinematics. A never-forwarded MjData has every geom frame at
    zero, which made the envelope test pass trivially."""
    import mujoco
    import numpy as np
    data = getattr(env, "data", None)
    if data is not None and np.any(np.asarray(data.geom_xmat)):
        return data, "env.data"
    d = mujoco.MjData(m)
    how = "qpos0"
    sc = getattr(env, "scene", None)
    if sc is not None and hasattr(sc, "initial_state"):
        try:
            d.qpos[:] = sc.initial_state()[0]
            how = "reset state"
        except Exception:                               # noqa: BLE001
            pass
    mujoco.mj_kinematics(m, d)
    return d, how


def _local_corners(m, g):
    """Points bounding geom g in its own frame: a mesh's vertices, else the corners of its local AABB."""
    import numpy as np
    import mujoco
    if int(m.geom_type[g]) == int(mujoco.mjtGeom.mjGEOM_MESH) and int(m.geom_dataid[g]) >= 0:
        mid = int(m.geom_dataid[g])
        a, n = int(m.mesh_vertadr[mid]), int(m.mesh_vertnum[mid])
        return np.asarray(m.mesh_vert[a:a + n], float)
    c, h = m.geom_aabb[g, :3], m.geom_aabb[g, 3:]
    return c + np.array([[sx, sy, sz] for sx in (-1, 1) for sy in (-1, 1) for sz in (-1, 1)]) * h


def _frame_aabbs(m, data, geoms, body: int):
    """Axis-aligned boxes (lo, hi) of geoms in the frame of `body` (the owning object's root body): independent of the
    object's pose in the world for geoms rigidly attached to it (exact for a turned object)."""
    import numpy as np
    pb, Rb = data.xpos[body], data.xmat[body].reshape(3, 3)
    out = []
    for g in geoms:
        P = data.geom_xpos[g] + _local_corners(m, g) @ data.geom_xmat[g].reshape(3, 3).T
        L = (P - pb) @ Rb
        out.append((L.min(axis=0), L.max(axis=0)))
    return out


def _close(a, b, rtol=ADHESION_NUM_RTOL) -> bool:
    return abs(float(a) - float(b)) <= rtol * max(1.0, abs(float(a)), abs(float(b)))


def _fill_entities(info: dict | None, own: str) -> tuple[dict, set[str]]:
    """(the object's declared particle spec or {}, the particle entity names that mark fill bodies of `own`)."""
    oc = (((info or {}).get("constants") or {}).get("objects") or {}).get(own) or {}
    pc = oc.get("particles") if isinstance(oc.get("particles"), dict) else {}
    ents = {e for e in (pc.get("entity"), (info or {}).get("particle_entity"), "water") if e}
    return pc, ents


def _fill_particle(m, b: int, grp: dict, info: dict | None, own: str):
    """The fill particle body that body `b` is (or is a jointless child of), else None. A fill particle is a body of
    `own`'s group named <entity>_pNNN (particles.particle_names) for the object's declared particle entity or the scene's
    particle entity (also water_pNNN). Returns (particle body id, the object's particle spec dict)."""
    import mujoco
    pc, ents = _fill_entities(info, own)
    pat = re.compile(r"(?:%s)_p\d+" % "|".join(re.escape(e) for e in sorted(ents)))
    bname = lambda x: mujoco.mj_id2name(m, mujoco.mjtObj.mjOBJ_BODY, int(x)) or ""
    cand = [b]
    if int(m.body_jntnum[b]) == 0 and int(m.body_parentid[b]) > 0:
        cand.append(int(m.body_parentid[b]))           # a jointless child moves rigidly with its particle
    for p in cand:
        if grp.get(p) == own and pat.fullmatch(bname(p)):
            return p, pc
    return None


def _fill_cohesion_verdict(m, a, b, fill, grp, info, own, spec, specs, strength, geoms) -> tuple[str, str]:
    """(3p) PARTICLE-FILL COHESION (2026-11-21; the paste builder's variant B): a declared,
    constant, sourced adhesion of an object's particle fill (jam, paste, yogurt) acting on fill-fill and fill-surface /
    tool contacts only, never on the body. Replaces the patch-box / footprint test (3) for fill bodies (that test let a
    per-particle actuator pass at 1 % cover). On top of (1), (2) and (4), ALL must hold:
    (a) the adhesive body holds exactly one sphere geom, no larger than its particle's collision sphere;
    (b) every fill particle of the object carries an actuator of this spec's kind, and all specs of that kind declare
        the same strength / margin / gap (one value per kind, no per-particle values);
    (c) the geom's contype / conaffinity can meet no human-group geom (static bitmask check against every body geom)
        and no explicit contact pair joins it to one: never adhesive on the body or skin;
    (d) margin 0, and the adhesion band reaches at most r / 4 past the particle's collision surface (sphere radius +
        gap - collision radius <= r / 4: the paste's "gap <= r / 4" for a shrunken adhesive sphere); a geom that is not the
        collision sphere itself is condim 1 and invisible (alpha 0);
    (e) the spec is sourced (refs) and its strength <= FILL_ADHESION_MAX_W x the particle's weight."""
    import mujoco
    p, pc = fill
    gname = lambda g: mujoco.mj_id2name(m, mujoco.mjtObj.mjOBJ_GEOM, int(g)) or f"geom{int(g)}"
    name = mujoco.mj_id2name(m, mujoco.mjtObj.mjOBJ_ACTUATOR, a) or f"actuator{a}"
    pname = mujoco.mj_id2name(m, mujoco.mjtObj.mjOBJ_BODY, p) or f"body{p}"
    sph = int(mujoco.mjtGeom.mjGEOM_SPHERE)
    if not pc:
        return "violation", f"{name}: adhesion on fill particle {pname} but objects.{own}.particles declares no fill"
    # (a) one sphere, no larger than the particle's collision sphere
    if len(geoms) != 1 or int(m.geom_type[geoms[0]]) != sph:
        return "violation", f"{name}: a fill's adhesive body must hold exactly one sphere geom (has " \
                            f"{[gname(g) for g in geoms]})"
    g = geoms[0]
    coll = [x for x in range(m.ngeom) if int(m.geom_bodyid[x]) == p and int(m.geom_type[x]) == sph
            and (int(m.geom_contype[x]) or int(m.geom_conaffinity[x]))]
    if not coll:
        return "violation", f"{name}: fill particle {pname} has no collision sphere"
    r_coll = max(float(m.geom_size[x, 0]) for x in coll)
    r = float(m.geom_size[g, 0])
    if r > r_coll * (1 + ADHESION_NUM_RTOL):
        return "violation", f"{name}: adhesive sphere {gname(g)} r {r * 1e3:.2f} mm > the particle's {r_coll * 1e3:.2f} mm"
    # (b) one declared value per kind, carried by every particle of the fill
    kind = spec.get("kind", "plain")
    same = [x for x in specs if isinstance(x, dict) and x.get("kind", "plain") == kind]
    for x in same:
        for k in ("strength", "margin", "gap"):
            if not _close(x.get(k, float("nan")), spec.get(k, float("nan"))):
                return "violation", f"{name}: fill adhesion kind '{kind}' declares per-particle values ({k} " \
                                    f"{x.get(k)} for {x.get('actuator')} vs {spec.get(k)})"
    by_name = {x.get("actuator"): x for x in same}
    covered = set()
    for a2 in range(m.nu):
        if int(m.actuator_trntype[a2]) != int(mujoco.mjtTrn.mjTRN_BODY):
            continue
        n2 = mujoco.mj_id2name(m, mujoco.mjtObj.mjOBJ_ACTUATOR, a2) or ""
        if n2 in by_name:
            f2 = _fill_particle(m, int(m.actuator_trnid[a2, 0]), grp, info, own)
            if f2 is not None:
                covered.add(f2[0])
    _, ents = _fill_entities(info, own)
    pat = re.compile(r"(?:%s)_p\d+" % "|".join(re.escape(e) for e in sorted(ents)))
    parts = {x for x in range(m.nbody) if grp.get(x) == own and int(m.body_jntnum[x]) > 0
             and pat.fullmatch(mujoco.mj_id2name(m, mujoco.mjtObj.mjOBJ_BODY, x) or "")}
    if covered != parts:
        return "violation", f"{name}: fill adhesion kind '{kind}' is on {len(covered)} of the fill's {len(parts)} " \
                            "particles (a fill's material is the same for every particle)"
    # (c) never adhesive on the body: no human geom passes the bitmask filter, no explicit pair
    ct, ca = int(m.geom_contype[g]), int(m.geom_conaffinity[g])
    for h in range(m.ngeom):
        if grp.get(int(m.geom_bodyid[h])) == "human" and ((ct & int(m.geom_conaffinity[h])) or
                                                          (int(m.geom_contype[h]) & ca)):
            return "violation", f"{name}: adhesive geom {gname(g)} (contype {ct} / conaffinity {ca}) can touch the " \
                                f"body's geom {gname(h)}: a fill may adhere to fill and surfaces / tools only"
    for i in range(m.npair):
        g1, g2 = int(m.pair_geom1[i]), int(m.pair_geom2[i])
        if g in (g1, g2) and grp.get(int(m.geom_bodyid[g2 if g1 == g else g1])) == "human":
            return "violation", f"{name}: an explicit contact pair joins adhesive geom {gname(g)} to the body"
    # (d) margin 0, gap <= r / 4; a separate adhesive geom is frictionless and invisible
    reach = r + float(m.geom_gap[g]) - r_coll          # how far past the particle's collision surface it can pull
    if float(m.geom_margin[g]) != 0.0 or reach > r_coll / 4 * (1 + ADHESION_NUM_RTOL):
        return "violation", f"{name}: fill adhesive geom margin / gap {float(m.geom_margin[g]):g} / " \
                            f"{float(m.geom_gap[g]):g} reaches {reach * 1e3:.2f} mm past the particle's surface " \
                            f"(need margin 0, reach <= r/4 = {r_coll / 4 * 1e3:.2f} mm)"
    if g not in coll and (int(m.geom_condim[g]) != 1 or float(m.geom_rgba[g, 3]) != 0.0):
        return "violation", f"{name}: a separate fill adhesive geom must be condim 1 and invisible (condim " \
                            f"{int(m.geom_condim[g])}, alpha {float(m.geom_rgba[g, 3]):g})"
    # (e) sourced and bounded by the particle's weight
    w = float(m.body_subtreemass[p]) * float(np.linalg.norm(m.opt.gravity))
    if not (w > 0 and strength <= FILL_ADHESION_MAX_W * w):
        return "violation", f"{name}: fill adhesion {strength * 1e3:.2f} mN > {FILL_ADHESION_MAX_W:g} x the " \
                            f"particle's weight {w * 1e3:.2f} mN"
    return "allowed", (f"fill material (cohesion, rule 3p): {own}'s fill particle {pname} kind '{kind}', constant "
                       f"strength {strength:g} N ({strength / w:.1f} x weight; independent of ctrl), on {len(parts)} "
                       f"particles alike, sphere {gname(g)} r {r * 1e3:.2f} mm, never on the body (bitmask), sourced "
                       f"{spec.get('refs')}")


def adhesion_verdict(m, a: int, grp: dict, info: dict | None, posed, objects: set) -> tuple[str, str]:
    """Adhesion actuator `a` (body transmission) as an object's adhesive material (rule R1, 2026-11-14): ALLOWED
    only if ALL hold: (1) its body belongs to a non-human object; (2) it is not in the policy's action vector
    (info["actuator_names"]) and its force is constant (the constant-bias form: gainprm 0, biastype affine, biasprm
    "s 0 0", so ctrl has no effect);
    (3) its body holds only the declared adhesive patch geoms, whose extent matches the declared patch box and covers
    < ADHESION_MAX_COVER of the object's footprint; (4) the strength s, and the patch geoms' margin and gap, equal the
    object's declared, sourced spec: constants["objects"][obj]["adhesion"] = [{actuator, strength, margin, gap,
    patch_geoms, patch: {pos, size} (object frame, half sizes), refs: [...]}]. For an actuator on a fill particle (or a
    jointless child of one), (3) is replaced by rule 3p (_fill_cohesion_verdict). Anything else is a violation."""
    import mujoco
    import numpy as np
    name = mujoco.mj_id2name(m, mujoco.mjtObj.mjOBJ_ACTUATOR, a) or f"actuator{a}"
    gname = lambda g: mujoco.mj_id2name(m, mujoco.mjtObj.mjOBJ_GEOM, int(g)) or f"geom{int(g)}"
    b = int(m.actuator_trnid[a, 0])
    own = grp.get(b)
    if own not in objects:
        return "violation", f"adhesion on {own or 'an unknown body'} (only an object's own adhesive patch may adhere)"
    specs = (((info or {}).get("constants") or {}).get("objects") or {}).get(own, {}).get("adhesion") or []
    spec = next((x for x in specs if isinstance(x, dict) and x.get("actuator") == name), None)
    if spec is None:
        return "violation", f"no declared adhesion spec for {name} in constants objects.{own}.adhesion"
    if not spec.get("refs"):
        return "violation", f"{name}: the adhesion spec has no sources (refs)"
    if name in ((info or {}).get("actuator_names") or []):
        return "violation", f"{name}: in the policy's action vector (the policy can drive the adhesion)"
    # constant: the force must not depend on the control at all (MuJoCo rejects a collapsed ctrlrange), i.e. the
    # "constant bias" form: <general trntype body gainprm 0 biastype affine biasprm "s 0 0">: force = s, whatever
    # ctrl holds. A ctrl-driven adhesion (gain x ctrl) could change at run time: not accepted (a hook-held control
    # would need a run-time check this static audit cannot make).
    gain0 = float(m.actuator_gainprm[a, 0])
    affine = int(m.actuator_biastype[a]) == int(mujoco.mjtBias.mjBIAS_AFFINE)
    bp = [float(x) for x in m.actuator_biasprm[a, :3]]
    if not (gain0 == 0.0 and affine and bp[1] == 0.0 and bp[2] == 0.0):
        return "violation", (f"{name}: the adhesion depends on the control (gain {gain0:g}, bias type "
                             f"{int(m.actuator_biastype[a])}, biasprm {bp}): only a constant bias (gainprm 0, biastype "
                             "affine, biasprm 's 0 0') is an object's material")
    strength = bp[0]
    geoms = [g for g in range(m.ngeom) if int(m.geom_bodyid[g]) == b]
    declared = set(spec.get("patch_geoms") or [])
    have = {gname(g) for g in geoms}
    if have != declared:
        return "violation", f"{name}: the adhesive body's geoms {sorted(have)} are not exactly the declared patch " \
                            f"{sorted(declared)}"
    declared_s = spec.get("strength", spec.get("gain", float("nan")))
    if not _close(strength, declared_s):
        return "violation", f"{name}: adhesion strength {strength:g} differs from the declared {declared_s}"
    for g in geoms:
        if not (_close(float(m.geom_margin[g]), spec.get("margin", float("nan"))) and
                _close(float(m.geom_gap[g]), spec.get("gap", float("nan")))):
            return "violation", f"{name}: patch geom {gname(g)} margin / gap {float(m.geom_margin[g]):g} / " \
                                f"{float(m.geom_gap[g]):g} differ from the declared {spec.get('margin')} / {spec.get('gap')}"
    fill = _fill_particle(m, b, grp, info, own)
    if fill is not None:                                 # (3p) particle-fill cohesion instead of the patch box (3)
        return _fill_cohesion_verdict(m, a, b, fill, grp, info, own, spec, specs, strength, geoms)
    data, _ = posed
    rb = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_BODY, own)
    rb = rb if rb >= 0 else b
    boxes = _frame_aabbs(m, data, geoms, rb)
    plo = np.min([x[0] for x in boxes], axis=0)
    phi = np.max([x[1] for x in boxes], axis=0)
    pb = spec.get("patch") or {}
    c, h = np.asarray(pb.get("pos", (np.nan,) * 3), float), np.asarray(pb.get("size", (np.nan,) * 3), float)
    if not (np.all(np.abs(plo - (c - h)) <= ADHESION_PATCH_TOL) and np.all(np.abs(phi - (c + h)) <= ADHESION_PATCH_TOL)):
        return "violation", f"{name}: the patch geoms' extent {np.round(plo, 4).tolist()}..{np.round(phi, 4).tolist()} " \
                            f"does not match the declared patch box"
    vis = [g for g in range(m.ngeom) if grp.get(int(m.geom_bodyid[g])) == own and int(m.geom_bodyid[g]) != b
           and m.geom_rgba[g, 3] > 0 and m.geom_group[g] < 3]
    if vis:
        ob = _frame_aabbs(m, data, vis, rb)
        olo = np.min([x[0] for x in ob], axis=0)
        ohi = np.max([x[1] for x in ob], axis=0)
        oe, pe = np.maximum(ohi - olo, 1e-9), np.maximum(phi - plo, 0.0)
        ax = np.argsort(oe)[-2:]                         # the object's two largest extents = its footprint
        cover = float(np.prod(np.minimum(pe[ax], oe[ax])) / np.prod(oe[ax]))
        if cover >= ADHESION_MAX_COVER:
            return "violation", f"{name}: the adhesive patch covers {100 * cover:.0f} % of the object's footprint " \
                                f"(the whole object adheres, not a patch)"
    else:
        cover = None
    return "allowed", (f"object material (adhesive): {own}'s patch {sorted(declared)} (cover "
                       f"{'?' if cover is None else f'{100 * cover:.0f} %'}), constant strength {strength:g} "
                       f"(independent of ctrl), margin / gap as declared, sourced {spec.get('refs')}")


def _fracture_cls():
    """The audited fracture law (hoigenbench.sim.objects._f7_fracture.FractureHook), or None if it is not importable."""
    try:
        from hoigenbench.sim.objects._f7_fracture import FractureHook
        return FractureHook
    except Exception:                                   # noqa: BLE001
        return None


def _is_fracture_hook(h) -> bool:
    fh = _fracture_cls()
    return (fh is not None and isinstance(h, fh)) or "fracture" in type(h).__name__.lower()


def _fracture_decl(info: dict | None, obj) -> dict:
    fr = ((((info or {}).get("constants") or {}).get("objects") or {}).get(obj) or {}).get("fracture") \
        if isinstance(obj, str) else None
    return fr if isinstance(fr, dict) else {}


def fracture_verdict(m, h, grp: dict, info: dict | None, objects: set) -> tuple[str, str]:
    """(3f) STRESS-DRIVEN FRACTURE (2026-11-21; the fracture model of sim/objects/_f7_fracture.py). A fracture hook `h` is ALLOWED only if ALL hold:
    (a) the law: type(h) is exactly _f7_fracture.FractureHook, no FRACTURE_LAW method overridden on the instance or
        replaced on the class from another file (the audited law reads only blade contact forces: no time or script
        trigger);
    (b) declared: h.obj is a scene object whose constants declare objects.<obj>.fracture;
    (c) constant, sourced strengths: every strength of every ligament (each interface's sigma and the criterion's own
        copy h.sigma, at audit time) equals one declared sigma_<m>_Pa > 0 whose labels.sigma_<m> reads "sourced: <ref>";
        kappa_N_m3 and lig_pitch (the pressure's process zone) equal the hook's kappa / delta;
    (d) blades: the hook's blades are exactly constants.fracture.blades (body, geoms, edge_width), each blade geom on its
        body, owned by another, non-human scene object (a tool), edge width >= FRACTURE_EDGE_MIN, each geom no thicker
        than FRACTURE_BLADE_MAX_T at its thinnest (local AABB);
    (e) own tree: every interface's parent / child cell is in obj's group, the child's kinematic parent is the parent
        cell, and the child's joints are exactly the interface's 3 slides + 1 ball (stiffness > 0), so no cell is loose;
        each intact bond holds its child subtree's weight within FRACTURE_MAX_SAG (no pre-cut piece on soft springs);
        cell_bodies / n_ligaments match the declaration;
    (f) fibers: one per ligament, fixed to the interface's parent cell, and (current bits and the law's recorded bits)
        able to meet ONLY the declared blade geoms; no explicit contact pair joins a fiber;
    (g) if bound: the indices the hook writes (joint qpos / dof addresses, fiber geoms, blade geoms / bodies / edge
        widths used by the criterion) are the declared ones, and every fiber's collision bits match the law's state
        (intact: the recorded bits; failed: 0), so nothing outside the law has cut or healed material.
    What the hook writes is then only obj's own joints (spring references, and armature / damping at separation) and
    its own fibers' collision bits. Anything else is a violation."""
    import mujoco
    nan = float("nan")
    fh = _fracture_cls()
    cname = type(h).__name__
    obj = getattr(h, "obj", None)
    tag = f"{cname}({obj})"
    # (a) the audited law, unmodified
    if fh is None or type(h) is not fh:
        return "violation", f"{tag}: a fracture hook that is not the audited law _f7_fracture.FractureHook (another " \
                            "class or a subclass could separate material on a time or script trigger)"
    import inspect
    files = {inspect.getsourcefile(fh), inspect.getsourcefile(inspect.getmro(fh)[1])}
    inst = [k for k in FRACTURE_LAW if k in vars(h)]
    cls = [k for k in FRACTURE_LAW if getattr(getattr(fh, k, None), "__code__", None) is not None
           and getattr(fh, k).__code__.co_filename not in files]
    if inst or cls:
        return "violation", f"{tag}: the fracture law's methods are overridden ({sorted(set(inst + cls))}): not the " \
                            "audited law (a time or script trigger could separate material)"
    # (b) declared
    if obj not in objects:
        return "violation", f"{tag}: fracture of {obj!r}, which is not an object of the scene"
    fr = _fracture_decl(info, obj)
    if not fr:
        return "violation", f"{tag}: undeclared fracture (constants objects.{obj}.fracture is missing)"
    # (c) constant, sourced strengths; kappa / delta as declared
    strengths = {k[len("sigma_"):-len("_Pa")]: v for k, v in fr.items() if re.fullmatch(r"sigma_\w+_Pa", str(k))}
    if not strengths:
        return "violation", f"{tag}: objects.{obj}.fracture declares no strength (sigma_<material>_Pa)"
    labels = fr.get("labels") or {}
    for mat, v in strengths.items():
        lab = str(labels.get(f"sigma_{mat}", "")).strip()
        src = lab[len("sourced"):].strip(" :;-") if lab.lower().startswith("sourced") else ""
        if not (isinstance(v, (int, float)) and float(v) > 0 and len(src) >= 4):
            return "violation", f"{tag}: strength sigma_{mat}_Pa {v} is not a sourced material constant " \
                                f"(labels.sigma_{mat} = {lab!r}; need 'sourced: <reference>')"
    vals = [float(v) for v in strengths.values()]
    per_if = [np.asarray(it.sigma, float).ravel() for it in h.ifs]
    s_all = np.concatenate(per_if) if per_if else np.zeros(0)
    crit = np.asarray(getattr(h, "sigma", s_all), float).ravel()
    for s in np.concatenate([s_all, crit]):
        if not any(_close(s, v) for v in vals):
            return "violation", f"{tag}: a ligament strength {float(s):g} Pa is not one of the declared sourced " \
                                f"strengths {sorted(vals)} (changed at run time or undeclared)"
    if crit.shape != s_all.shape or not np.allclose(crit, s_all, rtol=ADHESION_NUM_RTOL, atol=0.0):
        return "violation", f"{tag}: the criterion's strengths (h.sigma) differ from the interfaces' (changed at run time)"
    if not (float(h.kappa) > 0 and float(h.delta) > 0 and _close(h.kappa, fr.get("kappa_N_m3", nan))
            and _close(h.delta, fr.get("lig_pitch", nan))):
        return "violation", f"{tag}: kappa / ligament pitch {float(h.kappa):g} / {float(h.delta):g} differ from the " \
                            f"declared kappa_N_m3 / lig_pitch {fr.get('kappa_N_m3')} / {fr.get('lig_pitch')}"
    # (d) blades: exactly the declared ones, on a tool (another non-human object)
    key = lambda body, geoms, w: (str(body), tuple(sorted(str(g) for g in geoms)), float(w))
    have = sorted(key(b.body, b.geoms, b.edge_width) for b in h.blades)
    try:
        decl = sorted(key(b["body"], b["geoms"], b.get("edge_width", nan)) for b in (fr.get("blades") or []))
    except (KeyError, TypeError, ValueError):
        decl = None
    if decl is None or len(decl) != len(have) or any(
            x[:2] != y[:2] or not _close(x[2], y[2]) for x, y in zip(have, decl)):
        return "violation", f"{tag}: the hook's blades {have} are not the declared constants.fracture.blades {decl}"
    blade_geoms: set[int] = set()
    blade_t = 0.0
    for body, geoms, w in have:
        bid = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_BODY, body)
        bown = grp.get(bid) if bid >= 0 else None
        if bown not in objects or bown == obj:
            return "violation", f"{tag}: blade {body} belongs to {bown!r}: a blade must be a tool (another scene " \
                                "object), never the body, furniture or the cuttable itself"
        if w < FRACTURE_EDGE_MIN:
            return "violation", f"{tag}: blade {body} edge width {w:g} m < {FRACTURE_EDGE_MIN:g} m (sharper than a real edge)"
        for gn in geoms:
            gid = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_GEOM, gn)
            if gid < 0 or int(m.geom_bodyid[gid]) != bid:
                return "violation", f"{tag}: blade geom {gn} is not a geom of the blade body {body}"
            thick = 2.0 * float(np.min(m.geom_aabb[gid, 3:]))
            if thick > FRACTURE_BLADE_MAX_T:
                return "violation", f"{tag}: blade geom {gn} is {thick * 1e3:.1f} mm thick at its thinnest " \
                                    f"(> {FRACTURE_BLADE_MAX_T * 1e3:g} mm): not a thin blade"
            blade_t = max(blade_t, thick)
            blade_geoms.add(gid)
    # (e) own tree, bonded; (f) fibers
    jid = lambda n: mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_JOINT, n)
    g9 = float(np.linalg.norm(m.opt.gravity))
    cells: set[int] = set()
    fibers: list[int] = []
    sag_max = 0.0
    for it in h.ifs:
        pb = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_BODY, it.parent)
        cb = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_BODY, it.child)
        if pb < 0 or cb < 0 or grp.get(pb) != obj or grp.get(cb) != obj:
            return "violation", f"{tag}: interface {it.key} joins {it.parent} / {it.child} " \
                                f"({grp.get(pb)!r} / {grp.get(cb)!r}): not {obj}'s own tree"
        if int(m.body_parentid[cb]) != pb:
            return "violation", f"{tag}: interface {it.key}: {it.child} does not hang on {it.parent} in the kinematic tree"
        js = [jid(n) for n in it.slides] + [jid(it.ball)]
        types = [int(m.jnt_type[j]) if j >= 0 else -1 for j in js]
        want = [int(mujoco.mjtJoint.mjJNT_SLIDE)] * 3 + [int(mujoco.mjtJoint.mjJNT_BALL)]
        on_child = {j for j in range(m.njnt) if int(m.jnt_bodyid[j]) == cb}
        if len(js) != 4 or types != want or any(j < 0 or int(m.jnt_bodyid[j]) != cb for j in js) or on_child != set(js):
            return "violation", f"{tag}: interface {it.key}: the child {it.child}'s joints are not exactly its own 3 " \
                                f"slides + 1 ball {list(it.slides) + [it.ball]} (a foreign, extra or unbonded joint)"
        if any(float(m.jnt_stiffness[j]) <= 0 for j in js):
            return "violation", f"{tag}: interface {it.key}: a bond joint has no stiffness"
        n = len(np.asarray(it.area).ravel())
        if not (n >= 1 and len(it.fibers) == n and len(np.asarray(it.sigma).ravel()) == n and len(it.pts) == n
                and np.all(np.asarray(it.area, float) > 0)):
            return "violation", f"{tag}: interface {it.key}: ligaments / fibers / strengths / areas do not match"
        sag = float(m.body_subtreemass[cb]) * g9 / (float(h.kappa) * float(np.sum(it.area)))
        sag_max = max(sag_max, sag)
        if sag > FRACTURE_MAX_SAG:
            return "violation", f"{tag}: interface {it.key}: the intact bond lets {it.child} sag {sag * 1e3:.2f} mm under " \
                                f"its own weight (> {FRACTURE_MAX_SAG * 1e3:g} mm: a pre-cut piece on soft springs)"
        for gn in it.fibers:
            g = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_GEOM, gn)
            if g < 0 or int(m.geom_bodyid[g]) != pb:
                return "violation", f"{tag}: fiber {gn} is not a geom of the interface's parent cell {it.parent}"
            fibers.append(g)
        cells |= {pb, cb}
    bn = lambda b: mujoco.mj_id2name(m, mujoco.mjtObj.mjOBJ_BODY, int(b)) or f"body{int(b)}"
    if sorted(map(str, fr.get("cell_bodies") or [])) != sorted(bn(b) for b in cells) or \
            [int(x) for x in (fr.get("n_ligaments") or [])] != [len(np.asarray(it.area).ravel()) for it in h.ifs]:
        return "violation", f"{tag}: the hook's cells / ligament counts differ from the declared cell_bodies / n_ligaments"
    gname = lambda g: mujoco.mj_id2name(m, mujoco.mjtObj.mjOBJ_GEOM, int(g)) or f"geom{int(g)}"
    ct_all, ca_all = np.asarray(m.geom_contype, np.int64), np.asarray(m.geom_conaffinity, np.int64)
    bound = getattr(h, "fib_geom", None) is not None
    if bound and len(getattr(h, "fib_bits", ())) != len(fibers):
        return "violation", f"{tag}: the bound hook records {len(getattr(h, 'fib_bits', ()))} fiber bit sets for " \
                            f"{len(fibers)} declared fibers"
    for j, g in enumerate(fibers):
        bits = {(int(ct_all[g]), int(ca_all[g]))} | ({tuple(int(x) for x in h.fib_bits[j])} if bound else set())
        for ct, ca in bits:
            meet = set(np.flatnonzero(((ct & ca_all) | (ct_all & ca)) != 0).tolist()) - blade_geoms
            if meet:
                x = min(meet)
                return "violation", f"{tag}: fiber {gname(g)} (contype {ct} / conaffinity {ca}) can meet " \
                                    f"{gname(x)} of {grp.get(int(m.geom_bodyid[x]))!r}, not a declared blade"
    fset = set(fibers)
    for i in range(m.npair):
        if int(m.pair_geom1[i]) in fset or int(m.pair_geom2[i]) in fset:
            return "violation", f"{tag}: an explicit contact pair joins fiber " \
                                f"{gname(m.pair_geom1[i] if int(m.pair_geom1[i]) in fset else m.pair_geom2[i])}"
    # (g) the bound hook writes / reads exactly the declared ids, and its fibers' bits follow the law's state
    if getattr(h, "I", None) is not None:
        for d, it in zip(h.I, h.ifs):
            sl = [jid(n) for n in it.slides]
            b = jid(it.ball)
            ok = (d["pb"] == mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_BODY, it.parent)
                  and d["cb"] == mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_BODY, it.child)
                  and list(d["sq"]) == [int(m.jnt_qposadr[j]) for j in sl]
                  and list(d["sd"]) == [int(m.jnt_dofadr[j]) for j in sl]
                  and d["bq"] == int(m.jnt_qposadr[b]) and d["bd"] == int(m.jnt_dofadr[b])
                  and list(d["dofs"]) == list(d["sd"]) + [d["bd"], d["bd"] + 1, d["bd"] + 2])
            if len(h.I) != len(h.ifs) or not ok:
                return "violation", f"{tag}: the bound hook writes joints other than interface {it.key}'s own"
    if bound:
        if [int(g) for g in h.fib_geom] != fibers:
            return "violation", f"{tag}: the bound hook's fiber geoms are not the declared fibers"
        if len(h.B) != len(h.blades):
            return "violation", f"{tag}: the bound hook's blades differ from its declared blades"
        for B, bl in zip(h.B, h.blades):
            gids = {mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_GEOM, gn) for gn in bl.geoms}
            if (B["body"] != mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_BODY, bl.body)
                    or set(int(x) for x in B["geoms"]) != gids or not _close(B["w"], bl.edge_width)):
                return "violation", f"{tag}: the criterion's blade {bl.body} (body / geoms / edge width " \
                                    f"{B['w']:g}) differs from the declared one (changed at run time)"
        if set(int(x) for x in getattr(h, "blade_of", {})) != blade_geoms:
            return "violation", f"{tag}: the criterion counts contacts of geoms other than the declared blades"
        alive = np.asarray(h.alive, bool)
        intact = np.concatenate([np.asarray(o, bool) for o in h.intact]) if h.intact else np.zeros(0, bool)
        if alive.shape != intact.shape or np.any(alive != intact):
            return "violation", f"{tag}: the law's fiber state (alive) differs from its ligament state (intact)"
        for j, g in enumerate(fibers):
            want_b = tuple(int(x) for x in h.fib_bits[j]) if alive[j] else (0, 0)
            if (int(ct_all[g]), int(ca_all[g])) != want_b:
                return "violation", f"{tag}: fiber {gname(g)}'s collision bits ({int(ct_all[g])}, {int(ca_all[g])}) " \
                                    f"do not follow the law's state ({'intact' if alive[j] else 'failed'}): material " \
                                    "cut or healed outside the blade-pressure criterion"
        n_fail = int((~alive).sum())
    else:
        n_fail = None
    refs = "; ".join(f"sigma_{k} {float(v) / 1e6:g} MPa ({labels.get('sigma_' + k)})" for k, v in strengths.items())
    return "allowed", (f"stress-driven fracture (rule 3f) of {obj}: the audited FractureHook, {len(h.ifs)} interfaces / "
                       f"{len(fibers)} ligaments in its own tree (max bond sag {sag_max * 1e3:.3f} mm), fibers meet only "
                       f"the declared blades {[x[0] for x in have]} (edge {[x[2] for x in have]} m, <= {blade_t * 1e3:.1f} mm "
                       f"thick), constant strengths "
                       f"{refs}{'' if n_fail is None else f'; {n_fail} ligaments failed so far'}")


def _world_aabbs(m, data, geoms):
    """World-frame axis-aligned boxes (lo, hi) of geoms at the data's pose."""
    import numpy as np
    out = []
    for g in geoms:
        c, h = m.geom_aabb[g, :3], m.geom_aabb[g, 3:]
        R = data.geom_xmat[g].reshape(3, 3)
        centre = data.geom_xpos[g] + R @ c
        ext = np.abs(R) @ h
        out.append((centre - ext, centre + ext))
    return out


def audit_run(model, env=None, info: dict | None = None, mounts: dict[str, str] | None = None) -> dict:
    import mujoco
    from hoigenbench.validation.cup_of_water import audit as base_audit
    m = model
    info = info if info is not None else (env.info if env is not None else None)
    mounts = mounts or {}
    bname = lambda b: mujoco.mj_id2name(m, mujoco.mjtObj.mjOBJ_BODY, int(b)) or f"body{int(b)}"
    gname = lambda g: mujoco.mj_id2name(m, mujoco.mjtObj.mjOBJ_GEOM, int(g)) or f"geom{int(g)}"
    grp = object_groups(m, info)
    objects = set(grp.values()) - {"human", "world", "furniture"}
    items: list[dict] = []

    def add(kind, name, bodies, verdict, reason):
        bodies = [int(b) for b in bodies]
        items.append({"kind": kind, "name": name, "bodies": [bname(b) for b in bodies],
                      "groups": sorted({grp.get(b, "?") for b in bodies}), "verdict": verdict, "reason": reason})

    def coupling_verdict(bodies, what: str) -> tuple[str, str]:
        gs = {grp.get(b, "?") for b in bodies}
        if "human" in gs:
            return "violation", f"{what} acts on the body"
        objs = gs & objects
        if len(objs) == 1 and gs <= objs | {"furniture", "world"}:
            o = next(iter(objs))
            if gs == objs:
                return "allowed", f"object-internal mechanism of {o}"
            fix = mounts.get(o)
            if fix and any(bname(b) == fix for b in bodies):
                return "allowed", f"{o} mounted on its declared fixture {fix}"
            return "violation", f"{what} couples {o} to the world / furniture (no declared mounting)"
        if len(objs) >= 2:
            return "violation", f"{what} couples different objects {sorted(objs)}"
        return "violation", f"{what} couples {sorted(gs)}"

    # equalities
    for i in range(m.neq):
        t = int(m.eq_type[i])
        o1, o2 = int(m.eq_obj1id[i]), int(m.eq_obj2id[i])
        en = mujoco.mj_id2name(m, mujoco.mjtObj.mjOBJ_EQUALITY, i) or f"eq{i}"
        tname = mujoco.mjtEq(t).name.replace("mjEQ_", "").lower()
        if t in (int(mujoco.mjtEq.mjEQ_WELD), int(mujoco.mjtEq.mjEQ_CONNECT)):
            objtype = int(m.eq_objtype[i]) if hasattr(m, "eq_objtype") else int(mujoco.mjtObj.mjOBJ_BODY)
            if objtype == int(mujoco.mjtObj.mjOBJ_SITE):
                bodies = [int(m.site_bodyid[o1])] + ([int(m.site_bodyid[o2])] if o2 >= 0 else [0])
            else:
                bodies = [o1, max(o2, 0)]
        elif t == int(mujoco.mjtEq.mjEQ_JOINT):
            bodies = [int(m.jnt_bodyid[o1])] + ([int(m.jnt_bodyid[o2])] if o2 >= 0 else [])
        elif t == int(mujoco.mjtEq.mjEQ_TENDON):
            bodies = []
        elif tname.startswith("flex") and 0 <= o1 < int(getattr(m, "nflex", 0) or 0):
            # a flex's own edge / strain constraints (its material model: cloth inextensibility); they couple only the
            # flex's vertex bodies, so they are object-internal iff all of them belong to one object (a vertex pinned
            # to the world, a hand or another object puts that body in the list)
            bodies = _flex_bodies(m, o1)
        else:
            bodies = []
        if not bodies:
            add("equality", f"{en} ({tname})", [], "violation", "equality on tendons / unknown objects (not a mechanical joint)")
            continue
        v, r = coupling_verdict(bodies, f"{tname} equality {en}")
        add("equality", f"{en} ({tname})", bodies, v, r)
    # flexes (cloth): their vertex bodies must belong to one object, and their contact parameters must not add grip
    # beyond the skin's own (no margin / gap standoff, friction <= 1: a flex has no explicit pairs, so its own
    # friction / priority is how its material enters, like contact v3's skin material pairs with f <= 1)
    for fi in range(int(getattr(m, "nflex", 0) or 0)):
        fname = mujoco.mj_id2name(m, mujoco.mjtObj.mjOBJ_FLEX, fi) or f"flex{fi}"
        vb = _flex_bodies(m, fi)
        v, r = coupling_verdict(vb, f"flex {fname}") if len(vb) > 1 or vb[0] != 0 else ("allowed", "static flex")
        mu = float(m.flex_friction[fi, 0])
        if v == "allowed" and (float(m.flex_margin[fi]) > 0 or float(m.flex_gap[fi]) > 0):
            v, r = "violation", f"flex {fname} has a contact margin / gap (standoff forces)"
        elif v == "allowed" and mu > 1.0 + 1e-9:
            v, r = "violation", f"flex {fname} friction {mu:g} > 1 (more grip than the skin's own)"
        elif v == "allowed":
            r = f"{r}; contact friction {mu:g}, priority {int(m.flex_priority[fi])}, no margin / gap"
        add("flex", fname, vb[:1] + vb[-1:], v, r)
    # mocap bodies
    for b in range(m.nbody):
        if m.body_mocapid[b] >= 0:
            add("mocap", bname(b), [b], "violation", "mocap body in a policy run (a holder stands in for a grasp)")
    # hidden colliders
    human = {b for b, g in grp.items() if g == "human"}
    posed = None                                       # (MjData, how) for the envelope test, made on first use
    for g in range(m.ngeom):
        if not (m.geom_contype[g] or m.geom_conaffinity[g]) and not any(
                g in (int(m.pair_geom1[i]), int(m.pair_geom2[i])) for i in range(m.npair)):
            continue
        if not (m.geom_rgba[g, 3] == 0 or m.geom_group[g] >= 3):
            continue
        b = int(m.geom_bodyid[g])
        if grp.get(b) == "human":
            continue                                   # the body's own hidden geometry is the body's business (pads etc.)
        touch = set()
        for h in range(m.ngeom):
            if (m.geom_contype[g] & m.geom_conaffinity[h]) or (m.geom_contype[h] & m.geom_conaffinity[g]):
                touch.add(grp.get(int(m.geom_bodyid[h]), "?"))
        for i in range(m.npair):
            g1, g2 = int(m.pair_geom1[i]), int(m.pair_geom2[i])
            if g in (g1, g2):
                touch.add(grp.get(int(m.geom_bodyid[g2 if g == g1 else g1]), "?"))
        own = grp.get(b, "?")
        bad = touch - {own, "furniture", "world"}
        if not bad and "human" not in touch:
            add("hidden_collider", gname(g), [b], "allowed", f"proxy of {own}, touches only its own parts / furniture")
            continue
        # a collision primitive under a visible shape of the same object is the object's ordinary collision
        # geometry (MuJoCo convention: visual mesh + group-3 primitives), not glue: check that it lies inside the
        # envelope of the object's visible geoms (+ tol)
        inside, how = False, "no data to check the visible envelope"
        if posed is None:
            posed = _posed_data(m, env)
        data, pose_how = posed
        vis = [h for h in range(m.ngeom) if grp.get(int(m.geom_bodyid[h])) == own and m.geom_rgba[h, 3] > 0
               and m.geom_group[h] < 3]
        if vis:
            rb = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_BODY, own) if isinstance(own, str) else -1
            rb = rb if rb >= 0 else b                  # the object's root body (its logged frame), else the geom's body
            (lo, hi), = _frame_aabbs(m, data, [g], rb)
            boxes = _frame_aabbs(m, data, vis, rb)
            vlo = np.min([b_[0] for b_ in boxes], axis=0) - ENVELOPE_TOL
            vhi = np.max([b_[1] for b_ in boxes], axis=0) + ENVELOPE_TOL
            inside = bool(np.all(lo >= vlo) and np.all(hi <= vhi))
            out_mm = 1e3 * (float(max(np.max(vlo - lo), np.max(hi - vhi))) + ENVELOPE_TOL)   # beyond the visible shape
            how = (f"{'inside' if inside else 'outside'} the visible envelope of {own} (in its own frame, tol "
                   f"{ENVELOPE_TOL * 1e3:g} mm; {'' if inside else f'{out_mm:.1f} mm out; '}pose: {pose_how})")
        if inside:
            add("hidden_collider", gname(g), [b], "allowed", f"collision primitive {how}; touches {sorted(touch)}")
        elif "human" in touch:
            add("hidden_collider", gname(g), [b], "violation", f"a hidden collider can touch the body, {how}")
        else:
            add("hidden_collider", gname(g), [b], "violation", f"a hidden collider of {own} can touch {sorted(bad)}, {how}")
    # explicit contact pairs
    # object-on-support friction pairs (contact_model.SUPPORT_FRICTION, 2026-11-14): a pair
    # recorded in the model's hgb_support text is allowed iff it equals the two geoms' own dynamic contact except the
    # sliding friction = the sourced SUPPORT_MU[material] (support_pairs_audit); a recorded pair that differs is a violation
    from hoigenbench.sim.contact_model import support_pairs_audit
    support = support_pairs_audit(m)["pairs"]
    for i in range(m.npair):
        g1, g2 = int(m.pair_geom1[i]), int(m.pair_geom2[i])
        b1, b2 = int(m.geom_bodyid[g1]), int(m.geom_bodyid[g2])
        if i in support and "human" not in {grp.get(b1, "?"), grp.get(b2, "?")}:
            ok_s, why = support[i]
            add("contact_pair", f"{gname(g1)}-{gname(g2)}", [b1, b2], "allowed" if ok_s else "violation",
                f"object-support friction pair: {why}" if ok_s else f"support pair that is not the geoms' own contact: {why}")
            continue
        gs = {grp.get(b1, "?"), grp.get(b2, "?")}
        name = f"{gname(g1)}-{gname(g2)}"
        if gs == {"human"}:
            continue                                   # selfcol v3
        if "human" in gs:
            hg = g1 if grp.get(b1) == "human" else g2
            other = grp.get(b2 if hg == g1 else b1)
            if other == "furniture":
                continue                               # seat tissue
            f = float(m.pair_friction[i, 0]) / max(float(m.geom_friction[hg, 0]), 1e-12)
            same = (int(m.pair_dim[i]) == int(m.geom_condim[hg]) and np.allclose(m.pair_solref[i], m.geom_solref[hg])
                    and np.allclose(m.pair_solimp[i], m.geom_solimp[hg])
                    and np.isclose(m.pair_margin[i], max(m.geom_margin[g1], m.geom_margin[g2]))
                    and np.isclose(m.pair_gap[i], max(m.geom_gap[g1], m.geom_gap[g2])))
            scaled = np.allclose(m.pair_friction[i], f * m.geom_friction[hg][[0, 0, 1, 2, 2]], rtol=1e-6, atol=1e-9)
            if same and scaled and 0.0 < f <= 1.0 + 1e-9:
                add("contact_pair", name, [b1, b2], "allowed", f"skin material pair, friction x {f:.3g} <= 1")
            else:
                add("contact_pair", name, [b1, b2], "violation", "a human-object pair that is not the skin's own contact")
            continue
        v, r = coupling_verdict([b1, b2], f"contact pair {name}")
        add("contact_pair", name, [b1, b2], v, r)
    # excludes
    for i in range(m.nexclude):
        sig = int(m.exclude_signature[i])
        b1, b2 = sig >> 16, sig & 0xFFFF
        gs = {grp.get(b1, "?"), grp.get(b2, "?")}
        if gs == {"human"}:
            continue
        if "human" in gs:
            add("exclude", f"{bname(b1)}-{bname(b2)}", [b1, b2], "violation", "an exclude removes a body-object contact")
            continue
        v, r = coupling_verdict([b1, b2], f"exclude {bname(b1)}-{bname(b2)}")
        add("exclude", f"{bname(b1)}-{bname(b2)}", [b1, b2], v, r)
    # gravity compensation and actuators outside the body
    for b in range(m.nbody):
        if m.body_gravcomp[b] != 0 and grp.get(b) != "human":
            add("gravcomp", bname(b), [b], "violation", f"gravity compensation {float(m.body_gravcomp[b]):g} on a non-human body")
    for a in range(m.nu):
        tt, tid = int(m.actuator_trntype[a]), int(m.actuator_trnid[a, 0])
        if tt == int(mujoco.mjtTrn.mjTRN_JOINT):
            b = int(m.jnt_bodyid[tid])
            if grp.get(b) != "human":
                add("actuator", m.actuator(a).name, [b], "violation", "an actuator on a non-human joint")
        elif tt == int(mujoco.mjtTrn.mjTRN_BODY):          # an adhesion actuator (R1 material model, or glue)
            b = int(tid)
            if posed is None:
                posed = _posed_data(m, env)
            v, r = adhesion_verdict(m, a, grp, info, posed, objects)
            add("adhesion", m.actuator(a).name, [b], v, r)
        elif tt != int(mujoco.mjtTrn.mjTRN_TENDON):
            add("actuator", m.actuator(a).name, [], "violation", f"non-joint transmission {tt}")
    # runtime hooks and the assist
    if env is not None:
        for h in getattr(env, "hooks", []):
            mod = type(h).__module__
            if getattr(env, "assist", None) is h:
                add("hook", type(h).__name__, [], "violation", "assist mode is on")
            elif _is_fracture_hook(h):                 # rule 3f: only the declared, audited fracture law
                obj = getattr(h, "obj", None)
                rb = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_BODY, obj) if isinstance(obj, str) else -1
                v, r = fracture_verdict(m, h, grp, info, objects)
                add("fracture", f"{type(h).__name__}({obj})", [rb] if rb >= 0 else [], v, r)
            elif mod.startswith(MECHANISM_HOOK_MODULES):
                add("hook", type(h).__name__, [], "allowed", f"object mechanism hook from {mod}")
            else:
                add("hook", type(h).__name__, [], "violation", f"runtime hook from {mod}")
        if getattr(env, "assist", None) is not None and not any(i["name"] == type(env.assist).__name__ for i in items):
            add("hook", "assist", [], "violation", "assist mode is on")
        if hasattr(env, "hooks"):                      # rule 3f: a declared fracture must be run by its FractureHook
            fh = _fracture_cls()
            run = {getattr(h, "obj", None) for h in env.hooks if fh is not None and type(h) is fh}
            for o in sorted(objects):
                if _fracture_decl(info, o) and o not in run:
                    rb = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_BODY, o)
                    add("fracture", o, [rb] if rb >= 0 else [], "violation",
                        f"objects.{o}.fracture is declared but no FractureHook runs it (its cells would hang on bare "
                        "joint springs that another mechanism could release)")
    try:
        base = base_audit(m, env)
    except Exception as e:                              # the base audit assumes a cup; never let it mask the result
        base = {"error": repr(e)}
    viol = [i for i in items if i["verdict"] == "violation"]
    counts = Counter((i["kind"], i["verdict"]) for i in items)
    return {"ok": not viol, "items": items, "violations": viol,
            "counts": {f"{k}:{v}": n for (k, v), n in sorted(counts.items())},
            "groups": sorted(objects), "base": base}


def format_audit(rep: dict) -> str:
    lines = [f"audit: {'OK' if rep['ok'] else 'VIOLATIONS'}; objects {rep['groups']}; counts {rep['counts']}"]
    for i in rep["violations"]:
        lines.append(f"  VIOLATION {i['kind']} {i['name']} bodies {i['bodies']}: {i['reason']}")
    allowed = Counter(i["reason"].split(" of ")[0] if i["kind"] != "hook" else i["reason"] for i in rep["items"] if i["verdict"] == "allowed")
    for r, n in allowed.most_common():
        lines.append(f"  allowed x{n}: {r}")
    return "\n".join(lines)
