"""The mid-height slab design (SlabShape mid_*) and the caliper's opt-in keys stay off by default; the
mid design puts the thumb pad on the near SIDE face at mid height with its end beside the face. One env build, no step."""
import inspect

import numpy as np

from hoigenbench.grasp.families import flat
from hoigenbench.skills.slab import SlabShape


def test_mid_opt_ins_default_off():
    assert flat.TUNE["caliper_shape_extra"] == {}
    assert flat.TUNE["cage_lift_m"] is None            # the caliper's hold gets no cage keys by default
    p = inspect.signature(SlabShape.__init__).parameters
    assert p["mid_frac"].default is None and p["mid_frac_f"].default is None


def test_mid_design_thumb_on_the_side_face():
    from pathlib import Path
    import tempfile
    from hoigenbench.grasp import api, bench
    from hoigenbench.skills.executor import Plan, PlanExecutor
    entry = api.catalog_object("tv_remote")
    with tempfile.TemporaryDirectory() as wd:
        _, env, _, _ = bench.make_env(entry, "R", 1, Path(wd))
        obs = env.reset()
        ctx = PlanExecutor(env.info, Plan()).ctx
        ctx.obs = obs
        ctx.scene.update(obs)
        name = env.info["object_names"][0]
        kw = dict(flat.TUNE["shape_kw"])
        sh = SlabShape(ctx, "R", name, thumb_x=0.0, finger_dx=(-0.024, 0.0, 0.024), mid_frac=0.5, mid_frac_f=0.35,
                       mid_gap_f=0.007, **kw)
        W, H = sh.dims["W"], sh.dims["H"]
        kin = ctx.kin
        kin.set_commanded(sh.q_pre)
        w = kin.wrist("R")
        p_l, R_l = sh.T_obj

        def in_slab(pw):
            return p_l + R_l @ (w.R.T @ (np.asarray(pw) - w.p))
        th = in_slab(kin.body_pose("RightHandThumb3_pad").p)      # the pad's skin point (its body origin)
        end = in_slab(kin.site("RightHandThumbEnd"))
        assert abs(th[2] - 0.5 * H) < 0.004, th                   # mid height, not the top edge (old design: z ~ H)
        assert W / 2 - 0.001 < th[1] < W / 2 + 0.008, th          # just outside the near side face
        assert end[1] > W / 2 - 0.003, end                        # the thumb's end beside the face, not inside the slab
