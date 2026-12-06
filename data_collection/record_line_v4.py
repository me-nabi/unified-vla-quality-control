"""Record the v4 additions to the conveyor dataset: targeted, validated teacher demonstrations.

    python -m data_collection.record_line_v4 --mode hard      --workers 3   # A  300 line runs
    python -m data_collection.record_line_v4 --mode nearmiss  --workers 3   # B  600 pick runs
    python -m data_collection.record_line_v4 --mode corrected --workers 3   # C  400 pick runs
    python -m data_collection.record_line_v4 --mode crowded   --workers 3   # D  200 line runs
    python -m data_collection.record_line_v4 --mode layout    --workers 3   # E  300 line runs
    python -m data_collection.record_line_v4 --all --workers 3              # all five, in this order

Output: recordings/v4_<mode>/episodes/seed_XXXXXXX/ with the same files as record_line_v3
(4 videos, data.npz, meta.json), so convert_line_v3.py reads them unchanged. Re-running resumes.

Every episode is checked before it is kept (data_collection/validate_v4.py): the outcome (every
defect upright in the box, nothing else in it, nothing knocked over or dropped), the motion (no
jumps, no gripper chatter, the carried bottle never slips in the hand or touches the box on the way),
the robot never touches a good bottle, the belt or the box, the defect label matches the bottle
being picked, and all four videos decode with the right frame count. A failed episode is deleted
at once and the next seed is recorded instead, until the wanted number of good episodes exists.

What each mode adds (docs/DATASET_ANALYSIS.md, the "what to add" plan):
  A hard       2 defects per run, the big glass_500 preferred as the defective bottle: the scenes
               the v3 teacher failed and threw away
  B nearmiss   a deliberate small mistake, then the correct recovery, the belt kept stopped:
               grasp 2.5-4.5 cm beside the bottle in 8 directions (blocked descent -> rise and re-aim,
               or fingers close on nothing -> retry), grasp closed 3-5 cm above the cap, or a slip during
               the lift. The mistake's frames are recovery 1 (no action loss), the rest recovery 2
  C corrected  the arm is pushed off course (smooth pulses, 2-4 cm) during the approach and the
               start of the descent; the labels are the teacher's clean correction (no deliberate
               error, recovery 0). The closest thing to DAgger without a trained model
  D crowded    bottles 8-10 cm apart (a good bottle right next to a defect), 2 defects. (3 defects
               were tried: the box is too small for a third bottle plus the open fingers)
  E layout     bottles off-centre by up to 4 cm, belt 3-7 cm/s, the box moved up to 4 cm
  F visual     on half of all runs: light intensity, colour and position, floor, wall, belt and frame
               tint, agentview camera pose jitter (+-2 cm, +-3 deg; box and pick area always
               fully in view). The inspection lights and the close-up cameras stay fixed.

Less jitter than v3: the executed-action noise is 0.02 (v3 0.05); every move is the same
minimum-jerk teacher. Line modes have no deliberate misses (clean demonstrations); the recovery
data comes from B and C only.
"""
import argparse
import json
import os
import shutil
import sys
import time

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, REPO)
os.environ.setdefault("MUJOCO_GL", "egl")

import numpy as np

from data_collection import line_v3 as L
from data_collection import validate_v4 as V
from data_collection.record_demos import git_version
from data_collection.record_line_v3 import VideoWriters, draw_defect, VIDEO_CRF

FORMAT_VERSION = 4
MODES = ("hard", "nearmiss", "corrected", "crowded", "layout")
EPISODES = {"hard": 300, "nearmiss": 600, "corrected": 400, "crowded": 200, "layout": 300}
SEED_BASE = {"hard": 600_000, "nearmiss": 700_000, "corrected": 800_000, "crowded": 900_000, "layout": 1_000_000}
KIND = {"hard": "line", "nearmiss": "pick", "corrected": "pick", "crowded": "line", "layout": "line"}
DEFECT_COUNT_PROBS = (0.10, 0.45, 0.45)
DESIGN_WEIGHT_HARD = {"glass_500": 3.0}      # A: chance of a bottle being chosen as defective, by design
VISUAL_PROB = 0.5                            # F
ACTION_NOISE = 0.02
TARGET_NOISE_XY = 0.003
TARGET_NOISE_Z = 0.004
SLOT_JITTER = 0.003
PICK_START_AHEAD = (0.04, 0.105)
SETTLE_STEPS = {"line": 30, "pick": 20}
MAX_STEPS = {"line": 2000, "pick": 900}
# B: kinds of deliberate mistake and their shares
NEARMISS_KINDS = {"beside": 0.65, "high": 0.20, "slip": 0.15}
BESIDE_DIST = (0.025, 0.045)                 # closer "misses" are not misses: the open gripper still catches the bottle
HIGH_DZ = (0.03, 0.05)                       # fingers close this far above the cap, in free air
SLIP = dict(after_dz=0.015, steps=6)              # opens 1.5 cm up: the bottle drops back standing
# C: perturbation pulses added to the executed action (labels stay clean)
PUSH_APPROACH = dict(amp=(0.25, 0.45), steps=(6, 10), start=(3, 12))
PUSH_DESCEND = dict(prob=0.5, amp=(0.10, 0.18), steps=(4, 6))
# E
LATERAL = 0.04
BELT_SPEED = (0.03, 0.07)
BOX_DX, BOX_DY = 0.04, (0.0, 0.04)
# D
CROWD_SPACING = (0.08, 0.10)
CROWD_DEFECTS = 2                            # 3 do not fit cleanly: the open fingers touch the bottles already in the box


# ---------------------------------------------------------------------------------------- scene
def choose_defects(env, names, count, rng, design_weight=None):
    """Make exactly `count` bottles defective (those whose design allows a line defect),
    chosen with optional per-design weights; the rest good."""
    able = [n for n in names if draw_defect(env, n, rng, None)]
    w = np.array([(design_weight or {}).get(env.bottle_shapes[n].name, 1.0) for n in able], float)
    count = min(count, len(able))
    bad = set(rng.choice(able, size=count, replace=False, p=w / w.sum())) if count else set()
    for n in names:
        env.set_bottle_defect(n, draw_defect(env, n, rng, None) if n in bad else None, rng)


def move_bottle(env, name, x=None, y=None):
    joint = env.objects_dict[name].joints[-1]
    q = env.sim.data.get_joint_qpos(joint).copy()
    if x is not None:
        q[0] = x
    if y is not None:
        q[1] = y
    env.sim.data.set_joint_qpos(joint, q)


def setup_scene(env, mode, rng):
    """Defects, positions, belt speed and box position for this mode. Returns the layout facts."""
    names, pos, _ = L.bottle_state(env)
    order = list(np.argsort(pos[:, 0]))              # most downstream first
    layout = dict(belt_speed=0.05, lateral=None, spacing=None, box_shift=None)
    env.belt_speed = 0.05
    if mode == "hard":
        choose_defects(env, names, 2, rng, DESIGN_WEIGHT_HARD)
    elif mode == "crowded":
        choose_defects(env, names, CROWD_DEFECTS, rng)
        x = pos[order[0], 0]
        gaps = []
        for i in order[1:]:
            gap = rng.uniform(*CROWD_SPACING)
            x += gap
            gaps.append(round(float(gap), 4))
            move_bottle(env, names[i], x=x)
        layout["spacing"] = gaps
    elif mode == "layout":
        k = int(rng.choice(len(DEFECT_COUNT_PROBS), p=np.array(DEFECT_COUNT_PROBS) / sum(DEFECT_COUNT_PROBS)))
        choose_defects(env, names, k, rng)
        dx, dy = rng.uniform(-BOX_DX, BOX_DX), rng.uniform(*BOX_DY)
        q = env.sim.data.get_joint_qpos("reject_bin_1_joint0").copy()
        q[0] += dx
        q[1] += dy
        env.sim.data.set_joint_qpos("reject_bin_1_joint0", q)
        hi = LATERAL - 0.01 if dx > 0.02 and dy < 0.01 else LATERAL      # keep clear of a box moved towards the lane
        lateral = rng.uniform(-LATERAL, hi, len(names))
        for n, y in zip(names, lateral):
            move_bottle(env, n, y=y)
        env.belt_speed = float(rng.uniform(*BELT_SPEED))
        layout.update(belt_speed=round(env.belt_speed, 4), lateral=[round(float(v), 4) for v in lateral],
                      box_shift=[round(float(dx), 4), round(float(dy), 4)])
    else:                                            # pick runs: one defect just before the stop point
        first = next(i for i in order if draw_defect(env, names[i], rng, None))
        for i, n in enumerate(names):
            env.set_bottle_defect(n, draw_defect(env, n, rng, None) if i == first else None, rng)
        shift = (L.STOP_X + rng.uniform(*PICK_START_AHEAD)) - pos[first, 0]
        for n in names:
            joint = env.objects_dict[n].joints[-1]
            q = env.sim.data.get_joint_qpos(joint).copy()
            q[0] += shift
            env.sim.data.set_joint_qpos(joint, q)
    env.sim.forward()
    return layout


# --------------------------------------------------------------------------------------- visual
VIS_LIGHTS = ("light1", "light2", "light3")
VIS_MATERIALS = {"floorplane": (0.7, 1.3), "walls_mat": (0.7, 1.3), "belt_mat": (0.85, 1.15), "frame_mat": (0.75, 1.25)}


def project(env, cam, points):
    """Normalised image coordinates (u right, v down, 0..1) of world points in a camera."""
    m, d = env.sim.model, env.sim.data
    cid = m.camera_name2id(cam)
    pos, R = d.cam_xpos[cid], d.cam_xmat[cid].reshape(3, 3)
    pc = (np.asarray(points) - pos) @ R                  # camera frame: x right, y up, looking along -z
    f = 0.5 / np.tan(np.radians(m.cam_fovy[cid]) / 2)
    depth = -pc[:, 2]
    return np.stack([0.5 + f * pc[:, 0] / depth, 0.5 - f * pc[:, 1] / depth], 1), depth


def view_points(env):
    """What must stay fully in the agentview image: the box (rim corners) and the pick area."""
    bx, by, bz = env.sim.data.get_joint_qpos("reject_bin_1_joint0")[:3]
    box = [[bx + sx * 0.08, by + sy * 0.06, bz + 0.08] for sx in (-1, 1) for sy in (-1, 1)]
    pick = [[x, y, z] for x in (-0.02, 0.12) for y in (-0.06, 0.06) for z in (0.90, 1.07)]
    return np.array(box + pick)


def in_view(env, margin=0.03):
    uv, depth = project(env, "agentview", view_points(env))
    return bool((depth > 0).all() and (uv > margin).all() and (uv < 1 - margin).all())


def randomize_visuals(env, rng):
    """F: lights, material tints and agentview pose. The model is rebuilt on every reset (hard
    reset), so nothing carries over to the next episode."""
    import mujoco
    import robosuite.utils.transform_utils as T
    m = env.sim.model
    facts = dict(lights={}, materials={}, headlight=None, camera=None)
    for name in VIS_LIGHTS:
        i = m.light_name2id(name)
        scale = float(rng.uniform(0.6, 1.4))
        tint = rng.uniform(0.92, 1.08, 3)
        m.light_diffuse[i] = np.clip(m.light_diffuse[i] * scale * tint, 0, 1)
        m.light_pos[i][:2] += rng.uniform(-0.5, 0.5, 2)
        facts["lights"][name] = dict(scale=round(scale, 3), tint=np.round(tint, 3).tolist())
    hl = m._model.vis.headlight
    s = float(rng.uniform(0.7, 1.3))
    hl.diffuse[:] = np.clip(np.asarray(hl.diffuse) * s, 0, 1)
    hl.ambient[:] = np.clip(np.asarray(hl.ambient) * s, 0, 1)
    facts["headlight"] = round(s, 3)
    for name, (lo, hi) in VIS_MATERIALS.items():
        i = mujoco.mj_name2id(m._model, mujoco.mjtObj.mjOBJ_MATERIAL, name)
        f = rng.uniform(lo, hi, 3)
        m.mat_rgba[i][:3] = np.clip(m.mat_rgba[i][:3] * f, 0, 1)
        facts["materials"][name] = np.round(f, 3).tolist()
    cid = m.camera_name2id("agentview")
    pos0, quat0 = m.cam_pos[cid].copy(), m.cam_quat[cid].copy()
    for _ in range(30):
        dp = rng.uniform(-0.02, 0.02, 3)
        axis = rng.normal(size=3)
        angle = np.radians(rng.uniform(0, 3.0))
        dq = T.convert_quat(T.axisangle2quat(axis / np.linalg.norm(axis) * angle), to="wxyz")
        m.cam_pos[cid] = pos0 + dp
        w1, x1, y1, z1 = dq
        w2, x2, y2, z2 = quat0
        m.cam_quat[cid] = [w1 * w2 - x1 * x2 - y1 * y2 - z1 * z2, w1 * x2 + x1 * w2 + y1 * z2 - z1 * y2,
                           w1 * y2 - x1 * z2 + y1 * w2 + z1 * x2, w1 * z2 + x1 * y2 - y1 * x2 + z1 * w2]
        env.sim.forward()
        if in_view(env):
            facts["camera"] = dict(dpos=np.round(dp, 4).tolist(), angle_deg=round(float(np.degrees(angle)), 2))
            break
    else:
        m.cam_pos[cid], m.cam_quat[cid] = pos0, quat0
        env.sim.forward()
    return facts


# -------------------------------------------------------------------------------------- contacts
class ContactWatch:
    """Per step: which bottles the robot touches, whether it touches the box or the belt, which
    bottles touch the box."""

    def __init__(self, env, names):
        import mujoco
        m = env.sim.model
        mm = m._model
        body = lambda g: mujoco.mj_id2name(mm, mujoco.mjtObj.mjOBJ_BODY, int(mm.geom_bodyid[g])) or ""
        self.kind = np.full(mm.ngeom, -1, np.int16)      # -1 other, 0..4 bottle, 10 robot, 11 box, 12 belt
        roots = {mm.body_rootid[env.obj_body_id[n]]: i for i, n in enumerate(names)}
        bin_root = mm.body_rootid[m.body_name2id("reject_bin_1_main")]
        for g in range(mm.ngeom):
            r = mm.body_rootid[mm.geom_bodyid[g]]
            b = body(g)
            if r in roots:
                self.kind[g] = roots[r]
            elif r == bin_root:
                self.kind[g] = 11
            elif b.startswith(("robot0_", "gripper0_")):
                self.kind[g] = 10
        for g in env._belt_geom_ids:
            self.kind[g] = 12
        self.data = env.sim.data

    def step(self):
        robot, bottle_box = 0, 0
        d = self.data
        for i in range(d.ncon):
            c = d.contact[i]
            a, b = self.kind[c.geom1], self.kind[c.geom2]
            if a == 10 or b == 10:
                o = b if a == 10 else a
                if 0 <= o <= 4:
                    robot |= 1 << int(o)
                elif o == 11:
                    robot |= 1 << 5
                elif o == 12:
                    robot |= 1 << 6
            if (a == 11 and 0 <= b <= 4) or (b == 11 and 0 <= a <= 4):
                bottle_box |= 1 << int(b if a == 11 else a)
        return robot, bottle_box


# --------------------------------------------------------------------------------------- record
def record_episode(env, seed, folder, mode):
    from scripted_pick import ScriptedPicker

    kind = KIND[mode]
    np.random.seed(seed)
    env.reset()
    rng = np.random.default_rng(seed + 7_919)
    layout = setup_scene(env, mode, rng)
    visual = randomize_visuals(env, rng) if rng.random() < VISUAL_PROB else None
    obs, _, _, _ = env.step(np.zeros(7))
    names = env.inspection_bottles
    shapes = env.bottle_shapes
    defects = dict(env.bottle_defects)
    bin_xy, bin_z = np.array(obs["reject_bin_1_pos"][:2]), float(obs["reject_bin_1_pos"][2])
    slots = None
    env.belt_active = True

    keys = list(L.CAMERAS)
    log = {k: [] for k in ("action", "action_executed", "belt_cmd", "phase", "target", "target_xyz", "recovery",
                           "perturbed", "robot_contact", "bottle_box_contact", "bin_pos",
                           "joint_pos", "joint_vel", "eef_pos", "eef_quat", "gripper_qpos",
                           "bottle_pos", "bottle_quat", "qpos", "qvel")}
    videos = VideoWriters(folder, keys)
    contacts = ContactWatch(env, names)
    body = [env.obj_body_id[n] for n in names]
    picker, pick_bottle, pause, handled, picks = None, None, 0, set(), []
    step, settle, push = 0, None, None
    try:
        while step < MAX_STEPS[kind]:
            _, pos, upright = L.bottle_state(env)
            quat = env.sim.data.body_xquat[body].copy()

            if settle is None and picker is None and pause == 0:
                ready = [i for i in np.argsort(pos[:, 0])
                         if defects[names[i]] and names[i] not in handled and upright[i]
                         and L.STOP_X_MIN <= pos[i, 0] <= L.STOP_X and abs(pos[i, 2] - L.BELT_Z) < 0.03]
                if ready:
                    pick_bottle, pause = int(ready[0]), L.PAUSE_STEPS
                    env.belt_active = False

            target_xyz = np.full(3, np.nan)
            phase = None
            if pause > 0:
                phase = "pause"
                pause -= 1
                if pause == 0:
                    n = names[pick_bottle]
                    xy = pos[pick_bottle, :2] + rng.normal(0, TARGET_NOISE_XY, 2)
                    top = pos[pick_bottle, 2] + shapes[n].height + rng.normal(0, TARGET_NOISE_Z)
                    opts, mistake = {}, None
                    if mode == "nearmiss":
                        mistake = str(rng.choice(list(NEARMISS_KINDS), p=list(NEARMISS_KINDS.values())))
                        if mistake == "beside":
                            dist = rng.uniform(*BESIDE_DIST)
                            ang = np.radians(45.0 * rng.integers(8) + rng.uniform(-15, 15))
                            opts["miss_offset"] = (dist * np.cos(ang), dist * np.sin(ang))
                        elif mistake == "high":
                            opts["miss_high"] = rng.uniform(*HIGH_DZ)
                        else:
                            opts["slip"] = SLIP
                    elif mode == "corrected":
                        d = rng.normal(size=3) * np.array([1.0, 1.0, 0.3])
                        push = dict(dir=d / np.linalg.norm(d), amp=rng.uniform(*PUSH_APPROACH["amp"]),
                                    steps=int(rng.integers(PUSH_APPROACH["steps"][0], PUSH_APPROACH["steps"][1] + 1)),
                                    start=int(rng.integers(PUSH_APPROACH["start"][0], PUSH_APPROACH["start"][1] + 1)),
                                    descend=None)
                        if rng.random() < PUSH_DESCEND["prob"]:
                            dd = rng.normal(size=2)
                            push["descend"] = dict(dir=np.array([*(dd / np.linalg.norm(dd)), 0.0]),
                                                   amp=rng.uniform(*PUSH_DESCEND["amp"]),
                                                   steps=int(rng.integers(PUSH_DESCEND["steps"][0], PUSH_DESCEND["steps"][1] + 1)))
                    picker = ScriptedPicker(
                        dict(label=n, xy=xy, top_z=top), bin_xy, bin_z, slot=len(picks), log=lambda *_: None,
                        smooth=True, slot_jitter=rng.normal(0, SLOT_JITTER, 2), bottle_radius=shapes[n].r_body,
                        held_offset=lambda o, b=body[pick_bottle]: env.sim.data.body_xpos[b][:2] - o["robot0_eef_pos"][:2],
                        retarget=lambda b=body[pick_bottle]: env.sim.data.body_xpos[b][:2].copy(),
                        slots=slots, reaim_on_stall=True, early_empty_check=True, **opts)
                    picks.append(dict(bottle=n, defect=defects[n], start_step=step + 1, mistake=mistake,
                                      planned_miss=None if "miss_offset" not in opts else [round(float(v), 4) for v in opts["miss_offset"]],
                                      miss_high=None if "miss_high" not in opts else round(float(opts["miss_high"]), 4),
                                      push=None if push is None else dict(amp=round(float(push["amp"]), 3), steps=push["steps"],
                                                                          descend=push["descend"] is not None)))
            action = np.zeros(7)
            action[6] = -1.0
            recovery, perturbed = 0, 0
            if picker is not None:
                phase = picker.phase
                t_phase = picker.steps_in_phase
                pre_missing = picker.missing_on_purpose
                if phase == "release" and t_phase == 0:
                    zaxis = env.sim.data.body_xmat[body[pick_bottle]].reshape(3, 3)[:, 2]
                    picks[-1].update(release_bottle=[round(float(v), 4) for v in pos[pick_bottle]],
                                     release_tilt_deg=round(float(np.degrees(np.arccos(np.clip(zaxis[2], -1, 1)))), 1))
                action = picker.step(obs)
                target_xyz = np.array([*picker.xy, picker.top_z])
                if picker.slip is not None:      # the deliberate opening happens inside step()
                    slip_frame = phase == "lift" and action[6] < 0 and (picker.attempt == 1 or picker.phase == "approach")
                    recovery = 1 if slip_frame else \
                        (2 if picker._slip_left is not None else 0)
                elif picker.planned_misses:
                    recovery = 1 if pre_missing else 2
                if picker.done:
                    picks[-1].update(end_step=step, attempts=picker.attempt, succeeded=bool(picker.succeeded),
                                     unplanned_failures=picker.unplanned_failures)
                    handled.add(names[pick_bottle])
                    picker, pick_bottle, push = None, None, None
                    env.belt_active = True
                    if kind == "pick":
                        settle = SETTLE_STEPS[kind]
            elif phase is None:
                phase = "run" if settle is None else "end"

            executed = action.copy()
            if phase not in ("run", "pause", "end", "done"):
                executed[:3] = np.clip(executed[:3] + rng.normal(0, ACTION_NOISE, 3), -1, 1)
            if push is not None and picker is not None and picker.attempt == 1:
                pulse = None
                if phase == "approach" and push["start"] <= t_phase < push["start"] + push["steps"]:
                    pulse, k = push, t_phase - push["start"]
                elif phase == "descend" and push["descend"] is not None and 1 <= t_phase < 1 + push["descend"]["steps"]:
                    pulse, k = push["descend"], t_phase - 1
                if pulse is not None:
                    executed[:3] = np.clip(executed[:3] + pulse["amp"] * np.sin(np.pi * (k + 0.5) / pulse["steps"]) * pulse["dir"], -1, 1)
                    perturbed = 1

            robot_c, box_c = contacts.step()
            videos.add(obs)
            for k, v in (("action", action), ("action_executed", executed), ("belt_cmd", env.belt_active),
                         ("phase", L.PHASES.index(phase)), ("target", -1 if pick_bottle is None else pick_bottle),
                         ("target_xyz", target_xyz), ("recovery", recovery), ("perturbed", perturbed),
                         ("robot_contact", robot_c), ("bottle_box_contact", box_c),
                         ("bin_pos", obs["reject_bin_1_pos"]),
                         ("joint_pos", obs["robot0_joint_pos"]), ("joint_vel", obs["robot0_joint_vel"]),
                         ("eef_pos", obs["robot0_eef_pos"]), ("eef_quat", obs["robot0_eef_quat"]),
                         ("gripper_qpos", obs["robot0_gripper_qpos"]), ("bottle_pos", pos), ("bottle_quat", quat),
                         ("qpos", env.sim.data.qpos), ("qvel", env.sim.data.qvel)):
                log[k].append(np.array(v, copy=True))

            obs, _, _, _ = env.step(executed)
            step += 1
            if settle is not None:
                settle -= 1
                if settle <= 0:
                    break
            elif kind == "line" and picker is None and pause == 0 and all(
                    obs[f"{n}_pos"][0] < L.STOP_X_MIN or obs[f"{n}_pos"][2] < 0.85 for n in names):
                settle = SETTLE_STEPS[kind]
    finally:
        videos.close()

    _, final, upright = L.bottle_state(env)
    in_bin = {n: bool(env._eval_predicate(["in", n, "reject_bin_1_contain_region"])) for n in names}
    tilt = np.degrees(np.arccos(np.clip(env.sim.data.body_xmat[body].reshape(-1, 3, 3)[:, 2, 2], -1, 1)))
    meta = dict(
        seed=seed, mode=mode, kind=kind, format_version=FORMAT_VERSION, steps=step, instruction=L.INSTRUCTION,
        bottles=[dict(name=n, design=shapes[n].name, height=float(shapes[n].height), radius=float(shapes[n].r_body),
                      defect=defects[n], in_reject_box=in_bin[n], final_tilt_deg=round(float(tilt[i]), 1),
                      final_pos=[round(float(v), 4) for v in final[i]]) for i, n in enumerate(names)],
        picks=picks, recovery_picks=sum(p["mistake"] is not None for p in picks), layout=layout, visual=visual,
        success_check=bool(env._check_success()), timeout=step >= MAX_STEPS[kind],
    )
    arrays = {k: np.stack(v) for k, v in log.items()}
    for k in arrays:
        if arrays[k].dtype == np.float64 and k not in ("qpos", "qvel"):
            arrays[k] = arrays[k].astype(np.float32)
    for k in ("belt_cmd", "phase", "target", "recovery", "perturbed", "bottle_box_contact"):
        arrays[k] = arrays[k].astype(np.int8)
    arrays["robot_contact"] = arrays["robot_contact"].astype(np.int16)
    problems = V.check_episode(arrays, meta) + V.check_videos(folder, len(arrays["action"]))
    meta.update(kept=not problems, problems=problems, checks=V.summary(arrays, meta))
    if not problems or os.environ.get("V4_SAVE_ALL"):          # V4_SAVE_ALL: keep rejected ones too (debugging)
        np.savez_compressed(os.path.join(folder, "data.npz"), **arrays)
        with open(os.path.join(folder, "meta.json"), "w") as f:
            json.dump(meta, f, indent=1)
    return not problems, meta


def write_info(root, mode):
    import pipeline_demo as line
    info = dict(
        format_version=FORMAT_VERSION, mode=mode, kind=KIND[mode], fps=L.FPS, instruction=L.INSTRUCTION,
        code_version=git_version(), layout="v3", wrist_camera="tilted",
        cameras={k: dict(camera=c, height=r, width=r, file=f"{k}.mp4", dataset_size=s)
                 for k, (c, r, s) in L.CAMERAS.items()},
        video=dict(codec="libx264", crf=VIDEO_CRF, pixel_format="yuv420p", orientation="upright"),
        controller=line.CONTROLLER_CONFIG, belt_extension=line.BELT_EXTENSION,
        defect_types=L.LINE_DEFECTS, stop_x=L.STOP_X, pause_steps=L.PAUSE_STEPS, smooth=True, action_noise=ACTION_NOISE,
        target_noise=dict(xy=TARGET_NOISE_XY, z=TARGET_NOISE_Z), visual_prob=VISUAL_PROB, phases=L.PHASES,
        mode_settings=dict(hard=dict(defects=2, design_weight=DESIGN_WEIGHT_HARD),
                           nearmiss=dict(kinds=NEARMISS_KINDS, beside_dist=BESIDE_DIST, high_dz=HIGH_DZ, slip=SLIP),
                           corrected=dict(approach=PUSH_APPROACH, descend=PUSH_DESCEND),
                           crowded=dict(spacing=CROWD_SPACING, defects=CROWD_DEFECTS),
                           layout=dict(lateral=LATERAL, belt_speed=BELT_SPEED, box_dx=BOX_DX, box_dy=BOX_DY))[mode],
        validation=V.RULES,
        fields={
            "action": "(T,7) teacher action = training label: OSC_POSE deltas xyz, axis-angle xyz, gripper (-1 open, +1 close)",
            "action_executed": "(T,7) sent to the simulator: the label plus noise on xyz during picks (+ the push pulses in mode corrected)",
            "belt_cmd": "(T,) 1 = main belt running", "phase": "(T,) index into `phases`",
            "recovery": "(T,) 0 normal, 1 deliberate mistake (no action loss), 2 the recovery after it",
            "perturbed": "(T,) 1 = a push pulse was added to the executed action (labels stay clean)",
            "robot_contact": "(T,) bits 0-4 robot touches bottle i, bit 5 the box, bit 6 the belt",
            "bottle_box_contact": "(T,) bit i = bottle i touches the box", "bin_pos": "(T,3) box position",
            "target": "(T,) index of the bottle being picked, -1 if none", "target_xyz": "(T,3) grasp target (NaN if none)",
            "joint_pos/joint_vel": "(T,7)", "eef_pos": "(T,3)", "eef_quat": "(T,4) xyzw", "gripper_qpos": "(T,2)",
            "bottle_pos": "(T,5,3)", "bottle_quat": "(T,5,4) wxyz", "qpos/qvel": "full MuJoCo state (float64)",
        },
    )
    with open(os.path.join(root, "info.json"), "w") as f:
        json.dump(info, f, indent=1)


def count(ep_dir):
    return len([d for d in os.listdir(ep_dir) if d.startswith("seed_")])


def worker(root, seeds, target, worker_id, mode):
    ep_dir = os.path.join(root, "episodes")
    failed = set()
    for p in os.listdir(root):
        if p.startswith("failed_"):
            with open(os.path.join(root, p)) as f:
                failed |= {int(line.split()[0]) for line in f if line.strip()}
    env, kept_now, t0, resets = None, 0, time.time(), 0
    for seed in seeds:
        if count(ep_dir) >= target:
            break
        final = os.path.join(ep_dir, f"seed_{seed:07d}")
        if os.path.exists(final) or seed in failed:
            continue
        if env is None or resets >= 40:
            if env is not None:
                env.close()
            env, resets = L.make_env(defect_count_probs=DEFECT_COUNT_PROBS), 0
        tmp = os.path.join(root, "tmp", f"seed_{seed:07d}")
        shutil.rmtree(tmp, ignore_errors=True)
        os.makedirs(tmp)
        t = time.time()
        try:
            kept, meta = record_episode(env, seed, tmp, mode)
        except Exception as e:                           # a simulator error: drop the episode, fresh env
            kept, meta = False, dict(problems=[f"error: {type(e).__name__}: {e}"], steps=0, picks=[], recovery_picks=0)
            env.close()
            env = None
        resets += 1
        if kept and count(ep_dir) < target:
            os.rename(tmp, final)
            kept_now += 1
        else:
            shutil.rmtree(tmp, ignore_errors=True)
            if not kept:
                with open(os.path.join(root, f"failed_w{worker_id}.txt"), "a") as f:
                    f.write(f"{seed} {'; '.join(meta['problems'])}\n")
        print(f"[{mode} w{worker_id}] seed {seed}: {'KEPT' if kept else 'deleted (' + '; '.join(meta['problems'][:3]) + ')'}"
              f"  {meta['steps']} steps, {len(meta['picks'])} picks, {time.time() - t:.0f}s"
              f" | kept {count(ep_dir)}/{target}", flush=True)
    if env is not None:
        env.close()
    print(f"[{mode} w{worker_id}] finished: {kept_now} kept in {(time.time() - t0) / 60:.0f} min", flush=True)


def run_mode(mode, episodes, workers, name=None, seed_base=None):
    root = os.path.join(REPO, "recordings", name or f"v4_{mode}")
    os.makedirs(os.path.join(root, "episodes"), exist_ok=True)
    shutil.rmtree(os.path.join(root, "tmp"), ignore_errors=True)
    write_info(root, mode)
    base = SEED_BASE[mode] if seed_base is None else seed_base
    seeds = range(base, base + 20 * episodes)
    if workers == 1:
        worker(root, seeds, episodes, 0, mode)
    else:
        import multiprocessing as mp
        ctx = mp.get_context("spawn")
        procs = [ctx.Process(target=worker, args=(root, seeds[k::workers], episodes, k, mode)) for k in range(workers)]
        for pr in procs:
            pr.start()
        for pr in procs:
            pr.join()
    print(f"[{mode}] done: {count(os.path.join(root, 'episodes'))}/{episodes} episodes in {root}", flush=True)


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--mode", choices=MODES)
    p.add_argument("--all", action="store_true", help="record all five modes, one after the other")
    p.add_argument("--episodes", type=int, default=None, help="good episodes wanted (default: the plan's number)")
    p.add_argument("--name", default=None, help="recordings/<name> (default v4_<mode>)")
    p.add_argument("--workers", type=int, default=1)
    p.add_argument("--seed-base", type=int, default=None)
    args = p.parse_args()
    if not args.all and not args.mode:
        p.error("give --mode or --all")
    for mode in (MODES if args.all else [args.mode]):
        run_mode(mode, args.episodes or EPISODES[mode], args.workers, None if args.all else args.name, args.seed_base)


if __name__ == "__main__":
    main()
