"""Record the v3 teacher demonstrations of the inspection line (dataset conveyor_v3).

    python -m data_collection.record_line_v3 --mode line --episodes 702 --workers 3   # recordings/line_v3
    python -m data_collection.record_line_v3 --mode pick --episodes 600 --workers 3   # recordings/pick_v3

Rebuilt on 2026-12-01 after the original was lost. Every number below was measured from the
v3 dataset it produced (lerobot_data/conveyor_v3), see data_collection/line_v3.py.

What changed from record_demos.py (v1 / line_v1, line_v2):
  * cameras: agentview, the TILTED wrist camera (fingertips in view) and the two close-up
    cameras at the pick area, all 512 x 512 (agentview is shrunk to 256 in the dataset)
  * smooth teacher motion: every move follows a minimum-jerk path (ScriptedPicker smooth=True)
  * recovery examples: with --recovery-prob (0.31 measured) a pick starts with a deliberately
    mis-aimed grasp, 4-11 cm downstream of the bottle (measured median 6.9 cm, sideways up to
    +-3 cm); the fingers close on nothing, the arm lifts and retries on the true bottle.
    Logged per step as `recovery`: 1 during the mis-aimed approach/descend/grasp (left out of
    the action loss by train_joint), 2 for the rest of that pick (the miss and retry: learned)
  * the belt stops for a defective bottle at x <= 0.05 (v1: the pick zone -0.04..0.04)
  * the 5 line defects only; --mode pick weights the rare ones (crack, dented) up
  * --mode pick: short episodes that start with one defective bottle 4-10 cm before the stop
    point (the belt stops after 17-42 steps), one pick, then 20 steps of running belt
  * stricter keep rules: every defective bottle in the box standing upright, no good bottle in
    it, nothing on the floor, no bottle tipped over on the belt, no unplanned failed grasp

Output per episode (recordings/<name>/episodes/seed_XXXXXX/): agentview.mp4, wrist.mp4,
pick_front.mp4, pick_back.mp4 (upright, H.264 CRF 18), data.npz, meta.json. Re-running resumes.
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
from data_collection.record_demos import git_version

FORMAT_VERSION = 3
VIDEO_CRF = 18
SEED_BASE = {"line": 400_000, "pick": 500_000}
NAME = {"line": "line_v3", "pick": "pick_v3"}
DEFECT_COUNT_PROBS = (0.10, 0.45, 0.45)
DEFECT_WEIGHTS = {                       # relative weight of each defect type when one is drawn
    "line": None,                        # the environment's own choice (uniform over what the design allows)
    "pick": {"crack": 0.35, "dented": 0.35, "missing_cap": 0.10, "tilted_cap": 0.10, "low_fill": 0.10},
}
RECOVERY_PROB = 0.31
MISS_DX = (0.045, 0.10)                  # m downstream (-x) of the bottle
MISS_DY = 0.03                           # m, uniform +-
SMOOTH = True                            # minimum-jerk moves (ScriptedPicker smooth=True)
ACTION_NOISE = 0.05                      # executed-action noise during picks (label stays clean), as v1
TARGET_NOISE_XY = 0.003
TARGET_NOISE_Z = 0.004
SLOT_JITTER = 0.003                      # m, std, on the release slot
PICK_START_AHEAD = (0.04, 0.105)         # pick mode: defective bottle starts this far before STOP_X
SETTLE_STEPS = {"line": 30, "pick": 20}  # recorded after the line is clear / after the pick
MAX_STEPS = {"line": 1500, "pick": 700}


class VideoWriters:
    def __init__(self, folder, keys):
        import imageio
        self.keys = keys
        self.writers = {k: imageio.get_writer(os.path.join(folder, f"{k}.mp4"), fps=L.FPS, codec="libx264",
                                              quality=None, pixelformat="yuv420p", macro_block_size=16,
                                              ffmpeg_params=["-crf", str(VIDEO_CRF), "-preset", "fast"])
                        for k in keys}

    def add(self, obs):
        for k in self.keys:
            self.writers[k].append_data(np.ascontiguousarray(obs[f"{L.CAMERAS[k][0]}_image"][::-1]))

    def close(self):
        for w in self.writers.values():
            w.close()


def draw_defect(env, name, rng, weights):
    options = [d for d in L.LINE_DEFECTS if d in env.bottle_shapes[name].defects]
    if not options:
        return None
    if weights is None:
        return str(rng.choice(options))
    p = np.array([weights.get(d, 0.0) for d in options], float)
    p = p / p.sum() if p.sum() > 0 else None
    return str(rng.choice(options, p=p))


def setup_scene(env, mode, rng):
    """Line mode: re-draw defect types with the mode's weights. Pick mode: exactly one defective
    bottle, the most downstream one, moved to just before the stop point."""
    names, pos, _ = L.bottle_state(env)
    weights = DEFECT_WEIGHTS[mode]
    if mode == "line":
        if weights is not None:
            for n in names:
                if env.bottle_defects[n]:
                    env.set_bottle_defect(n, draw_defect(env, n, rng, weights), rng)
        return
    order = list(np.argsort(pos[:, 0]))
    first = None
    for i in order:                                   # the most downstream bottle that can carry a line defect
        if draw_defect(env, names[i], rng, weights):
            first = i
            break
    for i, n in enumerate(names):
        env.set_bottle_defect(n, draw_defect(env, n, rng, weights) if i == first else None, rng)
    shift = (L.STOP_X + rng.uniform(*PICK_START_AHEAD)) - pos[first, 0]
    for n in names:
        joint = env.objects_dict[n].joints[-1]
        q = env.sim.data.get_joint_qpos(joint).copy()
        q[0] += shift
        env.sim.data.set_joint_qpos(joint, q)
    env.sim.forward()


def record_episode(env, seed, folder, mode, recovery_prob, verbose=False):
    from scripted_pick import ScriptedPicker

    np.random.seed(seed)
    obs = env.reset()
    rng = np.random.default_rng(seed + 7_919)
    setup_scene(env, mode, rng)
    obs, _, _, _ = env.step(np.zeros(7))              # observations after the scene changes (not recorded)
    names = env.inspection_bottles
    shapes = env.bottle_shapes
    defects = dict(env.bottle_defects)
    bin_xy, bin_z = np.array(obs["reject_bin_1_pos"][:2]), float(obs["reject_bin_1_pos"][2])
    env.belt_active = True

    keys = list(L.CAMERAS)
    log = {k: [] for k in ("action", "action_executed", "belt_cmd", "phase", "target", "target_xyz", "recovery",
                           "joint_pos", "joint_vel", "eef_pos", "eef_quat", "gripper_qpos",
                           "bottle_pos", "bottle_quat", "qpos", "qvel")}
    videos = VideoWriters(folder, keys)
    picker, pick_bottle, pause, handled, picks = None, None, 0, set(), []
    step, settle, tipped = 0, None, set()
    body = [env.obj_body_id[n] for n in names]
    try:
        while step < MAX_STEPS[mode]:
            _, pos, upright = L.bottle_state(env)
            quat = env.sim.data.body_xquat[body].copy()
            for i, n in enumerate(names):            # knocked over on the main belt (not the one being carried)
                if not upright[i] and pos[i, 2] > 0.85 and pos[i, 0] > -0.3 and i != pick_bottle and n not in handled:
                    tipped.add(n)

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
                    miss = None
                    if rng.random() < recovery_prob:
                        miss = (-rng.uniform(*MISS_DX), rng.uniform(-MISS_DY, MISS_DY))
                    picker = ScriptedPicker(dict(label=n, xy=xy, top_z=top), bin_xy, bin_z, slot=len(picks),
                                            log=print if verbose else (lambda *_: None), smooth=SMOOTH, miss_offset=miss,
                                            slot_jitter=rng.normal(0, SLOT_JITTER, 2), bottle_radius=shapes[n].r_body,
                                            held_offset=lambda o, b=body[pick_bottle]: env.sim.data.body_xpos[b][:2] - o["robot0_eef_pos"][:2])
                    picks.append(dict(bottle=n, defect=defects[n], start_step=step + 1,
                                      planned_miss=None if miss is None else [float(miss[0]), float(miss[1])]))
            action = np.zeros(7)
            action[6] = -1.0
            recovery = 0
            if picker is not None:
                phase = picker.phase
                if picker.planned_misses:
                    recovery = 1 if picker.missing_on_purpose else 2
                if phase == "release" and picker.steps_in_phase == 0:     # diagnostics: how it was put down
                    zaxis = env.sim.data.body_xmat[body[pick_bottle]].reshape(3, 3)[:, 2]
                    picks[-1].update(release_eef=[round(float(v), 4) for v in obs["robot0_eef_pos"]],
                                     release_bottle=[round(float(v), 4) for v in pos[pick_bottle]],
                                     release_tilt_deg=round(float(np.degrees(np.arccos(np.clip(zaxis[2], -1, 1)))), 1))
                action = picker.step(obs)
                target_xyz = np.array([*picker.xy, picker.top_z])
                if picker.done:
                    picks[-1].update(end_step=step, attempts=picker.attempt, succeeded=bool(picker.succeeded),
                                     unplanned_failures=picker.unplanned_failures)
                    handled.add(names[pick_bottle])
                    picker, pick_bottle = None, None
                    env.belt_active = True
                    if mode == "pick":
                        settle = SETTLE_STEPS[mode]
            elif phase is None:
                phase = "run" if settle is None else "end"

            executed = action.copy()
            if phase not in ("run", "pause", "end", "done"):
                executed[:3] = np.clip(executed[:3] + rng.normal(0, ACTION_NOISE, 3), -1, 1)

            videos.add(obs)
            for k, v in (("action", action), ("action_executed", executed), ("belt_cmd", env.belt_active),
                         ("phase", L.PHASES.index(phase)), ("target", -1 if pick_bottle is None else pick_bottle),
                         ("target_xyz", target_xyz), ("recovery", recovery),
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
            elif mode == "line" and picker is None and pause == 0 and all(
                    obs[f"{n}_pos"][0] < L.STOP_X_MIN or obs[f"{n}_pos"][2] < 0.85 for n in names):
                settle = SETTLE_STEPS[mode]
    finally:
        videos.close()

    _, final, upright = L.bottle_state(env)
    in_bin = {n: bool(env._eval_predicate(["in", n, "reject_bin_1_contain_region"])) for n in names}
    problems = []
    if not env._check_success():
        problems.append("wrong bottles in the reject box")
    if any(p[2] < 0.5 for p in final):
        problems.append("bottle on the floor")
    if any(in_bin[n] and not upright[i] for i, n in enumerate(names)):
        problems.append("bottle lying in the reject box")
    if tipped:
        problems.append("bottle knocked over")
    if any(p.get("unplanned_failures", 1) > 0 or not p.get("succeeded", False) for p in picks):
        problems.append("failed grasp")
    if mode == "pick" and len(picks) != 1:
        problems.append("no pick")
    if step >= MAX_STEPS[mode]:
        problems.append("timeout")
    tilt = np.degrees(np.arccos(np.clip(env.sim.data.body_xmat[body].reshape(-1, 3, 3)[:, 2, 2], -1, 1)))
    meta = dict(
        seed=seed, mode=mode, steps=step, instruction=L.INSTRUCTION, kept=not problems, problems=problems,
        bottles=[dict(name=n, design=shapes[n].name, height=float(shapes[n].height), defect=defects[n],
                      in_reject_box=in_bin[n], final_tilt_deg=round(float(tilt[i]), 1)) for i, n in enumerate(names)],
        picks=picks, recovery_picks=sum(p["planned_miss"] is not None for p in picks),
    )
    if not problems:
        arrays = {k: np.stack(v) for k, v in log.items()}
        for k in arrays:
            if arrays[k].dtype == np.float64 and k not in ("qpos", "qvel"):
                arrays[k] = arrays[k].astype(np.float32)
        for k in ("belt_cmd", "phase", "target", "recovery"):
            arrays[k] = arrays[k].astype(np.int8)
        np.savez_compressed(os.path.join(folder, "data.npz"), **arrays)
        with open(os.path.join(folder, "meta.json"), "w") as f:
            json.dump(meta, f, indent=1)
    return not problems, meta


def write_info(root, mode, recovery_prob):
    import pipeline_demo as line
    info = dict(
        format_version=FORMAT_VERSION, mode=mode, fps=L.FPS, instruction=L.INSTRUCTION, code_version=git_version(),
        layout="v3", wrist_camera="tilted",
        cameras={k: dict(camera=c, height=r, width=r, file=f"{k}.mp4", dataset_size=s)
                 for k, (c, r, s) in L.CAMERAS.items()},
        video=dict(codec="libx264", crf=VIDEO_CRF, pixel_format="yuv420p", orientation="upright"),
        controller=line.CONTROLLER_CONFIG, belt_speed=line.BELT_SPEED, belt_extension=line.BELT_EXTENSION,
        defect_types=L.LINE_DEFECTS, defect_weights=DEFECT_WEIGHTS[mode], defect_count_probs=DEFECT_COUNT_PROBS,
        stop_x=L.STOP_X, pause_steps=L.PAUSE_STEPS, smooth=SMOOTH, action_noise=ACTION_NOISE,
        target_noise=dict(xy=TARGET_NOISE_XY, z=TARGET_NOISE_Z), recovery_prob=recovery_prob,
        miss=dict(dx=MISS_DX, dy=MISS_DY), phases=L.PHASES,
        fields={
            "action": "(T,7) teacher action = training label: OSC_POSE deltas xyz, axis-angle xyz, gripper (-1 open, +1 close)",
            "action_executed": "(T,7) sent to the simulator: the teacher action plus noise on xyz during picks",
            "belt_cmd": "(T,) 1 = main belt running during this step, 0 = stopped",
            "phase": "(T,) index into `phases`",
            "recovery": "(T,) 0 normal, 1 deliberately mis-aimed grasp (no action loss), 2 rest of that pick",
            "target": "(T,) index of the bottle being picked (into meta.json bottles), -1 if none",
            "target_xyz": "(T,3) grasp target the teacher used (NaN if none)",
            "joint_pos/joint_vel": "(T,7)", "eef_pos": "(T,3)", "eef_quat": "(T,4) xyzw", "gripper_qpos": "(T,2)",
            "bottle_pos": "(T,5,3) bottle base in world, order = meta.json bottles", "bottle_quat": "(T,5,4) wxyz",
            "qpos/qvel": "full MuJoCo state for exact re-rendering (float64)",
        },
    )
    with open(os.path.join(root, "info.json"), "w") as f:
        json.dump(info, f, indent=1)


def worker(root, seeds, target, worker_id, mode, recovery_prob):
    ep_dir = os.path.join(root, "episodes")
    failed = set()
    for p in os.listdir(root):
        if p.startswith("failed_w"):
            with open(os.path.join(root, p)) as f:
                failed |= {int(line.split()[0]) for line in f if line.strip()}
    env, kept_now, t0, resets = None, 0, time.time(), 0
    for seed in seeds:
        done = len([d for d in os.listdir(ep_dir) if d.startswith("seed_")])
        if done >= target:
            break
        final = os.path.join(ep_dir, f"seed_{seed:06d}")
        if os.path.exists(final) or seed in failed:
            continue
        if env is None or resets >= 40:
            if env is not None:
                env.close()
            env, resets = L.make_env(defect_count_probs=DEFECT_COUNT_PROBS), 0
        tmp = os.path.join(root, "tmp", f"seed_{seed:06d}")
        shutil.rmtree(tmp, ignore_errors=True)
        os.makedirs(tmp)
        t = time.time()
        kept, meta = record_episode(env, seed, tmp, mode, recovery_prob)
        resets += 1
        if kept:
            os.rename(tmp, final)
            kept_now += 1
        else:
            shutil.rmtree(tmp, ignore_errors=True)
            with open(os.path.join(root, f"failed_w{worker_id}.txt"), "a") as f:
                f.write(f"{seed} {'; '.join(meta['problems'])}\n")
        print(f"[w{worker_id}] seed {seed}: {'KEPT' if kept else 'skipped (' + ', '.join(meta['problems']) + ')'}"
              f"  {meta['steps']} steps, {len(meta['picks'])} picks ({meta['recovery_picks']} with recovery), "
              f"{time.time() - t:.0f}s | total kept {done + kept}/{target}", flush=True)
    if env is not None:
        env.close()
    print(f"[w{worker_id}] finished: {kept_now} kept in {(time.time() - t0) / 60:.0f} min", flush=True)


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--mode", choices=["line", "pick"], default="line")
    p.add_argument("--episodes", type=int, default=None, help="kept episodes wanted (default 702 line / 600 pick)")
    p.add_argument("--name", default=None, help="recordings/<name> (default line_v3 / pick_v3)")
    p.add_argument("--workers", type=int, default=1)
    p.add_argument("--seed-base", type=int, default=None)
    p.add_argument("--recovery-prob", type=float, default=RECOVERY_PROB)
    args = p.parse_args()
    episodes = args.episodes or (702 if args.mode == "line" else 600)
    root = os.path.join(REPO, "recordings", args.name or NAME[args.mode])
    os.makedirs(os.path.join(root, "episodes"), exist_ok=True)
    shutil.rmtree(os.path.join(root, "tmp"), ignore_errors=True)
    write_info(root, args.mode, args.recovery_prob)
    base = SEED_BASE[args.mode] if args.seed_base is None else args.seed_base
    seeds = range(base, base + 20 * episodes)
    if args.workers == 1:
        worker(root, seeds, episodes, 0, args.mode, args.recovery_prob)
        return
    import multiprocessing as mp
    ctx = mp.get_context("spawn")
    procs = [ctx.Process(target=worker, args=(root, seeds[k::args.workers], episodes, k, args.mode, args.recovery_prob))
             for k in range(args.workers)]
    for pr in procs:
        pr.start()
    for pr in procs:
        pr.join()
    n = len([d for d in os.listdir(os.path.join(root, "episodes")) if d.startswith("seed_")])
    print(f"done: {n} episodes in {root}")


if __name__ == "__main__":
    main()
