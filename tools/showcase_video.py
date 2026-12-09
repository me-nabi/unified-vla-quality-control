"""Showcase footage of the conveyor robot from many camera angles (for a LinkedIn-style edit).

1. record: run the trained model on chosen scenes and save the full simulator state at every step
   (plus belt / gripper / the model's defect call). Nothing is rendered, so this is the only step that needs
   the model; GPU noise can change a scene, so the recording is what gets rendered afterwards.
2. sheet:  contact sheets with every camera at a few key moments of a recording, to choose angles.
3. render: one mp4 per chosen camera, all in sync (same frames, 20 fps = real time), ready to cut together.

    .venv/bin/python tools/showcase_video.py record --seeds 300163 300070 300182 300048
    .venv/bin/python tools/showcase_video.py sheet  --scene recordings/showcase/scene_300163
    .venv/bin/python tools/showcase_video.py render --scene recordings/showcase/scene_300163 --cams hero_34 wrist
    .venv/bin/python tools/showcase_video.py render --scene recordings/showcase/scene_300163 --cams all
    .venv/bin/python tools/showcase_video.py layout --scene recordings/showcase/scene_300196            # options A..H
    .venv/bin/python tools/showcase_video.py layout --scene recordings/showcase/scene_300196 --options B --video
    .venv/bin/python tools/showcase_video.py list                      # the camera catalogue

Cameras are either the scene's own cameras (what the robot sees: square, as in the dataset) or "free"
cinematic cameras placed by this script (16:9), including two moving ones (follow the hand, orbit).
"""
import argparse
import json
import os
import subprocess
import sys

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, REPO)
os.environ.setdefault("MUJOCO_GL", "egl")

import numpy as np

from data_collection import line_v3 as L

OUT = os.path.join(REPO, "recordings", "showcase")
WIDE = (1280, 720)          # free cameras (16:9)
SQUARE = (720, 720)         # the robot's own cameras
FREE_CAM = "frontview"      # a world-fixed scene camera the model does not use: moved around to make the free cameras

# Scene layout (m, checked on an overhead render): belt along x (bottles come from +x) under the inspection
# gantry (x ~ 0 .. 0.9), pick area x ~ 0.04, robot base (-0.66, 0, 0.91), reject box beside it (-0.11, 0.13),
# exit belt bends at x ~ -0.4 and runs to the carton at y ~ -1.3; racks at x < -1, wall at y > 0.9, roof ~ 2.4.
# kind: free = fixed pos looking at target; track = fixed pos, aims at the robot hand every frame;
#       orbit = sweeps around the front of the work cell; scene = one of the simulator's cameras.
CAMS = {
    # --- wide / establishing ---------------------------------------------------------------------------------
    "line_overview":  dict(kind="free", pos=(0.80, -2.00, 2.00), target=(-0.25, -0.80, 0.78), fovy=40,
                           desc="whole line: inspection, robot, reject box, exit belt (= scene camera 'lineview')"),
    "hero_34":        dict(kind="free", pos=(0.95, -1.15, 1.60), target=(-0.18, 0.0, 1.00), fovy=42,
                           desc="3/4 front view of robot, pick area and reject box"),
    "wide_high":      dict(kind="free", pos=(1.60, -1.60, 2.40), target=(-0.15, -0.05, 0.92), fovy=38,
                           desc="high wide shot of the work cell"),
    "side_close":     dict(kind="free", pos=(0.15, 1.30, 1.62), target=(-0.25, 0.0, 1.08), fovy=47,
                           desc="side view from behind the reject box (= scene camera 'sideview')"),
    "over_shoulder":  dict(kind="free", pos=(-0.95, -0.40, 1.72), target=(0.25, 0.0, 0.95), fovy=50,
                           desc="behind the robot, looking up the belt at incoming bottles"),
    "upstream":       dict(kind="free", pos=(1.35, 0.30, 1.25), target=(0.0, 0.0, 0.98), fovy=42,
                           desc="from the start of the belt, bottles riding towards the robot"),
    "top_down":       dict(kind="free", pos=(-0.38, -0.30, 2.20), target=(-0.38, -0.30, 0.90), quat=(1, 0, 0, 0),
                           fovy=68, desc="straight down on robot, belt, reject box and exit bend (below the roof)"),
    # --- close-ups -------------------------------------------------------------------------------------------
    "pick_closeup":   dict(kind="free", pos=(0.38, -0.48, 1.10), target=(0.03, 0.0, 0.99), fovy=38,
                           desc="low close-up of the grasp at the pick area"),
    "low_hero":       dict(kind="free", pos=(0.45, -0.62, 0.96), target=(-0.35, 0.0, 1.22), fovy=55,
                           desc="low angle looking up at the arm (dramatic)"),
    "reject_box":     dict(kind="free", pos=(-0.12, 0.62, 1.32), target=(-0.11, 0.12, 0.95), fovy=46,
                           desc="close on the reject box: bottles being dropped in"),
    "pick_wide":      dict(kind="free", pos=(0.40, -0.52, 1.14), target=(0.20, 0.0, 0.98), fovy=34,
                           desc="close on the hand and the bottles arriving at the pick area"),
    "belt_level":     dict(kind="free", pos=(0.75, -0.16, 0.97), target=(-0.10, 0.02, 0.97), fovy=45,
                           desc="belt level, bottles passing the lens, robot behind"),
    # --- moving ----------------------------------------------------------------------------------------------
    "follow_hand":    dict(kind="track", pos=(0.60, -0.80, 1.40), fovy=30, offset=(0.0, 0.0, -0.05),
                           desc="fixed spot, turns to follow the robot hand (tracking shot)"),
    "orbit":          dict(kind="orbit", center=(-0.15, 0.0, 1.0), radius=1.35, height=1.55, period=40.0,
                           arc_deg=(-130.0, -35.0), fovy=42,
                           desc="slow sweep around the front of the work cell (there and back every 40 s)"),
    # --- what the robot sees (scene cameras, square) ---------------------------------------------------------
    "wrist":          dict(kind="scene", name="robot0_eye_in_hand", desc="robot wrist camera (model input)"),
    "agentview":      dict(kind="scene", name="agentview", desc="overhead view the model gets (model input)"),
    "pick_front":     dict(kind="scene", name="pick_front", desc="close-up camera at the pick area (model input)"),
    "pick_back":      dict(kind="scene", name="pick_back", desc="opposite close-up at the pick area (model input)"),
    "inspect_front":  dict(kind="scene", name="inspect_front", desc="inspection station camera, front"),
    "inspect_back":   dict(kind="scene", name="inspect_back", desc="inspection station camera, back"),
    "track_cam":      dict(kind="scene", name="track_cam", desc="overhead detector camera above the belt"),
}


# ----------------------------------------------------------------------------------------------------------
# record
# ----------------------------------------------------------------------------------------------------------
def record(args):
    import torch
    from vla_training import eval_joint as E
    device = "cuda" if torch.cuda.is_available() else "cpu"
    policy = E.JointPolicy(args.model, device)
    env = L.make_env(defect_count_probs=L.EVAL_DEFECT_PROBS, use_camera_obs=False, cameras=list(L.CAMERAS))
    run_args = argparse.Namespace(replan=args.replan, ensemble=False, gripper_commit=None, noise_seed=args.noise_seed,
                                  video_every=2)

    class Tap:
        """the policy, plus a log of its defect call at every re-plan"""
        def __init__(self, m):
            self.m, self.log = m, []

        def __call__(self, images, state):
            chunk, probs = self.m(images, state)
            flagged = self.m.flagged(probs)
            call = L.CLASSES[max(self.m.defect_idx, key=lambda k: probs[k])] if flagged else \
                ("none" if probs[0] >= probs[1] else "good")
            self.log.append(dict(step=len(states) - 1, call=call, flagged=bool(flagged),
                                 p=round(float(max(probs[k] for k in self.m.defect_idx)), 3)))
            return chunk, probs

        def __getattr__(self, k):
            return getattr(self.m, k)

    for seed in args.seeds:
        states, belt, grip, eef = [], [], [], []
        tap = Tap(policy)
        step_fn = env.step

        def logged_step(action, _step=step_fn):
            belt.append(bool(env.belt_active)); grip.append(float(action[6]))
            out = _step(action)
            states.append(env.sim.get_state().flatten().copy())
            eef.append(env.sim.data.site_xpos[env.sim.model.site_name2id("gripper0_grip_site")].copy())
            return out

        reset_fn = env.reset

        def logged_reset(_reset=reset_fn):
            out = _reset()
            states.clear(); eef.clear(); belt.clear(); grip.clear()
            states.append(env.sim.get_state().flatten().copy())
            eef.append(env.sim.data.site_xpos[env.sim.model.site_name2id("gripper0_grip_site")].copy())
            return out

        env.step, env.reset = logged_step, logged_reset
        try:
            res = E.run_model_scene(env, tap, seed, run_args)
        finally:
            env.step, env.reset = step_fn, reset_fn
        d = os.path.join(OUT, f"scene_{seed}")
        os.makedirs(d, exist_ok=True)
        check = env.sim.render(camera_name="agentview", width=256, height=256)[::-1]
        np.savez_compressed(os.path.join(d, "states.npz"), states=np.array(states), belt=np.array(belt),
                            grip=np.array(grip), eef=np.array(eef[:len(states)]), check_last=check)
        with open(os.path.join(d, "scene.json"), "w") as f:
            json.dump(dict(seed=seed, model=args.model, noise_seed=args.noise_seed, replan=args.replan,
                           result=res, calls=tap.log, frames=len(states), fps=L.FPS), f, indent=1)
        g = res["grasp_attempts"]
        print(f"seed {seed}: {'RIGHT' if res['success'] else 'failed (' + str(res['cause']) + ')'} | "
              f"defective {res['defective_rejected']}/{res['defective']} rejected, good rejected "
              f"{res['good_rejected']} | {len(g)} grasp attempts, {sum(not a.get('holding_after_1s', True) for a in g)}"
              f" missed | {len(states)} frames ({len(states) / L.FPS:.0f} s) -> {d}", flush=True)


# ----------------------------------------------------------------------------------------------------------
# replay + cameras
# ----------------------------------------------------------------------------------------------------------
class Replay:
    def __init__(self, scene_dir):
        self.dir = scene_dir
        self.meta = json.load(open(os.path.join(scene_dir, "scene.json")))
        z = np.load(os.path.join(scene_dir, "states.npz"))
        self.states, self.eef = z["states"], z["eef"]
        self.check_last = z["check_last"]
        self.env = L.make_env(defect_count_probs=L.EVAL_DEFECT_PROBS, use_camera_obs=False, cameras=list(L.CAMERAS))
        np.random.seed(self.meta["seed"])          # same scene (bottles, defects, looks) as the recording
        self.env.reset()
        self.sim = self.env.sim
        m = self.sim.model
        self.free_id = m.camera_name2id(FREE_CAM)
        assert m.cam_bodyid[self.free_id] == 0, "free camera must be fixed to the world"
        self.set(len(self.states) - 1)
        last = self.sim.render(camera_name="agentview", width=256, height=256)[::-1]
        diff = float(np.abs(last.astype(int) - self.check_last.astype(int)).mean())
        print(f"replay check (last frame vs recording): mean pixel difference {diff:.2f}", flush=True)
        if diff > 3:
            print("WARNING: the replayed scene does not look like the recording", flush=True)

    def set(self, i):
        self.sim.set_state_from_flattened(self.states[i])
        self.sim.forward()

    def frame(self, cam_key, i, size=None):
        """render one camera at frame i. size=(w, h) renders straight at that panel size: scene cameras keep
        their fov (= a crop of what the robot sees), free cameras get a fov that suits the panel shape."""
        from libero.libero.envs.problems.conveyor_belt_manipulation import _look_at_quat
        c = CAMS[cam_key]
        if c["kind"] == "scene":
            self.set(i)
            w, h = size or SQUARE
            return self.sim.render(camera_name=c["name"], width=w, height=h)[::-1]
        m = self.sim.model
        if c["kind"] == "free":
            pos, target = np.array(c["pos"]), np.array(c["target"])
        elif c["kind"] == "track":
            pos, target = np.array(c["pos"]), self.eef[i] + np.array(c["offset"])
        else:                                                           # orbit
            # sweep there and back over the open front arc (behind it are racks and the wall)
            a0, a1 = np.radians(c["arc_deg"])
            a = a0 + (a1 - a0) * 0.5 * (1 - np.cos(2 * np.pi * (i / L.FPS) / c["period"]))
            cx, cy, cz = c["center"]
            pos = np.array([cx + c["radius"] * np.cos(a), cy + c["radius"] * np.sin(a), c["height"]])
            target = np.array(c["center"])
        m.cam_pos[self.free_id] = pos
        m.cam_quat[self.free_id] = c["quat"] if "quat" in c else _look_at_quat(pos, target)
        w, h = size or WIDE
        m.cam_fovy[self.free_id] = panel_fovy(c["fovy"], w, h)
        self.set(i)                     # forward() after moving the camera: the renderer uses data.cam_xpos/xmat
        return self.sim.render(camera_name=FREE_CAM, width=w, height=h)[::-1]


REASONS = {   # model class -> (banner title, plain-words reason)
    "crack": ("CRACKED BOTTLE", "crack in the glass"),
    "chip": ("CHIPPED NECK", "chip on the bottle neck"),
    "missing_cap": ("MISSING CAP", "no cap on the bottle"),
    "tilted_cap": ("TILTED CAP", "cap not seated straight"),
    "low_fill": ("LOW FILL", "liquid below the fill line"),
    "particle": ("FOREIGN PARTICLE", "particle floating inside"),
    "dented": ("DENTED BOTTLE", "dent in the bottle body"),
}
LIFT_DZ = 0.04          # bottle this far above the belt = lifted


def bottle_track(rp):
    """per frame: height and in-reject-box flag of every bottle, from the replayed physics (cached)"""
    path = os.path.join(rp.dir, "bottle_track.npz")
    if os.path.exists(path):
        t = np.load(path)
        return t["z"], t["inbin"], [str(n) for n in t["names"]]
    env, names = rp.env, list(rp.env.inspection_bottles)
    n = len(rp.states)
    z, inbin = np.zeros((n, len(names))), np.zeros((n, len(names)), bool)
    for i in range(n):
        rp.set(i)
        _, pos, _ = L.bottle_state(env)
        z[i] = pos[:, 2]
        inbin[i] = [env._eval_predicate(["in", k, "reject_bin_1_contain_region"]) for k in names]
    np.savez(path, z=z, inbin=inbin, names=np.array(names))
    return z, inbin, names


def reject_events(rp):
    """one entry per defective bottle the robot went for: when the model flagged it (and as what), every grasp on
    the belt (missed or not: a miss = the bottle never left the belt before the next grasp), lift and box times.
    Grasps over the box (the gripper cycling after the drop) are not counted."""
    z, inbin, names = bottle_track(rp)
    meta = rp.meta
    calls = meta["calls"]
    belt_z = L.BELT_Z
    attempts = [a for a in meta["result"]["grasp_attempts"] if not inbin[a["step"], names.index(a["bottle"])]]
    order = sorted({a["bottle"] for a in attempts}, key=lambda b: min(a["step"] for a in attempts if a["bottle"] == b))
    events, prev_end = [], 0
    for b in order:
        j = names.index(b)
        mine = []
        for a in attempts:                  # closes < 1 s apart are the gripper command flickering, not new tries
            if a["bottle"] == b and (not mine or a["step"] - mine[-1] >= L.FPS):
                mine.append(a["step"])
        grasps = []
        for k, s0 in enumerate(mine):
            end = mine[k + 1] if k + 1 < len(mine) else s0 + 150
            grasps.append(dict(step=s0, missed=not bool((z[s0:end, j] - belt_z > LIFT_DZ).any())))
        binned = int(np.argmax(inbin[:, j])) if inbin[:, j].any() else None
        lifted_after = mine[-1]
        lift = next((i for i in range(lifted_after, len(z)) if z[i, j] - belt_z > LIFT_DZ), None)
        flagged = [c for c in calls if c["flagged"] and prev_end <= c["step"] <= mine[0]]
        if flagged:
            votes = {}
            for c in flagged:
                votes.setdefault(c["call"], []).append(c["p"])
            call = max(votes, key=lambda k: (len(votes[k]), np.mean(votes[k])))
            conf, start = float(np.mean(votes[call])), flagged[0]["step"]
        else:
            call, conf, start = meta["result"]["bottles"][j]["defect"] or "crack", None, max(prev_end, mine[0] - 40)
        events.append(dict(bottle=b, truth=meta["result"]["bottles"][j]["defect"], call=call, conf=conf,
                           detected=start, grasps=grasps, lift=lift, binned=binned))
        prev_end = binned if binned is not None else mine[-1] + 60
    return events


def good_passes(rp, events, linger=10):
    """good bottles judged at the pick area: runs of 'good' calls (the model re-plans every 10 steps), outside any
    rejection. p = the model's highest defect probability during the run."""
    busy = [(e["detected"], (e["binned"] or e["grasps"][-1]["step"] + 80) + 60) for e in events]
    runs, cur = [], None
    for c in rp.meta["calls"]:
        if c["call"] == "good" and not c["flagged"]:
            if cur and c["step"] - cur["last"] <= 12:
                cur["last"] = c["step"]; cur["p"] = max(cur["p"], c["p"])
            else:
                cur = dict(start=c["step"], last=c["step"], p=c["p"]); runs.append(cur)
    out = []
    for r in runs:
        r["end"] = r["last"] + linger
        if not any(a <= r["start"] < b or a <= r["end"] < b for a, b in busy):
            out.append(r)
    return out


def analyze_scene(rp):
    """what this scene shows (edge cases) and whether it is good enough to show (success, no stall)"""
    meta, res = rp.meta, rp.meta["result"]
    events = reject_events(rp)
    z, inbin, names = bottle_track(rp)
    z_eef, grip = rp.eef[:, 2], np.load(os.path.join(rp.dir, "states.npz"))["grip"]
    # stall: gripper closed down at the belt for > 4 s without the bottle leaving it
    closed_low = np.zeros(len(z_eef), bool)
    n = min(len(grip), len(z_eef) - 1)
    closed_low[1:n + 1] = (grip[:n] > 0) & (z_eef[1:n + 1] < 1.06) & (rp.eef[1:n + 1, 1] < 0.06)
    longest, run = 0, 0
    for i, c in enumerate(closed_low):
        lifted = any(z[i, names.index(e["bottle"])] - L.BELT_Z > LIFT_DZ for e in events)
        run = run + 1 if (c and not lifted) else 0
        longest = max(longest, run)
    stall_s = longest / L.FPS
    # drops: a defective bottle lifted, back down outside the box, then lifted again
    drops = 0
    for e in events:
        j = names.index(e["bottle"])
        up = (z[:, j] - L.BELT_Z > LIFT_DZ) & ~inbin[:, j]
        drops += max(0, int(np.sum(np.diff(up.astype(int)) == 1)) - 1)
    cases = []
    misses = sum(g["missed"] for e in events for g in e["grasps"])
    if misses:
        cases.append(f"missed grasp + retry (x{misses})")
    if drops:
        cases.append(f"dropped bottle + re-pick (x{drops})")
    if len(events) >= 2:
        gap = (events[1]["detected"] - (events[0]["binned"] or events[0]["detected"])) / L.FPS
        cases.append("two defects back to back" if gap < 4 else "two defects in one run")
    if any(e["truth"] in ("dented", "crack") for e in events):
        cases.append("subtle defect (" + ", ".join(sorted({e["truth"] for e in events
                                                            if e["truth"] in ("dented", "crack")})) + ")")
    if res["defective"] == 0:
        cases.append("all good bottles: nothing rejected")
    elif res["good"]:
        cases.append(f"{res['good']} good bottles let through")
    wrong = [e for e in events if e["call"] != e["truth"]]
    ok = bool(res["success"]) and stall_s <= 4 and not drops * 0 and res["good_rejected"] == 0
    return dict(seed=meta["seed"], ok=ok, success=bool(res["success"]), cause=res["cause"], stall_s=round(stall_s, 1),
                cases=cases, misses=misses, drops=drops, defects=[e["truth"] for e in events],
                calls=[e["call"] for e in events], wrong_calls=len(wrong), events=events,
                passes=good_passes(rp, events), seconds=round(len(rp.states) / L.FPS, 1))


def key_moments(meta, n_frames, events=None):
    """frames worth looking at: the first grasp attempt, a missed one + its retry, a drop into the box, the end"""
    moments = []
    if events:                                      # from the replayed physics (real misses only)
        g = [x for e in events for x in e["grasps"]]
        moments.append(("first grasp", g[0]["step"] + 6))
        missed = [x for x in g if x["missed"]]
        if missed:
            moments.append(("missed grasp", missed[0]["step"] + 25))
            later = [x for x in g if x["step"] > missed[0]["step"] and not x["missed"]]
            if later:
                moments.append(("retry: holding", later[0]["step"] + 40))
        if events[0]["binned"] is not None:
            moments.append(("into the reject box", events[0]["binned"] - 5))
        moments.append(("end", n_frames - 1))
        return [(name, min(max(0, st), n_frames - 1)) for name, st in moments]
    g = meta["result"]["grasp_attempts"]
    if g:
        moments.append(("first grasp", g[0]["step"] + 6))
        missed = [a for a in g if not a.get("holding_after_1s", True)]
        if missed:
            moments.append(("missed grasp", missed[0]["step"] + 14))
            later = [a for a in g if a["step"] > missed[0]["step"] and a.get("holding_after_1s")]
            if later:
                moments.append(("retry: holding", later[0]["step"] + 22))
        held = [a for a in g if a.get("holding_after_1s")]
        if held:
            moments.append(("into the reject box", held[0]["step"] + 55))
    moments.append(("end", n_frames - 1))
    return [(name, min(max(0, s), n_frames - 1)) for name, s in moments]


def sheet(args):
    from PIL import Image, ImageDraw, ImageFont
    rp = Replay(args.scene)
    moments = key_moments(rp.meta, len(rp.states), reject_events(rp))
    if args.moment is not None:
        moments = [moments[args.moment]]
    try:
        font = ImageFont.truetype("/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf", 22)
        small = ImageFont.truetype("/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf", 16)
    except OSError:
        font = small = ImageFont.load_default()
    groups = [("cinematic", [k for k, c in CAMS.items() if c["kind"] != "scene"]),
              ("robot_cameras", [k for k, c in CAMS.items() if c["kind"] == "scene"])]
    out_files = []
    for mname, step in moments:
        for gname, keys in groups:
            tw = 480
            tiles = []
            for n, k in enumerate(keys, 1):
                img = Image.fromarray(rp.frame(k, step))
                th = int(tw * img.height / img.width)
                img = img.resize((tw, th), Image.LANCZOS)
                tile = Image.new("RGB", (tw, th + 52), (20, 22, 26))
                tile.paste(img, (0, 52))
                d = ImageDraw.Draw(tile)
                d.text((8, 4), f"{n}. {k}", font=font, fill=(255, 210, 80))
                d.text((8, 30), CAMS[k]["desc"][:58], font=small, fill=(220, 220, 220))
                tiles.append(tile)
            cols = 4 if gname == "cinematic" else 4
            rows = (len(tiles) + cols - 1) // cols
            th = max(t.height for t in tiles)
            sheet_img = Image.new("RGB", (cols * tw + (cols + 1) * 8, rows * th + (rows + 1) * 8 + 50), (10, 10, 12))
            ImageDraw.Draw(sheet_img).text((12, 12), f"scene {rp.meta['seed']} | {gname.replace('_', ' ')} | "
                                                     f"{mname} (t = {step / L.FPS:.1f} s)", font=font, fill=(255, 255, 255))
            for i, t in enumerate(tiles):
                sheet_img.paste(t, (8 + (i % cols) * (tw + 8), 58 + (i // cols) * (th + 8)))
            path = os.path.join(args.scene, f"sheet_{gname}_{mname.replace(' ', '_').replace(':', '')}.jpg")
            sheet_img.save(path, quality=90)
            out_files.append(path)
            print("saved", path, flush=True)
    return out_files


def render(args):
    rp = Replay(args.scene)
    keys = list(CAMS) if args.cams == ["all"] else args.cams
    bad = [k for k in keys if k not in CAMS]
    if bad:
        raise SystemExit(f"unknown cameras {bad}; see: showcase_video.py list")
    d = os.path.join(args.scene, "cameras")
    os.makedirs(d, exist_ok=True)
    n = len(rp.states)
    for k in keys:
        w, h = SQUARE if CAMS[k]["kind"] == "scene" else WIDE
        path = os.path.join(d, f"{k}.mp4")
        ff = subprocess.Popen(["ffmpeg", "-y", "-loglevel", "error", "-f", "rawvideo", "-pix_fmt", "rgb24",
                               "-s", f"{w}x{h}", "-r", str(L.FPS * args.speed), "-i", "-", "-c:v", "libx264",
                               "-preset", "slow", "-crf", "18", "-pix_fmt", "yuv420p", path], stdin=subprocess.PIPE)
        for i in range(n):
            ff.stdin.write(np.ascontiguousarray(rp.frame(k, i)).tobytes())
        ff.stdin.close(); ff.wait()
        print(f"saved {path} ({w}x{h}, {n / (L.FPS * args.speed):.1f} s)", flush=True)


def panel_fovy(fovy, w, h):
    """vertical fov for a free camera rendered at w x h: the 16:9 framing keeps its fov; a narrower panel keeps
    ~75 % of the 16:9 horizontal view (so a tall tile still shows the action, not a sliver of it)"""
    if w / h >= WIDE[0] / WIDE[1] - 1e-3:
        return fovy
    hfov = 2 * np.arctan(np.tan(np.radians(fovy) / 2) * WIDE[0] / WIDE[1])
    keep = np.interp(w / h, [0.6, WIDE[0] / WIDE[1]], [0.72, 1.0])
    return float(min(88.0, np.degrees(2 * np.arctan(np.tan(hfov * keep / 2) * h / w))))


TITLES = {"agentview": "AGENT VIEW", "wrist": "WRIST CAM", "pick_front": "PICK CAM FRONT", "pick_back": "PICK CAM BACK",
          "inspect_front": "INSPECTION CAM", "inspect_back": "INSPECTION CAM (BACK)", "track_cam": "BELT TRACKER",
          "pick_closeup": "GRASP CLOSE-UP", "pick_wide": "PICK AREA", "reject_box": "REJECT BOX",
          "line_overview": "THE LINE", "hero_34": "WORK CELL", "wide_high": "WORK CELL (HIGH)", "side_close": "SIDE VIEW",
          "over_shoulder": "ROBOT'S SHOULDER", "upstream": "INCOMING BOTTLES", "top_down": "TOP DOWN",
          "low_hero": "LOW ANGLE", "belt_level": "BELT LEVEL", "follow_hand": "FOLLOW THE HAND", "orbit": "ORBIT"}

# agent view on top, wrist cam inset top right, three cameras below (the row is what changes per option)
LAYOUT_OPTIONS = {
    "A_grasp_story":      (["pick_closeup", "pick_front", "reject_box"],   "grasp close-up, the model's pick cam, the result"),
    "B_context":          (["line_overview", "pick_closeup", "reject_box"], "whole line, the grasp, the result"),
    "C_process_flow":     (["inspect_front", "pick_wide", "reject_box"],   "inspected -> picked -> rejected"),
    "D_robot_sensors":    (["pick_front", "pick_back", "track_cam"],       "everything the robot sees"),
    "E_cinematic":        (["hero_34", "low_hero", "follow_hand"],         "film-style angles on the arm"),
    "F_motion":           (["orbit", "follow_hand", "pick_closeup"],       "moving cameras + the grasp"),
    "G_bottle_journey":   (["upstream", "belt_level", "reject_box"],       "bottles arriving, passing, binned"),
    "H_around_the_arm":   (["side_close", "over_shoulder", "low_hero"],    "the arm from three sides"),
}


class Layout:
    """agent view (main) full width on top, an inset (wrist) in its top-right corner, N cameras in a row below.
    Every panel is rendered straight from the simulator at its own size, labels are baked in once."""
    def __init__(self, W, H, main, inset, below, gap=6, main_frac=0.6, inset_frac=0.30, labels=True):
        from PIL import Image, ImageDraw, ImageFont
        W, H = W // 2 * 2, H // 2 * 2
        self.W, self.H, self.main, self.inset, self.below = W, H, main, inset, below
        mh = int(H * main_frac) // 2 * 2
        n = len(below)
        bw = (W - (n + 1) * gap) // n // 2 * 2
        bh = (H - mh - 2 * gap) // 2 * 2
        self.panels = [(main, 0, 0, W, mh)]
        self.panels += [(k, gap + j * (bw + gap), mh + gap, bw, bh) for j, k in enumerate(below)]
        if inset:
            s = int(W * inset_frac) // 2 * 2
            self.inset_box = (W - s - 18, 18, s, s)
        self.bg = np.full((H, W, 3), (11, 12, 15), np.uint8)
        # label overlay (RGBA), blended onto every frame
        ov = Image.new("RGBA", (W, H), (0, 0, 0, 0))
        d = ImageDraw.Draw(ov)
        fs = max(16, W // 46)
        try:
            font = ImageFont.truetype("/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf", fs)
        except OSError:
            font = ImageFont.load_default()

        def tag(text, x, y):
            l, t, r, b = d.textbbox((x + 10, y + 8), text, font=font)
            d.rectangle((l - 8, t - 6, r + 8, b + 6), fill=(0, 0, 0, 150))
            d.text((x + 10, y + 8), text, font=font, fill=(255, 255, 255, 255))
        if labels:
            for k, x, y, w, h in self.panels:
                tag(TITLES.get(k, k.upper()), x + 6, y + 6)
        if inset:
            x, y, s, _ = self.inset_box
            d.rectangle((x - 4, y - 4, x + s + 3, y + s + 3), outline=(255, 200, 60, 255), width=4)
            if labels:
                tag(TITLES.get(inset, inset.upper()), x, y + s - fs - 34)
        a = np.asarray(ov).astype(np.float32)
        self.ov_rgb, self.ov_a = a[..., :3], a[..., 3:] / 255.0

    def frame(self, rp, i, banner=None):
        img = self.bg.copy()
        for k, x, y, w, h in self.panels:
            img[y:y + h, x:x + w] = rp.frame(k, i, (w, h))
        if self.inset:
            x, y, s, _ = self.inset_box
            img[y:y + s, x:x + s] = rp.frame(self.inset, i, (s, s))
        img = (img * (1 - self.ov_a) + self.ov_rgb * self.ov_a).astype(np.uint8)
        if banner is not None:
            banner.draw(img, i)
        return img


class RejectBanner:
    """on-screen reason for every rejection, along the bottom of the main panel:
    DEFECT DETECTED -> GRASPING (attempt n) / GRASP MISSED - RETRYING -> REJECTING -> REJECTED (held 3 s)"""
    RED, AMBER, GREEN, WHITE, BLUE = (230, 60, 55), (255, 185, 50), (70, 205, 110), (245, 245, 245), (80, 170, 255)

    def __init__(self, rp, W, y_bottom, hold_s=3.0):
        from PIL import ImageFont
        self.events = reject_events(rp)
        self.W, self.yb = W, y_bottom
        self.hold = int(hold_s * L.FPS)
        f = "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf"
        fr = "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf"
        self.f_big, self.f_mid, self.f_small = (ImageFont.truetype(f, max(18, W // 30)),
                                                ImageFont.truetype(fr, max(14, W // 48)),
                                                ImageFont.truetype(f, max(14, W // 52)))
        self.cache = {}
        self.passes = good_passes(rp, self.events)
        for e in self.events:
            print(f"  {e['bottle']}: model says {e['call']} (p {e['conf']}), true defect {e['truth']}, "
                  f"belt grasps {[('miss' if g['missed'] else 'ok', g['step']) for g in e['grasps']]}, "
                  f"lifted {e['lift']}, in box {e['binned']}", flush=True)

    def state(self, i):
        done = sum(1 for e in self.events if e["binned"] is not None and e["binned"] <= i)
        for e in self.events:
            end = (e["binned"] + self.hold) if e["binned"] is not None else e["grasps"][-1]["step"] + 80
            if not (e["detected"] <= i < end):
                continue
            title, why = REASONS.get(e["call"], (e["call"].upper(), ""))
            sub = why + (f"  ·  model confidence {e['conf'] * 100:.0f}%" if e["conf"] else "")
            gs = [g for g in e["grasps"] if g["step"] <= i]
            if e["binned"] is not None and i >= e["binned"]:
                return ("REJECTED", title, sub, "IN THE REJECT BOX ✓", self.GREEN, done)
            if e["lift"] is not None and i >= e["lift"] and (not gs or not gs[-1]["missed"]):
                return ("REJECT", title, sub, "MOVING TO REJECT BOX", self.WHITE, done)
            if gs:
                g = gs[-1]
                n = len(gs)
                if g["missed"] and i >= g["step"] + 20:
                    return ("REJECT", title, sub, f"GRASP {n} MISSED · RETRYING", self.AMBER, done)
                return ("REJECT", title, sub, f"GRASP ATTEMPT {n}" if n > 1 else "PICKING IT UP", self.WHITE, done)
            return ("DEFECT DETECTED", title, sub, "STOPPING THE BELT", self.WHITE, done)
        for g in self.passes:
            if g["start"] <= i < g["end"]:
                return ("PASSED", "GOOD BOTTLE", f"no defect found  ·  defect probability {g['p'] * 100:.0f}%",
                        "LET THROUGH ✓", self.BLUE, done)
        return None

    def _render(self, st):
        from PIL import Image, ImageDraw
        kind, title, sub, status, scol, _ = st
        W = self.W
        h = 12 + self.f_big.size + 8 + max(self.f_mid.size, self.f_small.size + 16) + 16
        im = Image.new("RGBA", (W - 28, h), (0, 0, 0, 0))
        d = ImageDraw.Draw(im)
        accent = {"REJECTED": self.GREEN, "PASSED": self.BLUE}.get(kind, self.RED)
        d.rounded_rectangle((0, 0, W - 29, h - 1), radius=14, fill=(12, 12, 16, 205))
        d.rounded_rectangle((0, 0, 12, h - 1), radius=6, fill=accent + (255,))
        x = 30
        head = {"REJECTED": "REJECTED: ", "PASSED": "PASSED INSPECTION: "}.get(kind, "DEFECT DETECTED: ") + title
        d.text((x, 12), head, font=self.f_big, fill=accent + (255,))
        d.text((x, 12 + self.f_big.size + 8), ("Result: " if kind == "PASSED" else "Reason: ") + sub, font=self.f_mid, fill=(235, 235, 235, 255))
        tw = d.textlength(status, font=self.f_small)
        bx0, by0 = W - 28 - tw - 46, 12 + self.f_big.size + 2       # status tag: right end of the reason line
        d.rounded_rectangle((bx0, by0, bx0 + tw + 26, by0 + self.f_small.size + 16), radius=8,
                            fill=scol + (40,), outline=scol + (255,), width=2)
        d.text((bx0 + 13, by0 + 7), status, font=self.f_small, fill=scol + (255,))
        return np.asarray(im).astype(np.float32)

    def draw(self, img, i):
        st = self.state(i)
        if st is None:
            return
        key = st[:5]
        if key not in self.cache:
            self.cache[key] = self._render(st)
        b = self.cache[key]
        h, w = b.shape[:2]
        y0, x0 = self.yb - h - 14, 14
        a = b[..., 3:] / 255.0
        reg = img[y0:y0 + h, x0:x0 + w].astype(np.float32)
        img[y0:y0 + h, x0:x0 + w] = (reg * (1 - a) + b[..., :3] * a).astype(np.uint8)


def layout(args):
    """agent view + wrist inset + 3 cameras below, for every option (or the ones given): stills or videos"""
    from PIL import Image, ImageDraw, ImageFont
    W, H = (int(v) for v in args.size.split("x"))
    if args.below:
        opts = {"custom_" + "_".join(args.below): (args.below, "custom")}
    else:
        opts = {k: v for k, v in LAYOUT_OPTIONS.items() if not args.options or k.split("_")[0] in args.options
                or k in args.options}
    for k, (below, _) in opts.items():
        bad = [c for c in [args.main, args.inset] + below if c and c not in CAMS]
        if bad:
            raise SystemExit(f"unknown cameras {bad}; see: showcase_video.py list")
    rp = Replay(args.scene)
    d = os.path.join(args.scene, "layouts")
    os.makedirs(d, exist_ok=True)
    inset = None if args.inset == "none" else args.inset
    lays = {k: Layout(W, H, args.main, inset, below, labels=args.labels) for k, (below, _) in opts.items()}
    lay0 = next(iter(lays.values()))
    banner = RejectBanner(rp, lay0.W, lay0.panels[0][4]) if args.reasons else None
    sfx = "_reasons" if banner else ""
    if args.video:
        n = len(rp.states)
        for k, lay in lays.items():
            path = os.path.join(d, f"{k}{sfx}_{W}x{H}.mp4")
            ff = subprocess.Popen(["ffmpeg", "-y", "-loglevel", "error", "-f", "rawvideo", "-pix_fmt", "rgb24",
                                   "-s", f"{lay.W}x{lay.H}", "-r", str(L.FPS * args.speed), "-i", "-", "-c:v",
                                   "libx264", "-preset", "slow", "-crf", "18", "-pix_fmt", "yuv420p", path],
                                  stdin=subprocess.PIPE)
            for i in range(n):
                ff.stdin.write(np.ascontiguousarray(lay.frame(rp, i, banner)).tobytes())
            ff.stdin.close(); ff.wait()
            print(f"saved {path} ({n / (L.FPS * args.speed):.1f} s)", flush=True)
        return
    # stills: one image per option at a key moment + an overview with all options side by side
    moments = key_moments(rp.meta, len(rp.states), reject_events(rp))
    mname, step = moments[min(args.moment, len(moments) - 1)]
    if args.at is not None:
        mname, step = f"t{args.at:g}s", min(int(args.at * L.FPS), len(rp.states) - 1)
    try:
        font = ImageFont.truetype("/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf", 30)
        small = ImageFont.truetype("/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf", 22)
    except OSError:
        font = small = ImageFont.load_default()
    thumbs = []
    for k, lay in lays.items():
        im = Image.fromarray(lay.frame(rp, step, banner))
        tag = mname.replace(" ", "_").replace(":", "")
        path = os.path.join(d, f"{k}{sfx}_{tag}.jpg")
        im.save(path, quality=92)
        print("saved", path, flush=True)
        tw = 540
        t = im.resize((tw, int(tw * im.height / im.width)), Image.LANCZOS)
        card = Image.new("RGB", (tw, t.height + 86), (20, 22, 26))
        card.paste(t, (0, 86))
        dr = ImageDraw.Draw(card)
        dr.text((10, 8), k.replace("_", " ", 1).replace("_", " "), font=font, fill=(255, 210, 80))
        dr.text((10, 48), opts[k][1] if opts[k][1] != "custom" else " + ".join(opts[k][0]), font=small,
                fill=(225, 225, 225))
        thumbs.append(card)
    if len(thumbs) > 1:
        cols = min(4, len(thumbs))
        rows = (len(thumbs) + cols - 1) // cols
        cw, ch = thumbs[0].size
        ov = Image.new("RGB", (cols * cw + (cols + 1) * 12, rows * ch + (rows + 1) * 12 + 60), (8, 8, 10))
        ImageDraw.Draw(ov).text((14, 14), f"scene {rp.meta['seed']} | layout options | {mname} "
                                          f"(t = {step / L.FPS:.1f} s)", font=font, fill=(255, 255, 255))
        for j, t in enumerate(thumbs):
            ov.paste(t, (12 + (j % cols) * (cw + 12), 72 + (j // cols) * (ch + 12)))
        path = os.path.join(d, f"overview_{mname.replace(' ', '_').replace(':', '')}.jpg")
        ov.save(path, quality=90)
        print("saved", path, flush=True)


def clips(args):
    """render every good scene (success, no stall) as layout A with reasons into one folder + an index for editing"""
    import glob
    scenes = [os.path.join(OUT, f"scene_{x}") for x in args.seeds] if args.seeds else \
        sorted(glob.glob(os.path.join(OUT, "scene_*")))
    out = os.path.join(OUT, "clips")
    os.makedirs(out, exist_ok=True)
    W, H = (int(v) for v in args.size.split("x"))
    below, _ = LAYOUT_OPTIONS[args.option]
    index_path = os.path.join(out, "index.json")
    index = json.load(open(index_path)) if os.path.exists(index_path) else {}
    rank = ["missed grasp", "dropped", "back to back", "subtle", "two defects in one", "all good"]
    for d in scenes:
        if not os.path.exists(os.path.join(d, "states.npz")):
            continue
        rp = Replay(d)
        a = analyze_scene(rp)
        sec = lambda f: None if f is None else round(f / L.FPS, 1)
        tl = []
        for e in a["events"]:
            tl.append(f"{sec(e['detected'])}s {e['call']} detected (p {e['conf']:.2f})" if e["conf"] else
                      f"{sec(e['detected'])}s {e['call']} detected")
            for k, g in enumerate(e["grasps"], 1):
                tl.append(f"{sec(g['step'])}s grasp {k}{' MISSED' if g['missed'] else ''}")
            if e["binned"] is not None:
                tl.append(f"{sec(e['binned'])}s in reject box")
        tl += [f"{sec(g['start'])}s good bottle passed" for g in a["passes"]]
        tl.sort(key=lambda t: float(t.split("s ")[0]))
        if not a["ok"]:
            why = a["cause"] if not a["success"] else f"stall {a['stall_s']} s"
            print(f"skip {a['seed']}: {why}", flush=True)
            index[str(a["seed"])] = dict(file=None, skipped=why, cases=a["cases"])
            continue
        main_case = next((r for r in rank if any(r in c for c in a["cases"])), "single defect")
        tag = {"missed grasp": "retry", "dropped": "drop_recovery", "back to back": "back_to_back",
               "subtle": "subtle_defect", "two defects in one": "two_defects", "all good": "all_good",
               "single defect": "single_defect"}[main_case]
        what = "_".join(a["defects"]) if a["defects"] else "no_defects"
        name = f"{tag}__{what}__{a['seed']}.mp4"
        path = os.path.join(out, name)
        if not os.path.exists(path) or args.force:
            lay = Layout(W, H, "agentview", "wrist", below)
            banner = RejectBanner(rp, lay.W, lay.panels[0][4])
            ff = subprocess.Popen(["ffmpeg", "-y", "-loglevel", "error", "-f", "rawvideo", "-pix_fmt", "rgb24",
                                   "-s", f"{lay.W}x{lay.H}", "-r", str(L.FPS), "-i", "-", "-c:v", "libx264",
                                   "-preset", "slow", "-crf", "18", "-pix_fmt", "yuv420p", path], stdin=subprocess.PIPE)
            for i in range(len(rp.states)):
                ff.stdin.write(np.ascontiguousarray(lay.frame(rp, i, banner)).tobytes())
            ff.stdin.close(); ff.wait()
        print(f"clip {name} ({a['seconds']} s): {'; '.join(a['cases'])}", flush=True)
        index[str(a["seed"])] = dict(file=name, seconds=a["seconds"], cases=a["cases"], defects=a["defects"],
                                     model_calls=a["calls"], timeline=tl)
        json.dump(index, open(index_path, "w"), indent=1)
        rp.env.close()
    json.dump(index, open(index_path, "w"), indent=1)
    # human-readable index
    rows = sorted(((s, v) for s, v in index.items() if v.get("file")),
                  key=lambda kv: (next((k for k, r in enumerate(rank) if any(r in c for c in kv[1]["cases"])), 99), kv[0]))
    with open(os.path.join(out, "INDEX.md"), "w") as f:
        f.write("# Showcase clips (agent view + wrist cam + grasp close-up / pick cam / reject box)\n\n"
                "All clips: 1080x1350, 20 fps, real time, every bottle decision explained on screen.\n\n")
        for s_, v in rows:
            f.write(f"## {v['file']}\n- {v['seconds']} s, seed {s_}\n- edge cases: {'; '.join(v['cases'])}\n"
                    f"- defects: {', '.join(v['defects']) or 'none'} (model said: {', '.join(v['model_calls']) or '-'})\n"
                    f"- timeline: " + " | ".join(v["timeline"]) + "\n\n")
        skipped = [(s_, v) for s_, v in index.items() if not v.get("file")]
        if skipped:
            f.write("## not used\n" + "".join(f"- seed {s_}: {v['skipped']}\n" for s_, v in skipped))
    print("index:", os.path.join(out, "INDEX.md"), flush=True)


def list_cams(_args):
    for i, (k, c) in enumerate(CAMS.items(), 1):
        if c["kind"] == "scene":
            where = f"scene camera '{c['name']}', {SQUARE[0]}x{SQUARE[1]}"
        elif c["kind"] == "orbit":
            where = f"orbit r={c['radius']} m at h={c['height']} m around {c['center']}, fov {c['fovy']}"
        elif c["kind"] == "track":
            where = f"at {c['pos']}, follows the hand, fov {c['fovy']}"
        else:
            where = f"at {c['pos']} -> {c['target']}, fov {c['fovy']}"
        print(f"{i:2d}. {k:15s} {c['desc']}\n      {where}")


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = p.add_subparsers(dest="cmd", required=True)
    r = sub.add_parser("record")
    r.add_argument("--seeds", type=int, nargs="+", required=True)
    r.add_argument("--model", default=os.path.join(REPO, "training_output", "hub_v4", "final"))
    r.add_argument("--replan", type=int, default=10)
    r.add_argument("--noise-seed", type=int, default=0)
    s = sub.add_parser("sheet")
    s.add_argument("--scene", required=True)
    s.add_argument("--moment", type=int, default=None, help="only this key moment (index)")
    v = sub.add_parser("render")
    v.add_argument("--scene", required=True)
    v.add_argument("--cams", nargs="+", default=["all"])
    v.add_argument("--speed", type=float, default=1.0, help="playback speed (0.5 = slow motion)")
    c = sub.add_parser("layout", help="agent view on top + wrist inset + 3 cameras below (LinkedIn 4:5)")
    c.add_argument("--scene", required=True)
    c.add_argument("--options", nargs="+", default=None, help="option letters/names (default: all A..H)")
    c.add_argument("--below", nargs="+", default=None, help="your own bottom row instead of the options")
    c.add_argument("--main", default="agentview")
    c.add_argument("--inset", default="wrist", help="camera in the top-right corner, or 'none'")
    c.add_argument("--size", default="1080x1350", help="1080x1350 (4:5 feed), 1080x1080, 1920x1080 ...")
    c.add_argument("--moment", type=int, default=1, help="stills: key moment index (1 = the missed grasp)")
    c.add_argument("--video", action="store_true", help="render the full videos instead of stills")
    c.add_argument("--speed", type=float, default=1.0)
    c.add_argument("--no-labels", dest="labels", action="store_false")
    c.add_argument("--reasons", action="store_true", help="show why each bottle is rejected (+ grasp / retry status)")
    c.add_argument("--at", type=float, default=None, help="stills: at this time (s) instead of a key moment")
    k = sub.add_parser("clips", help="render every good recorded scene (layout A + reasons) into showcase/clips")
    k.add_argument("--seeds", type=int, nargs="+", default=None, help="default: every recorded scene")
    k.add_argument("--option", default="A_grasp_story")
    k.add_argument("--size", default="1080x1350")
    k.add_argument("--force", action="store_true", help="re-render clips that exist")
    sub.add_parser("list")
    a = p.parse_args()
    dict(record=record, sheet=sheet, render=render, layout=layout, clips=clips, list=list_cams)[a.cmd](a)


if __name__ == "__main__":
    main()
