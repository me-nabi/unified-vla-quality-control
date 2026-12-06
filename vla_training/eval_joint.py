"""Live test of the joint SmolVLA: it runs the whole inspection line alone in the simulator.

    python -m vla_training.eval_joint --model training_output/joint_v3/final                 # 50 scenes, re-plan every 10
    python -m vla_training.eval_joint --model training_output/joint_v3/final --replan 5 --ensemble
    python -m vla_training.eval_joint --model training_output/joint_v3/final --gripper-commit 0.3 -0.5
    python -m vla_training.eval_joint --teacher --out training_output/joint_v3/eval_teacher  # the scripted teacher, same scenes
    python -m vla_training.eval_joint --model ... --scenes 5 --video 2                       # quick look, 2 videos

Rebuilt on 2026-12-01 after the original was lost (it produced training_output/joint/eval_replan10
and eval_teacher, the numbers in the "One-Model Inspection Line" report).

Per scene (seeds 300000-300049 by default, never used for recording): five random bottles,
0-2 defective (the same 50 scenes as the first live test), the line starts with the belt running. Every
--replan steps the four cameras are rendered, SmolVLA gets them with the robot state and the
instruction, and returns 50 actions (7 arm + belt) plus, from the defect head, what it sees at
the pick area. The first --replan actions are executed. Arm: OSC_POSE deltas; gripper: sign
(or --gripper-commit); belt: runs while action[7] > 0.5.

Scored like the report:
  * scene right: every defective bottle in the reject box and no good one (env success)
  * defective / good bottles rejected
  * detection, per model call, against the true bottle at the pick area: defect frames
    flagged, good frames flagged, defect type right
  * every failed scene gets one cause: nostop (the belt never stopped for a defect),
    grasp (time ran out with the defect still at the pick area: could not grasp),
    pass (the belt restarted and the defect rode past without being lifted),
    drop (lifted, but not in the box at the end), good (a good bottle in the box)
  * every grasp attempt (gripper command opens -> closes): where the hand was relative to the
    nearest bottle and whether the fingers were holding something 1 s later

Writes <out>/results.json (summary + every scene) and, with --video n, the first n scenes as mp4.
Needs the full environment (tools/setup_line_env.sh): lerobot 0.6.1 + the simulator.
"""
import argparse
import json
import os
import sys
import tempfile
import time

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, REPO)
os.environ.setdefault("MUJOCO_GL", "egl")

import numpy as np

from data_collection import line_v3 as L

SEED_BASE = 300_000
MAX_STEPS = 1500
SETTLE_STEPS = 30
HOLDING = 0.006                       # finger opening (m) above which the fingers hold something (scripted_pick)
LIFTED_DZ = 0.05                      # a bottle whose base rose this far above the belt was lifted
CAUSES = ("nostop", "grasp", "pass", "drop", "good")


# ----------------------------------------------------------------------------------------------
# the model
# ----------------------------------------------------------------------------------------------
class JointPolicy:
    def __init__(self, model_dir, device):
        import torch
        from lerobot.configs.policies import PreTrainedConfig
        from lerobot.policies.smolvla.modeling_smolvla import SmolVLAPolicy
        from vla_training.train_joint import CLASSES, DEFECT_IDX, PICK_CAMERAS, DefectHead, TokenTap, VisionLoRA

        self.torch, self.device = torch, device
        pm = os.path.join(model_dir, "pretrained_model")
        cfg = PreTrainedConfig.from_pretrained(pm)
        cfg.device = device
        self.policy = SmolVLAPolicy.from_pretrained(pm, config=cfg).to(device).eval()
        self.pre, self.post = self._processors(cfg, pm, device)
        self.lora = VisionLoRA.attach(self.policy, model_dir, device)
        vlm = self.policy.model.vlm_with_expert.get_vlm_model()
        ck = torch.load(os.path.join(model_dir, "defect_head.pt"), map_location="cpu", weights_only=False)
        if tuple(ck["classes"]) != CLASSES:
            raise SystemExit(f"defect head classes {ck['classes']} != {CLASSES}")
        self.head = DefectHead(vlm.connector.modality_projection.proj.out_features)
        self.head.load_state_dict(ck["state_dict"])
        self.head.to(device).eval()
        self.threshold = float(ck.get("threshold", ck.get("eye_threshold", 0.5)))
        self.tap = TokenTap(vlm.connector, detach=False)
        order = list(self.policy.config.image_features)
        self.cameras = [k.split(".")[-1] for k in order]
        self.pick_idx = [order.index(f"observation.images.{c}") for c in PICK_CAMERAS]
        self.state_dim = self.policy.config.input_features["observation.state"].shape[0]
        self.defect_idx = DEFECT_IDX
        missing = [c for c in self.cameras if c not in L.CAMERAS]
        if missing:
            raise SystemExit(f"the model wants cameras {missing} that the line does not have")
        print(f"model {model_dir}: cameras {self.cameras}, state {self.state_dim}, "
              f"LoRA {'yes' if self.lora else 'no'}, defect threshold {self.threshold:.3f}", flush=True)

    @staticmethod
    def _processors(cfg, pm, device):
        from lerobot.policies.factory import make_pre_post_processors
        try:
            return make_pre_post_processors(cfg, pretrained_path=pm,
                                            preprocessor_overrides={"device_processor": {"device": device}})
        except TypeError:
            return make_pre_post_processors(cfg, pretrained_path=pm)

    def __call__(self, images, state):
        """images: camera -> uint8 HxWx3 (upright, dataset size); state (12,).
        Returns (chunk (50, 8) in real units, class probabilities (9,))."""
        torch = self.torch
        if len(state) != self.state_dim:
            raise SystemExit(f"model expects a state of {self.state_dim}, the line gives {len(state)}")
        batch = {f"observation.images.{c}": torch.from_numpy(images[c]).permute(2, 0, 1)[None].float() / 255.0
                 for c in self.cameras}
        batch["observation.state"] = torch.from_numpy(np.asarray(state, np.float32))[None]
        batch["task"] = [L.INSTRUCTION]
        with torch.no_grad():
            b = self.pre(batch)
            self.tap.clear()
            with torch.autocast("cuda", dtype=torch.bfloat16, enabled=self.device == "cuda"):
                chunk = self.policy.predict_action_chunk(b)
                tokens = self.tap.tokens
                logits = self.head(tokens[self.pick_idx[0]], tokens[self.pick_idx[1]])
            self.tap.clear()
            chunk = self.post(chunk)
        chunk = chunk.float().cpu().numpy()[0]
        probs = torch.softmax(logits.float(), -1).cpu().numpy()[0]
        return chunk, probs

    def flagged(self, probs):
        return float(probs[self.defect_idx].sum()) >= self.threshold


class Gripper:
    """Gripper command from the model's number: the sign (as trained), or with commit=(close, open)
    hysteresis: close only above `close`, open only below `open`, otherwise keep the last command."""

    def __init__(self, commit=None):
        self.commit, self.cmd = commit, -1.0

    def __call__(self, g):
        if self.commit is None:
            self.cmd = 1.0 if g > 0 else -1.0
        elif g > self.commit[0]:
            self.cmd = 1.0
        elif g < self.commit[1]:
            self.cmd = -1.0
        return self.cmd


class Planner:
    """Which action to execute at each step: the queue of the last chunk's first `replan` actions,
    or (ensemble) the weighted average of every chunk that covers this step, the oldest weighted
    1, the next exp(-k), exp(-2k), ... (temporal ensembling as in ACT)."""

    def __init__(self, replan, ensemble, k=0.1):
        self.replan, self.ensemble, self.k = replan, ensemble, k
        self.chunks = []                  # (start step, chunk)

    def need(self, step):
        return not self.chunks or step - self.chunks[-1][0] >= self.replan

    def add(self, step, chunk):
        self.chunks.append((step, chunk))
        self.chunks = [(s, c) for s, c in self.chunks if step - s < len(c)]

    def action(self, step):
        if not self.ensemble:
            s, c = self.chunks[-1]
            return c[step - s]
        acts = np.asarray([c[step - s] for s, c in self.chunks if 0 <= step - s < len(c)])   # oldest first
        w = np.exp(-self.k * np.arange(len(acts)))
        return (acts * w[:, None]).sum(0) / w.sum()


# ----------------------------------------------------------------------------------------------
# one scene
# ----------------------------------------------------------------------------------------------
class SceneTracker:
    """What happened to every bottle, for scoring."""

    def __init__(self, env):
        self.names = env.inspection_bottles
        self.defects = [env.bottle_defects[n] for n in self.names]
        self.max_z = np.full(len(self.names), -np.inf)
        self.stopped_near = np.zeros(len(self.names), bool)
        self.belt_stops = 0
        self.grasps = []
        self._belt, self._grip = True, -1.0
        self._pending = []

    def update(self, env, obs, step, belt_on, grip_cmd):
        _, pos, _ = L.bottle_state(env)
        self.max_z = np.maximum(self.max_z, pos[:, 2])
        if self._belt and not belt_on:
            self.belt_stops += 1
        if not belt_on:
            near = (pos[:, 0] > L.STOP_X_MIN - 0.03) & (pos[:, 0] < L.PICK_WINDOW[1] + 0.02) & (np.abs(pos[:, 2] - L.BELT_Z) < 0.05)
            self.stopped_near |= near
        eef = obs["robot0_eef_pos"]
        if self._grip < 0 < grip_cmd:                       # an attempt starts
            d = np.linalg.norm(pos[:, :2] - eef[:2], axis=1)
            i = int(np.argmin(d))
            self.grasps.append(dict(step=step, bottle=self.names[i], defect=self.defects[i],
                                    hand_minus_bottle=[round(float(v), 4) for v in (eef - pos[i])],
                                    xy_error=round(float(d[i]), 4)))
            self._pending.append((step + L.FPS, len(self.grasps) - 1))
        for due, k in list(self._pending):
            if step >= due:
                q = obs["robot0_gripper_qpos"]
                self.grasps[k]["holding_after_1s"] = bool(abs(q[0]) + abs(q[1]) > HOLDING and grip_cmd > 0)
                self._pending.remove((due, k))
        self._belt, self._grip = belt_on, grip_cmd

    def score(self, env, timed_out):
        _, pos, _ = L.bottle_state(env)
        in_bin = [bool(env._eval_predicate(["in", n, "reject_bin_1_contain_region"])) for n in self.names]
        lifted = self.max_z - L.BELT_Z > LIFTED_DZ
        causes = []
        for i, d in enumerate(self.defects):
            if d is None:
                if in_bin[i]:
                    causes.append("good")
                continue
            if in_bin[i]:
                continue
            if not self.stopped_near[i]:
                causes.append("nostop")
            elif lifted[i]:
                causes.append("drop")
            elif timed_out and pos[i, 0] > L.STOP_X_MIN - 0.1 and abs(pos[i, 2] - L.BELT_Z) < 0.05:
                causes.append("grasp")
            else:
                causes.append("pass")
        success = bool(env._check_success())
        cause = None if success else next((c for c in CAUSES if c in causes), "other")
        return dict(success=success, cause=cause, causes=causes,
                    defective=sum(d is not None for d in self.defects),
                    defective_rejected=sum(d is not None and b for d, b in zip(self.defects, in_bin)),
                    good=sum(d is None for d in self.defects),
                    good_rejected=sum(d is None and b for d, b in zip(self.defects, in_bin)),
                    on_floor=int((pos[:, 2] < 0.5).sum()), belt_stops=self.belt_stops, grasp_attempts=self.grasps,
                    bottles=[dict(name=n, defect=d, in_reject_box=b, lifted=bool(l))
                             for n, d, b, l in zip(self.names, self.defects, in_bin, lifted)])


def line_clear(env, names):
    _, pos, _ = L.bottle_state(env)
    return all(p[0] < L.STOP_X_MIN or p[2] < 0.85 for p in pos)


def run_model_scene(env, model, seed, args, video=None):
    np.random.seed(seed)
    import torch
    torch.manual_seed(seed * 1000 + args.noise_seed)     # SmolVLA samples its plans from noise: repeatable per scene
    obs = env.reset()
    env.belt_active = True
    track = SceneTracker(env)
    planner, grip = Planner(args.replan, args.ensemble), Gripper(args.gripper_commit)
    det = dict(defect=0, defect_flagged=0, type_right=0, good=0, good_flagged=0, none=0, none_flagged=0)
    step, settle, annotation = 0, None, "none"
    trace = []
    while step < MAX_STEPS:
        if planner.need(step):
            images = {c: L.render(env, c) for c in model.cameras}
            chunk, probs = model(images, L.state_vector(obs))
            planner.add(step, chunk)
            names, pos, _ = L.bottle_state(env)
            truth = L.defect_label(pos, [env.bottle_defects[n] for n in names])
            flagged = model.flagged(probs)
            pred = int(np.argmax(probs))
            if flagged:
                annotation = L.CLASSES[max(model.defect_idx, key=lambda k: probs[k])]
            else:
                annotation = "none" if probs[0] >= probs[1] else "good"
            if truth >= 2:
                det["defect"] += 1
                det["defect_flagged"] += flagged
                det["type_right"] += pred == truth
            elif truth == 1:
                det["good"] += 1
                det["good_flagged"] += flagged
            else:
                det["none"] += 1
                det["none_flagged"] += flagged
            seen = (annotation, float(probs[max(model.defect_idx, key=lambda k: probs[k])])) if flagged else None
        a = planner.action(step)
        belt_on = bool(a[7] > 0.5)
        g = grip(float(a[6]))
        if video is not None:
            q = obs["robot0_gripper_qpos"]
            trace.append(dict(step=step, grip_raw=round(float(a[6]), 3), grip=g, belt_raw=round(float(a[7]), 3),
                              eef=[round(float(x), 4) for x in obs["robot0_eef_pos"]],
                              opening=round(float(abs(q[0]) + abs(q[1])), 4)))
        if video is not None and step % args.video_every == 0:
            names, pos, _ = L.bottle_state(env)
            truth = L.defect_label(pos, [env.bottle_defects[n] for n in names])
            big = env.sim.render(camera_name=L.CAMERAS["agentview"][0], width=VIDEO_SIZE, height=VIDEO_SIZE)[::-1]
            cams = {"overview": np.ascontiguousarray(big), "wrist": L.render(env, "wrist")}
            video.append(dict(cams=cams, step=step, belt=belt_on, grip=g, grip_raw=float(a[6]), seen=seen,
                              truth=L.CLASSES[truth]))
        env.belt_active = belt_on
        track.update(env, obs, step, belt_on, g)
        obs, _, _, _ = env.step(np.concatenate([a[:6], [g]]))
        step += 1
        if settle is not None:
            settle -= 1
            if settle <= 0:
                break
        elif line_clear(env, track.names) and belt_on and g < 0:
            settle = SETTLE_STEPS
    res = track.score(env, timed_out=step >= MAX_STEPS)
    res.update(seed=seed, steps=step, detection=det)
    if video is not None:
        res["trace"] = trace
    return res


def run_teacher_scene(env, seed):
    from data_collection import record_line_v3 as R
    with tempfile.TemporaryDirectory() as tmp:
        kept, meta = R.record_episode(env, seed, tmp, "line", recovery_prob=0.0)
    defects = [b["defect"] for b in meta["bottles"]]
    in_bin = [b["in_reject_box"] for b in meta["bottles"]]
    success = all(b == (d is not None) for d, b in zip(defects, in_bin)) and "bottle on the floor" not in meta["problems"]
    return dict(seed=seed, steps=meta["steps"], success=success, cause=None if success else "teacher",
                problems=meta["problems"], defective=sum(d is not None for d in defects),
                defective_rejected=sum(d is not None and b for d, b in zip(defects, in_bin)),
                good=sum(d is None for d in defects), good_rejected=sum(d is None and b for d, b in zip(defects, in_bin)),
                picks=meta["picks"])


VIDEO_SIZE = 720        # the overview camera, rendered at full video size (the model sees it at 256)


def write_video(path, frames, fps, title=""):
    """The overview camera full size, the wrist camera small in the top-right corner, and a status bar."""
    import cv2
    import imageio
    S, PIP, BAR = VIDEO_SIZE, 240, 70
    font = cv2.FONT_HERSHEY_SIMPLEX
    w = imageio.get_writer(path, fps=fps, codec="libx264", quality=None, pixelformat="yuv420p", macro_block_size=16,
                           ffmpeg_params=["-crf", "20"])
    for f in frames:
        img = f["cams"]["overview"].copy()
        pip = cv2.resize(f["cams"]["wrist"], (PIP, PIP), interpolation=cv2.INTER_AREA)
        x0 = S - PIP - 10
        img[10:10 + PIP, x0:x0 + PIP] = pip
        cv2.rectangle(img, (x0 - 2, 8), (x0 + PIP + 1, 11 + PIP), (255, 255, 255), 2)
        cv2.putText(img, "wrist", (x0 + 6, 28), font, 0.5, (255, 255, 255), 1, cv2.LINE_AA)
        bar = np.full((BAR, S, 3), 25, np.uint8)
        belt = ("BELT RUNNING", (90, 220, 90)) if f["belt"] else ("BELT STOPPED", (80, 160, 255))
        grip = f"gripper {'CLOSE' if f['grip'] > 0 else 'open'} ({f['grip_raw']:+.2f})"
        cv2.putText(bar, f"{title}  t {f['step'] / L.FPS:5.1f} s", (10, 24), font, 0.55, (230, 230, 230), 1, cv2.LINE_AA)
        cv2.putText(bar, belt[0], (330, 24), font, 0.55, belt[1], 2, cv2.LINE_AA)
        cv2.putText(bar, grip, (500, 24), font, 0.55, (230, 230, 230), 1, cv2.LINE_AA)
        seen = f"DEFECT {f['seen'][0]} ({f['seen'][1]:.2f})" if f["seen"] else "no defect"
        cv2.putText(bar, f"model sees: {seen}", (10, 54), font, 0.55,
                    (80, 80, 255) if f["seen"] else (230, 230, 230), 1, cv2.LINE_AA)
        cv2.putText(bar, f"at pick area: {f['truth']}", (400, 54), font, 0.55, (230, 230, 230), 1, cv2.LINE_AA)
        w.append_data(np.vstack([img, bar]))
    w.close()


def summarize(scenes, teacher):
    n = len(scenes)
    out = dict(scenes=n, success=sum(s["success"] for s in scenes),
               defective_rejected=[sum(s["defective_rejected"] for s in scenes), sum(s["defective"] for s in scenes)],
               good_rejected=[sum(s["good_rejected"] for s in scenes), sum(s["good"] for s in scenes)])
    out["success_rate"] = out["success"] / max(n, 1)
    by_defects = {}
    for s in scenes:
        k = str(s["defective"])
        by_defects.setdefault(k, [0, 0])
        by_defects[k][0] += s["success"]
        by_defects[k][1] += 1
    out["success_by_defect_count"] = by_defects
    if not teacher:
        out["causes"] = {c: sum(s["cause"] == c for s in scenes) for c in CAUSES + ("other",)}
        d = {k: sum(s["detection"][k] for s in scenes) for k in scenes[0]["detection"]} if scenes else {}
        if d:
            f = lambda a, b: round(a / b, 4) if b else None
            out["detection"] = dict(d, defect_recall=f(d["defect_flagged"], d["defect"]),
                                    good_false_flags=f(d["good_flagged"], d["good"]),
                                    none_flag_rate=f(d["none_flagged"], d["none"]),
                                    type_accuracy=f(d["type_right"], d["defect"]))
        att = [g for s in scenes for g in s["grasp_attempts"]]
        held = [g for g in att if g.get("holding_after_1s")]
        out["grasp_attempts"] = dict(total=len(att), holding_after_1s=len(held),
                                     median_xy_error_m=float(np.median([g["xy_error"] for g in att])) if att else None)
    return out


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--model", default=os.path.join(REPO, "training_output", "joint_v3", "final"),
                   help="a saved model folder (pretrained_model/, defect_head.pt, lora.pt)")
    p.add_argument("--teacher", action="store_true", help="run the scripted teacher instead of the model")
    p.add_argument("--scenes", type=int, default=50)
    p.add_argument("--seed-base", type=int, default=SEED_BASE)
    p.add_argument("--replan", type=int, default=10, help="new images and a new plan every n steps")
    p.add_argument("--ensemble", action="store_true", help="average the overlapping plans (temporal ensembling)")
    p.add_argument("--gripper-commit", type=float, nargs=2, default=None, metavar=("CLOSE", "OPEN"),
                   help="close above CLOSE, open below OPEN, else keep (e.g. 0.3 -0.5); default: the sign")
    p.add_argument("--video", type=int, default=0, help="save the first n scenes as videos (all 4 cameras)")
    p.add_argument("--video-every", type=int, default=2, help="a video frame every n steps (2 = real time at 10 fps)")
    p.add_argument("--seeds", type=int, nargs="+", default=None, help="these scene seeds instead of --scenes")
    p.add_argument("--noise-seed", type=int, default=0, help="another draw of the model's sampling noise, same scenes")
    p.add_argument("--out", default=None)
    args = p.parse_args()

    tag = "teacher" if args.teacher else (f"replan{args.replan}" + ("_ens" if args.ensemble else "")
                                          + ("_commit" if args.gripper_commit else ""))
    out = args.out or os.path.join(os.path.dirname(os.path.abspath(args.model)) if not args.teacher
                                   else os.path.join(REPO, "training_output", "joint_v3"), f"eval_{tag}")
    os.makedirs(out, exist_ok=True)
    model = None
    if not args.teacher:
        import torch
        device = "cuda" if torch.cuda.is_available() else "cpu"
        model = JointPolicy(args.model, device)
    env = L.make_env(defect_count_probs=L.EVAL_DEFECT_PROBS, use_camera_obs=args.teacher,
                     cameras=list(L.CAMERAS))
    scenes, t0 = [], time.time()
    seeds = args.seeds or [args.seed_base + k for k in range(args.scenes)]
    for k, seed in enumerate(seeds):
        t = time.time()
        if args.teacher:
            res = run_teacher_scene(env, seed)
        else:
            frames = [] if k < args.video else None
            res = run_model_scene(env, model, seed, args, frames)
            if frames:
                write_video(os.path.join(out, f"scene_{seed}.mp4"), frames, L.FPS / args.video_every,
                            title=f"scene {seed}: {'RIGHT' if res['success'] else 'failed (' + str(res['cause']) + ')'}")
        scenes.append(res)
        print(f"seed {seed}: {'RIGHT' if res['success'] else 'failed (' + str(res['cause']) + ')'}  "
              f"defects {res['defective_rejected']}/{res['defective']} rejected, good rejected {res['good_rejected']}, "
              f"{res['steps']} steps, {time.time() - t:.0f}s | so far {sum(s['success'] for s in scenes)}/{len(scenes)}",
              flush=True)
        with open(os.path.join(out, "results.json"), "w") as f:
            json.dump(dict(args=vars(args), summary=summarize(scenes, args.teacher), scenes=scenes), f, indent=1)
    s = summarize(scenes, args.teacher)
    print(f"\n{tag}: {s['success']}/{s['scenes']} scenes right; defective rejected {s['defective_rejected'][0]}/"
          f"{s['defective_rejected'][1]}, good rejected {s['good_rejected'][0]}/{s['good_rejected'][1]} "
          f"({(time.time() - t0) / 60:.0f} min) -> {out}/results.json")
    if not args.teacher:
        print(f"  causes {s['causes']}\n  detection {s.get('detection')}\n  grasps {s['grasp_attempts']}")


if __name__ == "__main__":
    main()
