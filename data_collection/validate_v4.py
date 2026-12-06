"""Quality gate for the v4 recordings: an episode is kept only if every check passes.

The recorder (record_line_v4.py) runs check_episode + check_videos on each episode before it is
kept, and deletes it otherwise. Run it again over finished folders before converting:

    python -m data_collection.validate_v4 recordings/v4_hard recordings/v4_nearmiss ...           # report
    python -m data_collection.validate_v4 recordings/v4_* --delete                                 # and delete failures

--delete removes each failing episode and lists its seed in failed_check.txt, so running the
recorder again records replacements (new seeds) until the count is full again.

The checks (thresholds in RULES):
  outcome   every defective bottle in the box and upright, no good bottle in it, nothing on the
            floor, every pick succeeded with no unplanned failed grasp, one pick per defect, no timeout
  data      all values finite, actions within [-1, 1], gripper exactly -1 or +1, arrays the same length
  motion    no hand jump between frames, no jump in the teacher's label inside a phase, no gripper
            chatter (closed and open stretches long enough), no joint at its limit
  carrying  the carried bottle never slips in the hand or is lost, and never touches the box on the
            way (transfer, lower)
  contacts  the robot touches only the bottle it is picking: never another bottle or the belt, and
            the box only with a fingertip while releasing (the box must not move)
  others    bottles that are not being picked are never tilted or pushed sideways on the belt;
            the box never moves
  target    the bottle being picked stays upright and in place until it is lifted (B: nudges up to 3 cm)
  labels    the defect label at the pick area is the picked bottle's defect for the whole pick
            (pause to grasp); belt stopped exactly while a pick runs
  recovery  B: the planned mistake really failed (and was then recovered); frames flagged 1 and 2
  videos    the 4 videos decode, have one frame per step, the right size, and are not blank or frozen
"""
import argparse
import json
import os
import shutil
import sys

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if REPO not in sys.path:
    sys.path.insert(0, REPO)

import numpy as np

from data_collection import line_v3 as L

RULES = dict(
    final_tilt_in_box_deg=12.0,     # a bottle in the box must stand (v3: "not lying")
    eef_jump_m=0.04,                # hand movement per frame (normal peak ~0.032)
    label_jump=0.35,                # change of the xyz label between frames inside one phase
    min_closed_steps=20,            # gripper label: shortest closed stretch
    min_open_steps=4,               # shortest open stretch between two closes
    joint_margin_rad=0.01,          # distance to the joint limits
    carry_slip_m=0.015,             # carried bottle: change of its height relative to the hand
    carry_min_opening_m=0.006,      # finger opening while carrying (GRIP_HOLDING)
    other_tilt_deg=8.0,             # bottles not being picked, on the main belt
    other_shift_y_m=0.012,          # their sideways movement (the belt never moves them sideways there)
    target_tilt_deg=12.0,           # bottle being picked, before it is lifted
    target_shift_m=0.012,           # ... its movement before the fingers close (nearmiss: target_shift_nearmiss_m)
    target_shift_nearmiss_m=0.03,
    box_move_m=0.008,
)
PANDA_LIMITS = np.array([[-2.8973, 2.8973], [-1.7628, 1.7628], [-2.8973, 2.8973], [-3.0718, -0.0698],
                         [-2.8973, 2.8973], [-0.0175, 3.7525], [-2.8973, 2.8973]])
PH = {p: i for i, p in enumerate(L.PHASES)}
PICK_PHASES = [PH[p] for p in ("pause", "approach", "descend", "grasp", "lift", "transfer", "lower", "settle", "release", "retreat")]
BEFORE_LIFT = [PH[p] for p in ("pause", "approach", "descend", "grasp")]
BEFORE_GRASP = [PH[p] for p in ("pause", "approach", "descend")]     # closing the fingers centres the bottle: not a push
CARRY = [PH[p] for p in ("transfer", "lower", "settle")]
ON_THE_WAY = [PH[p] for p in ("transfer", "lower")]
RELEASING = [PH[p] for p in ("settle", "release", "retreat")]
CAMERA_FILES = {k: (f"{k}.mp4", size) for k, (_, size, _) in L.CAMERAS.items()}


def tilt_deg(quat_wxyz):
    """Tilt of the bottle axis from vertical, from (..., 4) wxyz quaternions."""
    w, x, y, z = np.moveaxis(np.asarray(quat_wxyz, float), -1, 0)
    zz = 1 - 2 * (x * x + y * y)
    return np.degrees(np.arccos(np.clip(zz, -1, 1)))


def segments(mask):
    """(start, end) of each run of True in a boolean array (end exclusive)."""
    m = np.concatenate([[False], np.asarray(mask, bool), [False]])
    d = np.flatnonzero(m[1:] != m[:-1])
    return list(zip(d[::2], d[1::2]))


def measures(a, meta):
    """The numbers the checks compare with RULES (also stored in meta.json as `checks`)."""
    phase, target = a["phase"].astype(int), a["target"].astype(int)
    eef, act = a["eef_pos"].astype(float), a["action"].astype(float)
    T = len(act)
    out = {}
    out["eef_jump_m"] = float(np.linalg.norm(np.diff(eef, axis=0), axis=1).max()) if T > 1 else 0.0
    same = phase[1:] == phase[:-1]
    same[1:] &= same[:-1]                                    # skip the first two frames of every phase
    dl = np.linalg.norm(np.diff(act[:, :3], axis=0), axis=1)
    if "perturbed" in a:                                     # mode corrected: the push makes the correction jump, by design
        p = a["perturbed"].astype(bool)
        near = p.copy()
        for k in range(1, 4):
            near[k:] |= p[:-k]
        same &= ~near[1:]
    out["label_jump"] = float(dl[same].max()) if same.any() else 0.0
    q = a["joint_pos"].astype(float)
    out["joint_margin_rad"] = float(np.minimum(q - PANDA_LIMITS[:, 0], PANDA_LIMITS[:, 1] - q).min())
    grip = act[:, 6]
    closed = segments(grip > 0)
    opened = [s for s in segments(grip < 0) if s[0] > 0 and s[1] < T]
    out["min_closed_steps"] = int(min((e - s for s, e in closed), default=999))
    out["min_open_steps"] = int(min((e - s for s, e in opened), default=999))

    bp, bq = a["bottle_pos"].astype(float), a["bottle_quat"].astype(float)
    tilts = tilt_deg(bq)                                     # (T, 5)
    opening = np.abs(a["gripper_qpos"].astype(float)).sum(1)
    slip, lost = 0.0, 0
    for s, e in segments(np.isin(phase, CARRY) & (target >= 0)):
        i = target[s]
        rel = bp[s:e, i, 2] - eef[s:e, 2]
        slip = max(slip, float(rel.max() - rel.min()))
        lost += int((opening[s:e] < RULES["carry_min_opening_m"]).sum())
    out["carry_slip_m"], out["carry_lost_frames"] = slip, lost

    # bottles not being picked, on the main belt before the funnel, in the lane
    on_belt = (bp[..., 0] > -0.05) & (np.abs(bp[..., 1]) < 0.07) & (np.abs(bp[..., 2] - L.BELT_Z) < 0.03)
    other = on_belt & (target[:, None] != np.arange(bp.shape[1])[None])
    out["other_tilt_deg"] = float(tilts[other].max()) if other.any() else 0.0
    shift = 0.0
    for j in range(bp.shape[1]):
        idx = np.flatnonzero(other[:, j])
        if len(idx):
            y = bp[idx, j, 1]
            shift = max(shift, float(np.abs(y - y[0]).max()))
    out["other_shift_y_m"] = shift

    t_tilt, t_shift = 0.0, 0.0
    for s, e in segments(np.isin(phase, BEFORE_LIFT) & (target >= 0)):
        t_tilt = max(t_tilt, float(tilts[s:e, target[s]].max()))
    for s, e in segments(np.isin(phase, BEFORE_GRASP) & (target >= 0)):
        i = target[s]
        t_shift = max(t_shift, float(np.linalg.norm(bp[s:e, i, :2] - bp[s, i, :2], axis=1).max()))
    out["target_tilt_deg"], out["target_shift_m"] = t_tilt, t_shift
    out["box_move_m"] = float(np.linalg.norm(a["bin_pos"][:, :2] - a["bin_pos"][0, :2], axis=1).max()) if "bin_pos" in a else 0.0

    rc = a["robot_contact"].astype(int) if "robot_contact" in a else np.zeros(T, int)
    tbit = np.where(target >= 0, 1 << np.clip(target, 0, 4), 0)
    out["robot_other_bottle_frames"] = int(((rc & 0x1F & ~tbit) != 0).sum())
    # a fingertip brushing the box wall while it opens to release is harmless (the box must not move)
    out["robot_box_frames"] = int((((rc >> 5) & 1) & ~np.isin(phase, RELEASING)).sum())
    out["robot_belt_frames"] = int(((rc >> 6) & 1).sum())
    bc = a["bottle_box_contact"].astype(int) if "bottle_box_contact" in a else np.zeros(T, int)
    out["carried_hits_box_frames"] = int((np.isin(phase, ON_THE_WAY) & ((bc & tbit) != 0)).sum())

    defects = [b["defect"] for b in meta["bottles"]]
    wrong = 0
    for t in np.flatnonzero(np.isin(phase, BEFORE_LIFT) & (target >= 0)):
        want = L.CLASSES.index(defects[target[t]])
        wrong += int(L.defect_label(bp[t], defects) != want)
    out["label_mismatch_frames"] = wrong
    belt = a["belt_cmd"].astype(int)
    in_pick = np.isin(phase, PICK_PHASES)
    idle = np.isin(phase, [PH["run"], PH["end"]])
    out["belt_stopped_idle_frames"] = int(((belt == 0) & idle).sum())
    out["belt_running_pick_frames"] = int(((belt == 1) & in_pick & (phase != PH["retreat"])).sum())
    return out


def check_episode(a, meta):
    """List of problems (empty = keep)."""
    P = []
    m = measures(a, meta)
    bottles = meta["bottles"]
    T = len(a["action"])
    if any(len(v) != T for v in a.values()):
        P.append("arrays of different length")
    for k in ("action", "action_executed", "eef_pos", "joint_pos", "joint_vel", "gripper_qpos", "bottle_pos", "qpos", "qvel"):
        if not np.isfinite(a[k]).all():
            P.append(f"non-finite values in {k}")
    if np.abs(a["action"]).max() > 1.0 + 1e-6 or np.abs(a["action_executed"]).max() > 1.0 + 1e-6:
        P.append("action outside [-1, 1]")
    if not np.isin(a["action"][:, 6], (-1.0, 1.0)).all():
        P.append("gripper label not -1/+1")

    if not meta.get("success_check", True):
        P.append("wrong bottles in the reject box")
    for b in bottles:
        if b["defect"] and not b["in_reject_box"]:
            P.append(f"defect {b['defect']} not in the box")
        if not b["defect"] and b["in_reject_box"]:
            P.append("good bottle in the box")
        if b["in_reject_box"] and b["final_tilt_deg"] > RULES["final_tilt_in_box_deg"]:
            P.append(f"bottle not upright in the box ({b['final_tilt_deg']:.0f} deg)")
        if b.get("final_pos", [0, 0, 1])[2] < 0.5:
            P.append("bottle on the floor")
    picks = meta["picks"]
    n_defects = sum(1 for b in bottles if b["defect"])
    if meta.get("kind") == "pick" and len(picks) != 1:
        P.append(f"{len(picks)} picks in a pick run")
    if meta.get("kind") == "line" and len(picks) != n_defects:
        P.append(f"{len(picks)} picks for {n_defects} defects")
    for p in picks:
        if not p.get("succeeded", False):
            P.append("pick did not finish")
        elif p.get("unplanned_failures", 0) > 0:
            P.append("unplanned failed grasp")
        if p.get("mistake") and p.get("attempts", 0) < 2:
            P.append("planned mistake did not fail (grasped anyway)")
    if meta.get("timeout"):
        P.append("timeout")

    if m["eef_jump_m"] > RULES["eef_jump_m"]:
        P.append(f"hand jump {m['eef_jump_m'] * 100:.1f} cm")
    if m["label_jump"] > RULES["label_jump"]:
        P.append(f"label jump {m['label_jump']:.2f}")
    if m["min_closed_steps"] < RULES["min_closed_steps"]:
        P.append(f"gripper chatter (closed {m['min_closed_steps']} steps)")
    if m["min_open_steps"] < RULES["min_open_steps"]:
        P.append(f"gripper chatter (open {m['min_open_steps']} steps)")
    if m["joint_margin_rad"] < RULES["joint_margin_rad"]:
        P.append("joint at its limit")
    if m["carry_slip_m"] > RULES["carry_slip_m"]:
        P.append(f"bottle slipped in the hand ({m['carry_slip_m'] * 100:.1f} cm)")
    if m["carry_lost_frames"]:
        P.append("bottle lost while carrying")
    if m["carried_hits_box_frames"]:
        P.append("carried bottle hit the box")
    if m["robot_other_bottle_frames"]:
        P.append("robot touched another bottle")
    if m["robot_box_frames"]:
        P.append("robot touched the box")
    if m["robot_belt_frames"]:
        P.append("robot touched the belt")
    if m["other_tilt_deg"] > RULES["other_tilt_deg"]:
        P.append(f"bottle on the belt tilted ({m['other_tilt_deg']:.0f} deg)")
    if m["other_shift_y_m"] > RULES["other_shift_y_m"]:
        P.append(f"bottle on the belt pushed ({m['other_shift_y_m'] * 100:.1f} cm)")
    if m["target_tilt_deg"] > RULES["target_tilt_deg"]:
        P.append(f"picked bottle tilted before the lift ({m['target_tilt_deg']:.0f} deg)")
    limit = RULES["target_shift_nearmiss_m"] if meta.get("mode") == "nearmiss" else RULES["target_shift_m"]
    if m["target_shift_m"] > limit:
        P.append(f"picked bottle pushed before the grasp ({m['target_shift_m'] * 100:.1f} cm)")
    if m["box_move_m"] > RULES["box_move_m"]:
        P.append("box moved")
    if m["label_mismatch_frames"]:
        P.append(f"defect label wrong during the pick ({m['label_mismatch_frames']} frames)")
    if m["belt_stopped_idle_frames"]:
        P.append("belt stopped with no pick")
    if m["belt_running_pick_frames"]:
        P.append("belt ran during a pick")
    rec = a["recovery"].astype(int)
    if meta.get("mode") == "nearmiss" and not ((rec == 1).any() and (rec == 2).any()):
        P.append("no recovery frames in a nearmiss run")
    if meta.get("mode") != "nearmiss" and rec.any():
        P.append("recovery frames outside nearmiss")
    return P


def summary(a, meta):
    return {k: (round(v, 4) if isinstance(v, float) else v) for k, v in measures(a, meta).items()}


def check_videos(folder, T):
    """The 4 videos: one frame per step, right size, not blank, not frozen."""
    import imageio
    import imageio_ffmpeg
    P = []
    for key, (fname, size) in CAMERA_FILES.items():
        path = os.path.join(folder, fname)
        if not os.path.exists(path) or os.path.getsize(path) < 1000:
            P.append(f"{key} video missing")
            continue
        try:
            n, _ = imageio_ffmpeg.count_frames_and_secs(path)
            if n != T:
                P.append(f"{key} video has {n} frames, expected {T}")
                continue
            r = imageio.get_reader(path)
            first, last = r.get_data(0), r.get_data(T - 1)
            r.close()
        except Exception as e:
            P.append(f"{key} video unreadable ({type(e).__name__})")
            continue
        if first.shape[:2] != (size, size):
            P.append(f"{key} video size {first.shape[:2]}")
        for name, f in (("first", first), ("last", last)):
            if not 8 < f.mean() < 245 or f.std() < 5:
                P.append(f"{key} {name} frame blank")
        if key in ("agentview", "wrist") and np.abs(first.astype(int) - last.astype(int)).mean() < 0.5:
            P.append(f"{key} video frozen")
    return P


def validate_folder(root, delete=False, videos=True):
    ep_dir = os.path.join(root, "episodes")
    eps = sorted(d for d in os.listdir(ep_dir) if d.startswith("seed_"))
    bad = {}
    for d in eps:
        folder = os.path.join(ep_dir, d)
        try:
            with open(os.path.join(folder, "meta.json")) as f:
                meta = json.load(f)
            a = dict(np.load(os.path.join(folder, "data.npz")))
            P = check_episode(a, meta)
            if videos:
                P += check_videos(folder, len(a["action"]))
        except Exception as e:
            P = [f"unreadable: {type(e).__name__}: {e}"]
        if P:
            bad[d] = P
    print(f"{root}: {len(eps)} episodes, {len(eps) - len(bad)} pass, {len(bad)} fail")
    for d, P in bad.items():
        print(f"  {d}: {'; '.join(P)}")
        if delete:
            shutil.rmtree(os.path.join(ep_dir, d))
            with open(os.path.join(root, "failed_check.txt"), "a") as f:
                f.write(f"{int(d.split('_')[1])} {'; '.join(P)}\n")
    if delete and bad:
        print(f"  deleted {len(bad)}; run the recorder again to replace them")
    return len(eps), bad


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("folders", nargs="+", help="recordings/<name> folders")
    p.add_argument("--delete", action="store_true", help="delete failing episodes (the recorder then replaces them)")
    p.add_argument("--no-videos", action="store_true", help="skip the video checks (faster)")
    args = p.parse_args()
    total, failed = 0, 0
    for root in args.folders:
        n, bad = validate_folder(root, args.delete, not args.no_videos)
        total, failed = total + n, failed + len(bad)
    print(f"total: {total} episodes, {failed} fail")
    sys.exit(1 if failed and not args.delete else 0)


if __name__ == "__main__":
    main()
