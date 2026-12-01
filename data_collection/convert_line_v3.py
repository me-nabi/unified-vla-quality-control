"""Turn the v3 recordings into the LeRobot dataset the joint training reads.

    python -m data_collection.convert_line_v3                                   # line_v3 + pick_v3 -> lerobot_data/conveyor_v3
    python -m data_collection.convert_line_v3 --sources line_v3 pick_v3 dagger_r1 --out lerobot_data/conveyor_v4
    python -m data_collection.convert_line_v3 --limit 3 --out lerobot_data/_test  # quick check

Rebuilt on 2026-12-01 after the original was lost; it writes the same format as the surviving
lerobot_data/conveyor_v3 (checked feature by feature against its meta/info.json):

  observation.images.agentview   256x256  (recorded at 512, shrunk with line_v3.model_image)
  observation.images.wrist       512x512  tilted wrist camera
  observation.images.pick_front  512x512  close-up cameras at the pick area
  observation.images.pick_back   512x512
  observation.state  (12)  7 joints, finger joint, hand x y z, finger opening
  action             (8)   the teacher's clean action (7) + belt command (1 run, 0 stop)
  defect_label (1)  class of the bottle at the pick area (line_v3.defect_label)
  phase (1), recovery (1), source_seed (1)

Also writes meta/conveyor.json (classes, phases, sources, ...) and the manifest of file sizes that
vla_training/run_joint_training.py checks: lerobot_data/dataset_manifest.json for conveyor_v3,
lerobot_data/<name>_manifest.json for any other output (tools/make_joint_package.py ships it as
dataset_manifest.json).
Needs the training environment (lerobot 0.6.1); no simulator.
"""
import argparse
import glob
import inspect
import json
import os
import shutil
import sys
import time

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, REPO)

import numpy as np

from data_collection import line_v3 as L

REPO_ID = "local/conveyor_line"
EYES = os.path.join(REPO, "training_output", "eyes", "finetuned", "best.pt")


def features():
    f = {f"observation.images.{k}": dict(dtype="video", shape=(size, size, 3), names=["height", "width", "channels"])
         for k, (_, _, size) in L.CAMERAS.items()}
    f["observation.state"] = dict(dtype="float32", shape=(12,), names=L.STATE_NAMES)
    f["action"] = dict(dtype="float32", shape=(8,), names=L.ACTION_NAMES)
    for k in ("defect_label", "phase", "source_seed", "recovery"):
        f[k] = dict(dtype="int64", shape=(1,), names=None)
    return f


def read_video(path):
    import av
    with av.open(path) as c:
        for frame in c.decode(video=0):
            yield frame.to_ndarray(format="rgb24")


def episode_frames(folder):
    """Yield one dataset frame (dict) per recorded step of one episode folder."""
    d = np.load(os.path.join(folder, "data.npz"))
    meta = json.load(open(os.path.join(folder, "meta.json")))
    defects = [b["defect"] for b in meta["bottles"]]
    n = len(d["action"])
    state = L.state_from_log(d["joint_pos"], d["gripper_qpos"], d["eef_pos"])
    action = np.concatenate([d["action"], d["belt_cmd"][:, None].astype(np.float32)], axis=1).astype(np.float32)
    recovery = d["recovery"] if "recovery" in d else np.zeros(n, np.int8)
    videos = {k: read_video(os.path.join(folder, f"{k}.mp4")) for k in L.CAMERAS}
    for t in range(n):
        frame = {f"observation.images.{k}": L.model_image(next(v), k) for k, v in videos.items()}
        frame["observation.state"] = state[t]
        frame["action"] = action[t]
        frame["defect_label"] = np.array([L.defect_label(d["bottle_pos"][t], defects)], np.int64)
        frame["phase"] = np.array([int(d["phase"][t])], np.int64)
        frame["source_seed"] = np.array([int(meta["seed"])], np.int64)
        frame["recovery"] = np.array([int(recovery[t])], np.int64)
        yield frame
    for v in videos.values():
        v.close()


def write_manifest(out, n_episodes, n_frames):
    rel_root = os.path.relpath(out, REPO)
    files = {}
    for path in sorted(glob.glob(os.path.join(out, "**", "*"), recursive=True)):
        if os.path.isfile(path):
            files[os.path.join(rel_root, os.path.relpath(path, out))] = os.path.getsize(path)
    manifest = dict(episodes=n_episodes, frames=n_frames, files=files,
                    eyes_bytes=os.path.getsize(EYES) if os.path.exists(EYES) else None)
    with open(manifest_path(out), "w") as f:
        json.dump(manifest, f, indent=1)


def manifest_path(out):
    """lerobot_data/dataset_manifest.json for the standard dataset (what run_joint_training reads);
    <name>_manifest.json next to any other one, so a test conversion never replaces it."""
    name = os.path.basename(os.path.normpath(out))
    return os.path.join(os.path.dirname(os.path.normpath(out)),
                        "dataset_manifest.json" if name == "conveyor_v3" else f"{name}_manifest.json")


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--sources", nargs="+", default=["line_v3", "pick_v3"], help="recordings/<name> folders, in this order")
    p.add_argument("--out", default=os.path.join(REPO, "lerobot_data", "conveyor_v3"))
    p.add_argument("--limit", type=int, default=None, help="only the first n episodes of each source (testing)")
    p.add_argument("--overwrite", action="store_true", help="replace an existing output folder")
    args = p.parse_args()
    out = os.path.abspath(args.out)
    if os.path.exists(out):
        if not args.overwrite:
            raise SystemExit(f"{out} exists; pass --overwrite to replace it")
        shutil.rmtree(out)

    episodes = []
    for name in args.sources:
        eps = sorted(glob.glob(os.path.join(REPO, "recordings", name, "episodes", "seed_*")))
        if not eps:
            raise SystemExit(f"no episodes in recordings/{name}/episodes")
        episodes += eps[: args.limit] if args.limit else eps
    print(f"{len(episodes)} episodes from {args.sources} -> {out}", flush=True)

    from lerobot.datasets.lerobot_dataset import LeRobotDataset
    ds = LeRobotDataset.create(REPO_ID, fps=L.FPS, root=out, robot_type="panda", features=features(),
                               use_videos=True, image_writer_threads=8)
    task_as_arg = "task" in inspect.signature(ds.add_frame).parameters        # older lerobot: add_frame(frame, task)
    t0, frames = time.time(), 0
    for i, folder in enumerate(episodes):
        for frame in episode_frames(folder):
            if task_as_arg:
                ds.add_frame(frame, task=L.INSTRUCTION)
            else:
                frame["task"] = L.INSTRUCTION
                ds.add_frame(frame)
            frames += 1
        ds.save_episode()
        if (i + 1) % 10 == 0 or i + 1 == len(episodes):
            el = time.time() - t0
            print(f"  {i + 1}/{len(episodes)} episodes, {frames} frames, {el / 60:.0f} min, "
                  f"about {el / (i + 1) * (len(episodes) - i - 1) / 3600:.1f} h left", flush=True)
    if hasattr(ds, "finalize"):
        ds.finalize()

    conveyor = dict(classes=list(L.CLASSES), pick_window=list(L.PICK_WINDOW), phases=L.PHASES,
                    instruction=L.INSTRUCTION, state_names=L.STATE_NAMES, action_names=L.ACTION_NAMES,
                    layout="v3", wrist_camera="tilted",
                    sources=[os.path.relpath(e, REPO) for e in episodes],
                    note="action[7] belt: 1 run, 0 stop. defect_label: class at the pick area.")
    with open(os.path.join(out, "meta", "conveyor.json"), "w") as f:
        json.dump(conveyor, f, indent=1)
    write_manifest(out, len(episodes), frames)
    print(f"done: {len(episodes)} episodes, {frames} frames in {out} ({(time.time() - t0) / 60:.0f} min)")


if __name__ == "__main__":
    main()
