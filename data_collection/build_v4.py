"""Build lerobot_data/conveyor_v4 = conveyor_v3 + the v4 recordings, on a server with many CPU cores.

    python -m vla_training.hub_sync pull-recordings --repo <you>/conveyor-v4-recordings
    python -m data_collection.build_v4                 # convert the 5 modes in parallel, then merge
    python -m data_collection.build_v4 --merge-only    # parts already converted
    python -m data_collection.build_v4 --hub-repo <you>/conveyor-v4-data   # and back up conveyor_v4 to the Hub

1. converts each mode (recordings/v4_<mode>) with convert_line_v3 into lerobot_data/v4_parts/<mode>,
   all at once (the AV1 video encoding is the slow part and uses many cores). A part that is already
   complete (its manifest exists) is kept, so running it again after a stop redoes only what's missing
2. checks each part: episode count = recorded episodes
3. merges conveyor_v3 + the 5 parts with LeRobot's aggregate_datasets into lerobot_data/conveyor_v4
   and writes lerobot_data/conveyor_v4_manifest.json (what run_joint_training checks)
4. with --hub-repo: uploads conveyor_v4 (+ manifest, eye-test weights) to that private dataset repo
   (resumable). To upload again without rebuilding:
   python -m vla_training.hub_sync push-data --repo <you>/conveyor-v4-data --dataset conveyor_v4

Logs: lerobot_data/v4_parts/<mode>.log
"""
import argparse
import glob
import json
import os
import shutil
import subprocess
import sys
import time
from pathlib import Path

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
MODES = ["hard", "nearmiss", "corrected", "crowded", "layout"]
DATA = os.path.join(REPO, "lerobot_data")
PARTS = os.path.join(DATA, "v4_parts")
V3 = os.path.join(DATA, "conveyor_v3")
OUT = os.path.join(DATA, "conveyor_v4")


LIMIT = None                                                  # --test: 2 episodes per mode


def recorded(mode):
    n = len(glob.glob(os.path.join(REPO, "recordings", f"v4_{mode}", "episodes", "seed_*")))
    return min(n, LIMIT) if LIMIT else n


def part_manifest(mode):
    return os.path.join(PARTS, f"{mode}_manifest.json")      # written by convert_line_v3 when it finishes


def convert_all():
    os.makedirs(PARTS, exist_ok=True)
    procs = {}
    for mode in MODES:
        if not recorded(mode):
            sys.exit(f"no episodes in recordings/v4_{mode}: run hub_sync pull-recordings first")
        if os.path.exists(part_manifest(mode)):
            print(f"  {mode}: already converted")
            continue
        log = open(os.path.join(PARTS, f"{mode}.log"), "w")
        cmd = [sys.executable, "-m", "data_collection.convert_line_v3", "--sources", f"v4_{mode}",
               "--out", os.path.join(PARTS, mode), "--overwrite"] + (["--limit", str(LIMIT)] if LIMIT else [])
        procs[mode] = (subprocess.Popen(cmd, cwd=REPO, stdout=log, stderr=subprocess.STDOUT), log)
        print(f"  {mode}: converting {recorded(mode)} episodes (log lerobot_data/v4_parts/{mode}.log)")
    t0 = time.time()
    while procs:
        time.sleep(60)
        for mode, (proc, log) in list(procs.items()):
            if proc.poll() is not None:
                log.close()
                del procs[mode]
                if proc.returncode != 0:
                    for p, _ in procs.values():
                        p.terminate()
                    sys.exit(f"{mode}: conversion failed (exit {proc.returncode}), see lerobot_data/v4_parts/{mode}.log")
                print(f"  {mode}: done ({(time.time() - t0) / 60:.0f} min)", flush=True)
        if procs:
            status = []
            for mode in procs:
                lines = [l for l in open(os.path.join(PARTS, f"{mode}.log"), errors="replace")
                         if l.strip().split("/")[0].isdigit()]
                status.append(f"{mode} {lines[-1].split(',')[0].strip() if lines else 'starting'}")
            print(f"  {(time.time() - t0) / 60:.0f} min: " + ", ".join(status), flush=True)


def check_parts():
    for mode in MODES:
        with open(part_manifest(mode)) as f:
            man = json.load(f)
        if man["episodes"] != recorded(mode):
            sys.exit(f"{mode}: {man['episodes']} episodes converted, {recorded(mode)} recorded")
        print(f"  {mode}: {man['episodes']} episodes, {man['frames']} frames")


def merge():
    from lerobot.datasets.aggregate import aggregate_datasets
    from lerobot.datasets.lerobot_dataset import LeRobotDataset
    if not os.path.exists(os.path.join(V3, "meta", "info.json")):
        sys.exit(f"{V3} is missing (hub_sync pull-data --repo <you>/conveyor-v3-data)")
    if os.path.exists(OUT):
        shutil.rmtree(OUT)
    roots = [Path(V3)] + [Path(PARTS, m) for m in MODES]
    print(f"merging conveyor_v3 + {', '.join(MODES)} -> {OUT} ...", flush=True)
    aggregate_datasets(["local/v3"] + [f"local/v4_{m}" for m in MODES], "local/conveyor_line",
                       roots=roots, aggr_root=Path(OUT))

    ds = LeRobotDataset("local/conveyor_line", root=OUT)               # loads, and gives the real totals
    expected = sum(LeRobotDataset(f"local/{r.name}", root=r).meta.total_episodes for r in roots)
    if ds.meta.total_episodes != expected:
        sys.exit(f"merged dataset has {ds.meta.total_episodes} episodes, expected {expected}")
    with open(os.path.join(V3, "meta", "conveyor.json")) as f:
        conveyor = json.load(f)
    conveyor.update(layout="v3 + v4", sources=["conveyor_v3"] + [f"recordings/v4_{m}" for m in MODES])
    with open(os.path.join(OUT, "meta", "conveyor.json"), "w") as f:
        json.dump(conveyor, f, indent=1)

    sys.path.insert(0, REPO)
    from data_collection.convert_line_v3 import write_manifest       # -> lerobot_data/conveyor_v4_manifest.json
    write_manifest(OUT, ds.meta.total_episodes, ds.meta.total_frames)
    print(f"done: {ds.meta.total_episodes} episodes, {ds.meta.total_frames} frames in {OUT}")


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--merge-only", action="store_true")
    p.add_argument("--hub-repo", default=None, help="back up conveyor_v4 to this private HF dataset repo at the end")
    p.add_argument("--test", action="store_true", help="2 episodes per mode into v4_parts_test / conveyor_v4_test")
    args = p.parse_args()
    if args.test:
        global LIMIT, PARTS, OUT
        LIMIT, PARTS, OUT = 2, PARTS + "_test", OUT + "_test"
    t0 = time.time()
    if not args.merge_only:
        convert_all()
    check_parts()
    merge()
    print(f"=== conveyor_v4 ready in {(time.time() - t0) / 60:.0f} min ===", flush=True)
    if args.hub_repo and not args.test:
        print(f"backing up conveyor_v4 to the Hub ({args.hub_repo}); training can start now, in parallel ...", flush=True)
        code = subprocess.call([sys.executable, "-m", "vla_training.hub_sync", "push-data", "--repo", args.hub_repo,
                                "--dataset", "conveyor_v4"], cwd=REPO)
        print("=== backup done ===" if code == 0 else
              f"backup stopped (exit {code}); run again: python -m vla_training.hub_sync push-data "
              f"--repo {args.hub_repo} --dataset conveyor_v4")


if __name__ == "__main__":
    main()
