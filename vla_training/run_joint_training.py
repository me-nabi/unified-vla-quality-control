"""One-command joint training for the training laptop (started by run_joint_training.sh / .bat).

    python -m vla_training.run_joint_training               # checks, self-check, full training
    python -m vla_training.run_joint_training --steps 10000 # shorter
    python -m vla_training.run_joint_training --check-only  # only the checks and the self-check
    python -m vla_training.run_joint_training --skip-check
    # on a cloud server: data from the Hub, every checkpoint backed up to the Hub, resume from it
    python -m vla_training.run_joint_training --hub-data <you>/conveyor-v3-data --hub-repo <you>/smolvla-conveyor-joint-v3
    # v4: the merged dataset (data_collection/build_v4.py), its own output folder and model repo
    python -m vla_training.run_joint_training --dataset lerobot_data/conveyor_v4 --name joint_v4 \
        --hub-repo <you>/smolvla-conveyor-joint-v4 --steps 80000

1. checks before anything heavy, each with a clear message:
     Python 3.12, every package at the exact version in requirements_joint.txt (torch 2.11.0
     CUDA build, lerobot 0.6.1, transformers 5.5.4, ...), the GPU, free disk space, the dataset
     (every file present with the right size), the eye-test weights
2. downloads the two models SmolVLA needs (~3 GB) into this folder (.hf_home), not into the
   home folder, so they land on the disk that was checked
3. runs a self-check of a few minutes: the whole pipeline on a few frames, including fitting
   the batch size to the GPU, a checkpoint, reloading it (resume) and validation
4. runs the training (vla_training/train_joint.py) with a log in joint_training_log.txt.
   Stopped (Ctrl+C, power cut, crash)? Start it again: it continues from the last checkpoint.
At the end it packs everything to keep into ONE file to copy back:
    <name>_training_results.zip   (joint_v3_training_results.zip by default)
"""
import argparse
import json
import os
import shutil
import subprocess
import sys
import time

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
REQUIREMENTS = os.path.join(ROOT, "vla_training", "requirements_joint.txt")
TORCH = {"torch": "2.11.0", "torchvision": "0.26.0"}
PYTHON = (3, 12)
MODELS = ("me-nabi/smolvla-libero-100k-final", "HuggingFaceTB/SmolVLM2-500M-Video-Instruct")
DATASET = os.path.join(ROOT, "lerobot_data", "conveyor_v3")
EYES = os.path.join(ROOT, "training_output", "eyes", "finetuned", "best.pt")
OUT = os.path.join(ROOT, "training_output", "joint_v3")
NEED_GB = 15            # model downloads ~3, checkpoints (last + best) ~4, final ~1, results zip ~1, margin
LOG = os.path.join(ROOT, "joint_training_log.txt")
OOM_EXIT = 75           # train_joint.py: GPU out of memory, restart with a smaller micro-batch


def fail(msg):
    print("\nPROBLEM: " + msg)
    sys.exit(1)


def check_python_and_packages():
    if sys.version_info[:2] != PYTHON:
        fail(f"Python 3.12 is needed, this is {sys.version.split()[0]}. Delete the .venv folder and start "
             "run_joint_training.sh / .bat again: it sets up Python 3.12 by itself.")
    import importlib.metadata as md
    wanted = dict(TORCH)
    with open(REQUIREMENTS) as f:
        for line in f:
            line = line.split("#")[0].strip()
            if "==" in line:
                name, ver = line.split("==")
                wanted[name.strip()] = ver.strip()
    wrong = []
    for name in ("torch", "torchvision", "lerobot", "transformers", "huggingface-hub", "draccus", "accelerate",
                 "safetensors", "datasets", "pyarrow", "pandas", "av", "numpy", "num2words", "tokenizers"):
        try:
            have = md.version(name)
        except md.PackageNotFoundError:
            wrong.append(f"{name} missing (need {wanted[name]})")
            continue
        if have.split("+")[0] != wanted[name]:
            wrong.append(f"{name} {have} (need {wanted[name]})")
    if wrong:
        fail("wrong package versions: " + "; ".join(wrong) + ". Delete the .venv folder and start "
             "run_joint_training.sh / .bat again, it installs the exact versions.")
    print(f"  Python {sys.version.split()[0]}, packages at the tested versions "
          f"(torch {md.version('torch')}, lerobot {md.version('lerobot')}, transformers {md.version('transformers')})")


def check_gpu():
    import torch
    if not torch.cuda.is_available():
        fail(f"PyTorch can't see an NVIDIA GPU (torch {torch.__version__}, CUDA build {torch.version.cuda}). "
             "Update the NVIDIA driver (version 560 or newer for CUDA 12.6), or delete .venv and run the setup again.")
    if not torch.cuda.is_bf16_supported():
        fail(f"{torch.cuda.get_device_name(0)} has no bfloat16 support; an RTX 30xx / 40xx / Ada GPU or newer is needed.")
    free, total = (v / 2**30 for v in torch.cuda.mem_get_info())
    print(f"  GPU: {torch.cuda.get_device_name(0)}, {total:.1f} GB ({free:.1f} GB free), CUDA {torch.version.cuda}")
    if free < 5.5:
        fail(f"only {free:.1f} GB of GPU memory is free. Close other programs using the GPU (nvidia-smi shows them).")


def check_disk(need_gb):
    free = shutil.disk_usage(ROOT).free / 2**30
    print(f"  disk: {free:.0f} GB free in {ROOT}")
    if free < need_gb:
        fail(f"only {free:.1f} GB free on the disk of {ROOT}; {need_gb} GB are needed (models, checkpoints, results). "
             "Free some space or move this folder to a bigger disk.")


def dataset_manifest(dataset):
    """lerobot_data/dataset_manifest.json for conveyor_v3, <name>_manifest.json next to any other
    dataset (written by convert_line_v3 / build_v4)."""
    name = os.path.basename(os.path.normpath(dataset))
    return os.path.join(os.path.dirname(os.path.normpath(dataset)),
                        "dataset_manifest.json" if name == "conveyor_v3" else f"{name}_manifest.json")


def check_data():
    manifest = dataset_manifest(DATASET)
    if not os.path.exists(manifest):
        fail(f"{manifest} is missing. Extract the whole zip again.")
    with open(manifest) as f:
        man = json.load(f)
    bad = []
    for rel, size in man["files"].items():
        p = os.path.join(ROOT, rel)
        if not os.path.exists(p):
            bad.append(f"{rel} missing")
        elif os.path.getsize(p) != size:
            bad.append(f"{rel} has {os.path.getsize(p)} bytes, expected {size}")
    if bad:
        fail(f"the dataset is incomplete ({len(bad)} problems, first: {bad[:3]}). Extract the zip again.")
    print(f"  dataset: {man['episodes']} episodes, {man['frames']} frames, {len(man['files'])} files, all complete")
    if not os.path.exists(EYES) or os.path.getsize(EYES) != man["eyes_bytes"]:
        fail(f"the eye-test weights {EYES} are missing or incomplete. Extract the zip again.")
    print("  eye-test weights: ok")


def download_models():
    from huggingface_hub import snapshot_download
    for repo in MODELS:
        for attempt in range(3):
            try:
                path = snapshot_download(repo)
                print(f"  {repo}: ok")
                break
            except Exception as e:                           # network trouble: try again, then explain
                if attempt == 2:
                    fail(f"could not download {repo}: {type(e).__name__}: {e}. Check the internet connection "
                         f"and the free space in {os.environ['HF_HOME']}, then start again (downloads resume).")
                print(f"  {repo}: download problem ({type(e).__name__}), retrying ...")
                time.sleep(10)


def run(cmd, env):
    """Run a command, showing its output and saving it to the log. Returns the exit code."""
    with open(LOG, "a", encoding="utf-8") as log:
        log.write(f"\n===== {time.ctime()}: {' '.join(cmd)}\n")
        proc = subprocess.Popen(cmd, cwd=ROOT, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, env=env,
                                text=True, encoding="utf-8", errors="replace", bufsize=1)
        try:
            for line in proc.stdout:
                log.write(line)
                log.flush()
                low = line.lower()
                if ("warn" in low or "svt[" in low or "torchcodec" in low) and "error" not in low:
                    continue                                 # noise: kept in the log only
                print(line, end="", flush=True)
        except KeyboardInterrupt:                            # the child got Ctrl+C too and saves a checkpoint
            print("\nwaiting for the training to save its checkpoint ...", flush=True)
            for line in proc.stdout:
                log.write(line)
                print(line, end="", flush=True)
        return proc.wait()


def run_retrying(cmd, env, tries=4, crash_restarts=3):
    """run(), started again when the GPU ran out of memory (exit code OOM_EXIT: train_joint.py then
    picks a smaller micro-batch) or when it crashed for another reason (up to crash_restarts times).
    Either way it resumes from the last checkpoint. Ctrl+C (130) and success (0) end it."""
    oom = crashes = 0
    while True:
        code = run(cmd, env)
        if code == OOM_EXIT and oom < tries:
            oom += 1
            print("  restarting with a smaller micro-batch ...", flush=True)
            continue
        if code not in (0, 130, OOM_EXIT) and crashes < crash_restarts and "--self-check" not in cmd:
            crashes += 1
            print(f"\n  training stopped with exit code {code}: restarting from the last checkpoint in 60 s "
                  f"({crashes}/{crash_restarts}) ...", flush=True)
            time.sleep(60)
            continue
        return code


def pack_results():
    import zipfile
    name = os.path.basename(OUT)
    path = os.path.join(ROOT, f"{name}_training_results.zip")
    final = os.path.join(OUT, "final")
    with zipfile.ZipFile(path, "w", zipfile.ZIP_DEFLATED, allowZip64=True) as z:
        for folder, _, files in os.walk(final):
            for fn in files:
                full = os.path.join(folder, fn)
                z.write(full, os.path.join(name, "final", os.path.relpath(full, final)))
        for fn in ("report.json", "history.json"):
            if os.path.exists(os.path.join(OUT, fn)):
                z.write(os.path.join(OUT, fn), f"{name}/{fn}")
        if os.path.exists(LOG):
            z.write(LOG, f"{name}/joint_training_log.txt")
    print(f"packed {path} ({os.path.getsize(path) / 2**30:.2f} GB)")
    return path


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--steps", type=int, default=None, help="optimizer steps (default: train_joint.py's)")
    p.add_argument("--batch-size", default="auto")
    p.add_argument("--workers", type=int, default=None)
    p.add_argument("--skip-check", action="store_true", help="skip the self-check")
    p.add_argument("--check-only", action="store_true", help="only the checks and the self-check")
    p.add_argument("--no-resume", action="store_true", help="start the training again from the beginning")
    p.add_argument("--hub-data", default=None, help="private HF dataset repo to download the dataset and eye-test "
                   "weights from first (vla_training/hub_sync.py push-data made it); already complete files are skipped")
    p.add_argument("--dataset", default=None, help="LeRobot dataset folder (default lerobot_data/conveyor_v3)")
    p.add_argument("--name", default="joint_v3", help="run name: output folder training_output/<name> and "
                   "<name>_training_results.zip. Use a new name for a new dataset, or it resumes the old run")
    args, extra = p.parse_known_args()                       # anything else goes to train_joint.py
    global DATASET, OUT
    if args.dataset:
        DATASET = os.path.abspath(os.path.join(ROOT, args.dataset))
    OUT = os.path.join(ROOT, "training_output", args.name)
    extra = ["--dataset", DATASET, "--out", OUT] + extra

    print("=== SmolVLA joint training (belt + defects + pick/place) ===")
    print(f"folder: {ROOT}")
    print(f"dataset: {DATASET}\noutput: {OUT}")
    print("checking:")
    check_python_and_packages()
    check_gpu()
    check_disk(NEED_GB if not os.path.exists(os.path.join(OUT, "checkpoints", "last")) else 6)
    if args.hub_data:
        print(f"  dataset from the Hub ({args.hub_data}) ...", flush=True)
        if subprocess.call([sys.executable, "-m", "vla_training.hub_sync", "pull-data", "--repo", args.hub_data,
                            "--dataset", os.path.basename(os.path.normpath(DATASET))], cwd=ROOT) != 0:
            fail(f"could not download the dataset from {args.hub_data} (HF_TOKEN set? run again to resume)")
    check_data()

    env = dict(os.environ)
    env["HF_HOME"] = os.environ["HF_HOME"] = os.path.join(ROOT, ".hf_home")
    env["HF_HUB_DISABLE_TELEMETRY"] = "1"
    env["PYTHONUNBUFFERED"] = "1"
    env["TOKENIZERS_PARALLELISM"] = "false"
    print(f"models (first run downloads ~3 GB into {env['HF_HOME']}):")
    download_models()

    # video decoding runs in the data workers: on a 16-vCPU server it, not the GPU, sets the pace
    workers = args.workers if args.workers is not None else max(2, min(14, (os.cpu_count() or 4) - 2))
    base = [sys.executable, "-m", "vla_training.train_joint", "--workers", str(workers), "--batch-size", args.batch_size]
    if not args.skip_check:
        print("\n--- self-check (a few minutes): training, checkpoint, resume, validation on a few frames ---")
        code = run_retrying(base + ["--self-check"] + extra, env)
        if code != 0:
            fail(f"the self-check failed (exit code {code}). The error is above and in {LOG}.")
        shutil.rmtree(OUT + "_self_check", ignore_errors=True)
        print("--- self-check OK (its numbers mean nothing: it trained for 6 steps) ---")
        if args.check_only:
            print("Everything works. Run again without --check-only for the real training.")
            return

    cmd = base + (["--steps", str(args.steps)] if args.steps else []) + (["--no-resume"] if args.no_resume else []) + extra
    resuming = os.path.exists(os.path.join(OUT, "checkpoints", "last")) and not args.no_resume
    print(f"\n--- training{' (continuing from the last checkpoint)' if resuming else ''}. "
          "Progress lines show the time left; a checkpoint is saved every 2000 steps. ---")
    t0 = time.time()
    code = run_retrying(cmd, env)
    hours = (time.time() - t0) / 3600
    if code == 130:
        print(f"\nStopped after {hours:.1f} h with a checkpoint saved. Start the same command again to continue.")
        sys.exit(130)
    if code != 0:
        fail(f"training stopped with exit code {code} after {hours:.1f} h. The error is above and in {LOG}. "
             "Starting again continues from the last checkpoint.")
    print(f"\n=== done in {hours:.1f} h ===")
    results = pack_results()
    print("\nCopy this ONE file back to your own computer (USB stick, cloud drive, ...):")
    print("   ", results)
    print("It holds the trained SmolVLA (final/pretrained_model + final/lora.pt, the vision adapters), the defect "
          "head, the report, the history and the log.")


if __name__ == "__main__":
    main()
