"""Hugging Face Hub as the safe place for the joint training: data in, checkpoints out.

A server can disappear at any time (free / spot access, "no stop/start" instances), so nothing
that matters lives only on it:

  * the dataset and the eye-test weights live in a private DATASET repo, uploaded once from
    your own computer; a new server pulls them at datacenter speed
  * the training pushes every checkpoint to a private MODEL repo while it trains; a new
    server resumes from the Hub's latest checkpoint as if it had never stopped

Commands (HF_TOKEN in the environment, a token with WRITE access):

    # once, from your computer (resumable: run again after a network error)
    python -m vla_training.hub_sync push-data --repo <you>/conveyor-v3-data
    # on each new server, after cloning the code
    python -m vla_training.hub_sync pull-data --repo <you>/conveyor-v3-data
    # the merged v4 dataset (data_collection/build_v4.py --hub-repo does the push itself)
    python -m vla_training.hub_sync push-data --repo <you>/conveyor-v4-data --dataset conveyor_v4
    python -m vla_training.hub_sync pull-data --repo <you>/conveyor-v4-data --dataset conveyor_v4
    # see what the model repo holds
    python -m vla_training.hub_sync status --repo <you>/smolvla-conveyor-joint-v3
    # fetch a model (e.g. to run eval_joint on your computer)
    python -m vla_training.hub_sync pull-model --repo <you>/smolvla-conveyor-joint-v3 --path checkpoints/best
    # raw v4 recordings (recordings/v4_*), to convert them on a server with many CPU cores
    python -m vla_training.hub_sync push-recordings --repo <you>/conveyor-v4-recordings
    python -m vla_training.hub_sync pull-recordings --repo <you>/conveyor-v4-recordings

The training side (train_joint.py --hub-repo <you>/smolvla-conveyor-joint-v3) uses HubSync:

    checkpoints/last/        full resume state (weights, LoRA, defect head, optimizer, scheduler,
                             RNG, step): replaced on every checkpoint
    checkpoints/best/        lowest validation action loss so far (model only)
    milestones/step_NNNNNN/  model-only snapshots every --hub-milestone-every steps (kept)
    final/, report.json      at the end
    history.json, joint_training_log.txt, hub_state.json   progress, pushed with every checkpoint

Uploads run in a background thread, so the training never waits for the network. Each folder
is first hard-linked into a staging folder (no copy, no extra disk), so the training can
replace its own checkpoint while the previous one is still uploading. Failed uploads are
retried with growing pauses. Replacing checkpoints/last every time would keep every old
version in the repo's git history (several GB each), so by default the history is squashed
after each upload: the repo then holds about last + best + milestones.
"""
import argparse
import json
import os
import queue
import shutil
import sys
import threading
import time
import traceback

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
EYES_PATTERN = "training_output/eyes/finetuned/**"


def data_patterns(dataset):
    """A LeRobot dataset folder under lerobot_data/, its manifest and the eye-test weights."""
    manifest = "dataset_manifest.json" if dataset == "conveyor_v3" else f"{dataset}_manifest.json"
    return [f"lerobot_data/{dataset}/**", f"lerobot_data/{manifest}", EYES_PATTERN], \
        os.path.join(REPO_ROOT, "lerobot_data", manifest)
MODEL_ONLY_IGNORE = ["training_state.pt"]
RECORDING_PATTERNS = ["recordings/v4_*/episodes/**", "recordings/v4_manifest.json"]
RECORDING_MANIFEST = os.path.join(REPO_ROOT, "recordings", "v4_manifest.json")


def write_recording_manifest():
    """Size of every recorded file, so the server can check that the download is complete."""
    import glob
    files = {}
    for path in sorted(glob.glob(os.path.join(REPO_ROOT, "recordings", "v4_*", "episodes", "seed_*", "*"))):
        files[os.path.relpath(path, REPO_ROOT)] = os.path.getsize(path)
    episodes = len({os.path.dirname(f) for f in files})
    with open(RECORDING_MANIFEST, "w") as f:
        json.dump(dict(episodes=episodes, files=files), f, indent=1)
    return episodes, files


def check_recordings():
    with open(RECORDING_MANIFEST) as f:
        man = json.load(f)
    bad = [r for r, s in man["files"].items()
           if not os.path.exists(os.path.join(REPO_ROOT, r)) or os.path.getsize(os.path.join(REPO_ROOT, r)) != s]
    return man, bad


def _api():
    from huggingface_hub import HfApi
    token = os.environ.get("HF_TOKEN") or None
    return HfApi(token=token)


def _link_tree(src, dst, ignore=()):
    """Hard-link (or, across disks, copy) a folder: an instant snapshot that survives the
    training replacing `src`."""
    for folder, _, files in os.walk(src):
        rel = os.path.relpath(folder, src)
        os.makedirs(os.path.join(dst, rel), exist_ok=True)
        for fn in files:
            if fn in ignore:
                continue
            s, d = os.path.join(folder, fn), os.path.join(dst, rel, fn)
            try:
                os.link(s, d)
            except OSError:
                shutil.copy2(s, d)


class HubSync:
    """Background uploader for one model repo."""

    def __init__(self, repo_id, staging, private=True, squash=True, log=print):
        self.repo_id, self.staging, self.squash, self.log = repo_id, staging, squash, log
        self.api = _api()
        self.api.create_repo(repo_id, private=private, exist_ok=True, repo_type="model")
        shutil.rmtree(staging, ignore_errors=True)
        os.makedirs(staging, exist_ok=True)
        self.q = queue.Queue()
        self.failed, self.done = [], []
        self._n = 0
        self.thread = threading.Thread(target=self._work, daemon=True)
        self.thread.start()

    # ---- queueing ------------------------------------------------------------------------------
    def push_folder(self, src, path_in_repo, message, ignore=(), extra_files=(), state=None):
        """Snapshot `src` now and upload it to `path_in_repo` (replacing what was there).
        extra_files: (local path, path in repo) uploaded in the same commit. state: dict written
        as hub_state.json in the same commit (what the repo holds, for resuming)."""
        self._n += 1
        stage = os.path.join(self.staging, f"{self._n:04d}")
        _link_tree(src, os.path.join(stage, path_in_repo), ignore)
        self._add_extras(stage, extra_files, state)
        self.q.put((stage, path_in_repo, message))

    def push_files(self, files, message, state=None):
        self._n += 1
        stage = os.path.join(self.staging, f"{self._n:04d}")
        os.makedirs(stage, exist_ok=True)
        self._add_extras(stage, files, state)
        self.q.put((stage, None, message))

    @staticmethod
    def _add_extras(stage, files, state):
        for local, in_repo in files:
            if local and os.path.exists(local):
                d = os.path.join(stage, in_repo)
                os.makedirs(os.path.dirname(d) or stage, exist_ok=True)
                shutil.copy2(local, d)
        if state is not None:
            with open(os.path.join(stage, "hub_state.json"), "w") as f:
                json.dump(state, f, indent=1)

    def pending(self):
        return self.q.unfinished_tasks

    def wait(self, timeout=None):
        """Block until everything queued is uploaded (or timeout seconds). Returns True if done."""
        t0 = time.time()
        while self.q.unfinished_tasks:
            if timeout is not None and time.time() - t0 > timeout:
                return False
            time.sleep(2)
        return True

    # ---- the uploader --------------------------------------------------------------------------
    def _work(self):
        while True:
            stage, path_in_repo, message = self.q.get()
            try:
                self._upload(stage, path_in_repo, message)
                self.done.append(message)
            except Exception as e:                                   # never kill the training
                self.failed.append(f"{message}: {type(e).__name__}: {e}")
                self.log(f"  [hub] GAVE UP on '{message}': {type(e).__name__}: {e} (the local copy is kept)")
            finally:
                shutil.rmtree(stage, ignore_errors=True)
                self.q.task_done()

    def _upload(self, stage, path_in_repo, message, tries=8):
        delay = 15
        for attempt in range(1, tries + 1):
            try:
                t0 = time.time()
                self.api.upload_folder(repo_id=self.repo_id, folder_path=stage, commit_message=message,
                                       delete_patterns=[f"{path_in_repo}/**"] if path_in_repo else None)
                size = sum(os.path.getsize(os.path.join(d, f)) for d, _, fs in os.walk(stage) for f in fs)
                self.log(f"  [hub] uploaded '{message}' ({size / 2**30:.2f} GB, {time.time() - t0:.0f} s)")
                if self.squash:
                    try:
                        self.api.super_squash_history(repo_id=self.repo_id, commit_message=f"squashed after: {message}")
                    except Exception as e:                           # storage only; the upload is safe
                        self.log(f"  [hub] history squash skipped ({type(e).__name__}: {e})")
                return
            except Exception as e:
                if attempt == tries:
                    raise
                self.log(f"  [hub] upload of '{message}' failed ({type(e).__name__}: {e}); retry {attempt}/{tries - 1} "
                         f"in {delay} s")
                time.sleep(delay)
                delay = min(delay * 2, 600)


# ---- resuming --------------------------------------------------------------------------------------
def remote_state(repo_id):
    """hub_state.json of the model repo, or None if the repo or the file doesn't exist."""
    from huggingface_hub import hf_hub_download
    try:
        path = hf_hub_download(repo_id, "hub_state.json", token=os.environ.get("HF_TOKEN") or None,
                               force_download=True)
    except Exception:
        return None
    with open(path) as f:
        return json.load(f)


def pull_folder(repo_id, path_in_repo, dest, repo_type="model"):
    """Download `path_in_repo` of the repo into `dest` (replacing it). Returns dest."""
    from huggingface_hub import snapshot_download
    tmp = dest.rstrip("/") + ".hub_download"
    shutil.rmtree(tmp, ignore_errors=True)
    snapshot_download(repo_id, repo_type=repo_type, local_dir=tmp, allow_patterns=[f"{path_in_repo}/**"],
                      token=os.environ.get("HF_TOKEN") or None)
    src = os.path.join(tmp, path_in_repo)
    if not os.path.isdir(src):
        shutil.rmtree(tmp, ignore_errors=True)
        raise FileNotFoundError(f"{repo_id} has no {path_in_repo}/")
    shutil.rmtree(dest, ignore_errors=True)
    os.makedirs(os.path.dirname(dest), exist_ok=True)
    shutil.move(src, dest)
    shutil.rmtree(tmp, ignore_errors=True)
    return dest


def local_step(checkpoint_dir):
    p = os.path.join(checkpoint_dir, "hub_step.json")
    if os.path.exists(p):
        return json.load(open(p))["step"]
    if os.path.exists(os.path.join(checkpoint_dir, "training_state.pt")):
        import torch
        return int(torch.load(os.path.join(checkpoint_dir, "training_state.pt"), map_location="cpu",
                              weights_only=False)["step"])
    return -1


def restore_latest(repo_id, out, log=print):
    """Before training: if the Hub holds a newer checkpoint than <out>/checkpoints/last, download
    it (and history.json) so train_joint resumes from it. Returns the step resumed from or None."""
    state = remote_state(repo_id)
    if not state or "last_step" not in state:
        log(f"  [hub] {repo_id}: no checkpoint there yet (a fresh training)")
        return None
    last = os.path.join(out, "checkpoints", "last")
    mine = local_step(last) if os.path.isdir(last) else -1
    if mine >= state["last_step"]:
        log(f"  [hub] local checkpoint (step {mine}) is as new as the Hub's ({state['last_step']}): using it")
        return mine
    log(f"  [hub] downloading checkpoints/last (step {state['last_step']}) from {repo_id} ...")
    pull_folder(repo_id, "checkpoints/last", last)
    if state.get("best_step") is not None:            # the final model is chosen from best/, so bring it too
        try:
            pull_folder(repo_id, "checkpoints/best", os.path.join(out, "checkpoints", "best"))
            log(f"  [hub] downloaded checkpoints/best (step {state['best_step']})")
        except Exception as e:
            log(f"  [hub] no checkpoints/best on the Hub yet ({type(e).__name__})")
    try:
        from huggingface_hub import hf_hub_download
        h = hf_hub_download(repo_id, "history.json", token=os.environ.get("HF_TOKEN") or None, force_download=True)
        shutil.copy(h, os.path.join(out, "history.json"))
    except Exception:
        pass
    log(f"  [hub] resuming from step {state['last_step']}")
    return state["last_step"]


# ---- command line ----------------------------------------------------------------------------------
def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = p.add_subparsers(dest="cmd", required=True)
    a = sub.add_parser("push-data", help="upload a LeRobot dataset and the eye-test weights to a private dataset repo")
    a.add_argument("--repo", required=True)
    a.add_argument("--dataset", default="conveyor_v3", help="folder under lerobot_data/ (conveyor_v3, conveyor_v4)")
    a.add_argument("--workers", type=int, default=4)
    a = sub.add_parser("pull-data", help="download them into this folder (on a server)")
    a.add_argument("--repo", required=True)
    a.add_argument("--dataset", default="conveyor_v3")
    a = sub.add_parser("push-recordings", help="upload the raw v4 recordings to a private dataset repo")
    a.add_argument("--repo", required=True)
    a.add_argument("--workers", type=int, default=4)
    a = sub.add_parser("pull-recordings", help="download them (on a server) and check every file")
    a.add_argument("--repo", required=True)
    a = sub.add_parser("status", help="what a model repo holds")
    a.add_argument("--repo", required=True)
    a = sub.add_parser("pull-model", help="download one folder of a model repo")
    a.add_argument("--repo", required=True)
    a.add_argument("--path", default="checkpoints/best", help="checkpoints/last, checkpoints/best, final, milestones/step_...")
    a.add_argument("--dest", default=None, help="default training_output/hub/<path>")
    args = p.parse_args()

    if not os.environ.get("HF_TOKEN"):
        print("note: HF_TOKEN is not set; using the token saved by `hf auth login`, if any")
    api = _api()
    if args.cmd == "push-data":
        patterns, manifest = data_patterns(args.dataset)
        if not os.path.exists(manifest):
            sys.exit(f"{manifest} is missing: is lerobot_data/{args.dataset} complete?")
        api.create_repo(args.repo, repo_type="dataset", private=True, exist_ok=True)
        print(f"uploading {patterns} from {REPO_ROOT} to the private dataset repo {args.repo} "
              "(resumable: run the same command again after an interruption) ...")
        api.upload_large_folder(repo_id=args.repo, folder_path=REPO_ROOT, repo_type="dataset",
                                allow_patterns=patterns, num_workers=args.workers)
        print("done")
    elif args.cmd == "pull-data":
        from huggingface_hub import snapshot_download
        print(f"downloading {args.repo} into {REPO_ROOT} ...")
        patterns, manifest = data_patterns(args.dataset)
        snapshot_download(args.repo, repo_type="dataset", local_dir=REPO_ROOT, allow_patterns=patterns,
                          max_workers=16, token=os.environ.get("HF_TOKEN") or None)
        man = json.load(open(manifest))
        bad = [f for f, s in man["files"].items()
               if not os.path.exists(os.path.join(REPO_ROOT, f)) or os.path.getsize(os.path.join(REPO_ROOT, f)) != s]
        print(f"{man['episodes']} episodes, {len(man['files'])} files, "
              + ("all complete" if not bad else f"{len(bad)} INCOMPLETE, run again: {bad[:3]}"))
        sys.exit(1 if bad else 0)
    elif args.cmd == "push-recordings":
        episodes, files = write_recording_manifest()
        gb = sum(files.values()) / 2**30
        print(f"uploading {episodes} episodes ({len(files)} files, {gb:.1f} GB) to the private dataset repo "
              f"{args.repo} (resumable: run the same command again after an interruption) ...")
        api.create_repo(args.repo, repo_type="dataset", private=True, exist_ok=True)
        api.upload_large_folder(repo_id=args.repo, folder_path=REPO_ROOT, repo_type="dataset",
                                allow_patterns=RECORDING_PATTERNS, num_workers=args.workers)
        print("done")
    elif args.cmd == "pull-recordings":
        from huggingface_hub import snapshot_download
        print(f"downloading {args.repo} into {REPO_ROOT} ...")
        snapshot_download(args.repo, repo_type="dataset", local_dir=REPO_ROOT, allow_patterns=RECORDING_PATTERNS,
                          max_workers=16, token=os.environ.get("HF_TOKEN") or None)
        man, bad = check_recordings()
        print(f"{man['episodes']} episodes, {len(man['files'])} files, "
              + ("all complete" if not bad else f"{len(bad)} INCOMPLETE, run again: {bad[:3]}"))
        sys.exit(1 if bad else 0)
    elif args.cmd == "status":
        st = remote_state(args.repo)
        print(json.dumps(st, indent=1) if st else f"{args.repo}: no hub_state.json (nothing trained yet)")
        files = api.list_repo_files(args.repo)
        folders = sorted({os.path.dirname(f) for f in files if "/" in f})
        print("folders:", ", ".join(folders) or "-")
    elif args.cmd == "pull-model":
        dest = args.dest or os.path.join(REPO_ROOT, "training_output", "hub", args.path)
        pull_folder(args.repo, args.path, dest)
        print(f"{args.repo}/{args.path} -> {dest}")


if __name__ == "__main__":
    try:
        main()
    except KeyboardInterrupt:
        sys.exit(130)
    except Exception:
        traceback.print_exc()
        sys.exit(1)
