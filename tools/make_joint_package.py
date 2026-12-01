"""Pack everything the training laptop needs into one zip (as vla_joint_train_v3.zip was made).

    python tools/make_joint_package.py                         # -> vla_joint_train_v3.zip next to the repo
    python tools/make_joint_package.py --name vla_joint_train_v4 --dataset lerobot_data/conveyor_v4

Rebuilt on 2026-12-01 after the original was lost; the layout is that of the surviving
vla_joint_train_v3.zip:

    <name>/README_JOINT_TRAINING.txt
    <name>/vla_training/{__init__.py, train_joint.py, run_joint_training.py/.sh/.bat, requirements_joint.txt}
    <name>/lerobot_data/dataset_manifest.json        (checked file by file by run_joint_training.py)
    <name>/lerobot_data/<dataset>/...
    <name>/training_output/eyes/finetuned/{best.pt, report.json}

Videos and weights are stored uncompressed (they don't compress), text is deflated.
The run_joint_training scripts expect the dataset folder to be named conveyor_v3 and write
training_output/joint_v3; for another dataset name, change DATASET/OUT in run_joint_training.py.
"""
import argparse
import json
import os
import sys
import zipfile

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
CODE = ["__init__.py", "train_joint.py", "run_joint_training.py", "run_joint_training.sh", "run_joint_training.bat",
        "requirements_joint.txt"]
EYES = ["training_output/eyes/finetuned/best.pt", "training_output/eyes/finetuned/report.json"]
STORE = (".mp4", ".pt", ".parquet", ".safetensors")


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--name", default="vla_joint_train_v3")
    p.add_argument("--dataset", default="lerobot_data/conveyor_v3")
    p.add_argument("--out", default=None, help="zip path (default: <repo>/../<name>.zip)")
    args = p.parse_args()
    out = args.out or os.path.join(os.path.dirname(REPO), f"{args.name}.zip")
    dataset = os.path.join(REPO, args.dataset)
    name = os.path.basename(os.path.normpath(dataset))
    manifest_path = os.path.join(os.path.dirname(dataset), "dataset_manifest.json" if name == "conveyor_v3"
                                 else f"{name}_manifest.json")
    man = json.load(open(manifest_path))
    bad = [f for f, size in man["files"].items()
           if not os.path.exists(os.path.join(REPO, f)) or os.path.getsize(os.path.join(REPO, f)) != size]
    if bad:
        sys.exit(f"the dataset does not match {manifest_path} ({len(bad)} files, first {bad[:3]}); convert it again")
    entries = [("README_JOINT_TRAINING.txt", os.path.join(REPO, "vla_training", "README_JOINT_TRAINING.txt"))]
    entries += [(f"vla_training/{f}", os.path.join(REPO, "vla_training", f)) for f in CODE]
    entries.append(("lerobot_data/dataset_manifest.json", manifest_path))
    entries += [(f, os.path.join(REPO, f)) for f in man["files"]]
    entries += [(f, os.path.join(REPO, f)) for f in EYES]
    missing = [src for _, src in entries if not os.path.exists(src)]
    if missing:
        sys.exit(f"missing: {missing[:5]}")
    if man.get("eyes_bytes") != os.path.getsize(os.path.join(REPO, EYES[0])):
        sys.exit("the eye-test weights differ from the size in the manifest; convert the dataset again")
    total = sum(os.path.getsize(src) for _, src in entries)
    print(f"{len(entries)} files, {total / 2**30:.1f} GB -> {out}", flush=True)
    with zipfile.ZipFile(out, "w", allowZip64=True) as z:
        for arc, src in entries:
            z.write(src, f"{args.name}/{arc}",
                    compress_type=zipfile.ZIP_STORED if src.endswith(STORE) else zipfile.ZIP_DEFLATED)
    print(f"done: {out} ({os.path.getsize(out) / 2**30:.1f} GB)")


if __name__ == "__main__":
    main()
