# Training the joint SmolVLA on the NVIDIA cloud servers

Written 2026-12-05 for the three servers offered on the NVIDIA launchables page.

## 1. What the training needs

Measured and read from this repo, not assumed:

| | |
|---|---|
| Model | SmolVLA, 450 M parameters (SmolVLM2-500M with 16 layers, SigLIP vision, action expert) |
| Trained | 103.7 M: action expert and its projections, defect head, LoRA rank 8 on the last 4 vision layers |
| Precision | bf16 autocast, TF32 matmuls (already in `train_joint.py`) |
| Default run | 40,000 optimizer steps x 32 frames (about 2 passes over 602,527 training frames) |
| Input per frame | 4 AV1 videos decoded on the CPU (agentview 256 px, wrist and 2 close-ups at 512 px), state 12, 50-step action chunk |
| Decoding cost | 36 ms per frame per data worker (measured, Ryzen 5 7235HS, PyAV) |
| GPU memory | 3.9 GB at micro-batch 4 (measured, RTX 3050); about 25-30 GB at 32 (estimated) |
| Disk | dataset 11 GB, Python environment ~10 GB, base models ~3 GB, checkpoints ~4 GB |
| Checkpoint size | 1.28 GB with optimizer state (resume), 0.87 GB model only (measured) |
| Earlier speed | first training: 13.7 h for 20,000 steps on an RTX 2000 Ada 8 GB; v3 was estimated at ~30 h there |

Two facts drive the choice of server:

- The model fits easily on all three GPUs, so VRAM above ~40 GB doesn't speed anything up.
- At 32 frames per step, video decoding needs about 1.2 s of CPU time per step. Only many CPU cores keep a fast GPU busy.

## 2. The three servers

| | Nebius H200 ("cosmos3-browser") | MassedCompute RTX Pro 6000 ("IsaacLabArena") | Crusoe L40S ("trakr-newton-locomotion-lab") |
|---|---|---|---|
| GPU | 1x H200 SXM, 141 GB HBM3e, 4.8 TB/s | 1x RTX Pro 6000 Blackwell, 96 GB GDDR7 | 1x L40S, 48 GB GDDR6, 864 GB/s |
| bf16 tensor compute (dense) | ~990 TFLOPS | roughly half an H200 | ~360 TFLOPS |
| vCPU / RAM | 16 / 200 GiB | 16 / 192 GB | 8 / 147 GB |
| Disk | 256 GiB (editable) | 750 GB | 256 GiB |
| Listed price | $6.52/h | $2.63/h | $1.77/h |
| Stop/start | (no warning shown) | **No stop/start**: deleting it deletes the disk | (no warning shown) |
| Interface | JupyterLab in the browser; needs NGC_API_KEY + HF_TOKEN | VNC desktop; VNC_PASSWORD + HF_TOKEN | VNC desktop |
| Graphics (MuJoCo rendering, video encoding) | No video encoder; EGL rendering not tested here | Yes (RT cores, NVENC) | Yes (RT cores, NVENC) |
| PyTorch build | cu126 (as tested) | **needs cu128** (Blackwell); the scripts now pick it automatically | cu126 |
| Est. time for 40,000 steps | **~2.5-3.5 h** | ~3.5-5 h | ~5-7 h (8 vCPU limits the data) |

All three have a single GPU, so NVLink or multi-GPU bandwidth doesn't matter. DDP would not help.

The time estimates scale the measured decode cost and the RTX 2000 Ada speed by core counts and tensor throughput. Treat them as ±50 %: the training prints the real `s/step` and hours left after the first 50 steps.

### Recommendation

1. **Train on the H200.** It has the most compute and 16 vCPUs to feed it, and it runs the tested CUDA 12.6 build unchanged. A full run takes an afternoon instead of 30 hours, which makes several experiments possible.
2. **Use the RTX Pro 6000 or the L40S for the simulator:** live tests of the checkpoints as the H200 produces them, new recordings (DAgger, more data), and demo videos. They are graphics GPUs with video encoders and come with a desktop. MuJoCo rendering on the H200 is untested.
3. If the hours are paid from limited credits: one run costs roughly $16-23 on the H200, $9-13 on the RTX Pro 6000 and $9-12 on the L40S. The H200 is the fastest, not the cheapest.

Before deploying the H200 launchable:
- You need an NGC API key (free NGC account) and a Hugging Face token with write access.
- After it starts, run `nvidia-smi` and check that nothing from the Cosmos workshop already holds GPU memory.

## 3. How the pieces fit together

```
 your laptop                 Hugging Face Hub (private)               NVIDIA server(s)
 ───────────                 ──────────────────────────               ────────────────
 code ── git push ──► GitHub ─────────────── git clone ──────────────► H200: training
 dataset + eye weights ──► dataset repo  <you>/conveyor-v3-data ──pull-data──► (11 GB, minutes)
                             model repo  <you>/smolvla-conveyor-joint-v3 ◄── every checkpoint
                                  │   checkpoints/last  (full resume state, replaced each time)
                                  │   checkpoints/best, milestones/step_010000 ..., final/
                                  │   hub_state.json, history.json, joint_training_log.txt
 eval_joint ◄── pull-model ───────┴──────────── pull-model ─────────► RTX Pro 6000 / L40S: live tests, videos
```

- **Code:** GitHub. A server only needs `git clone`.
- **Data:** a private Hugging Face *dataset* repo. You upload the 11 GB once from home (resumable). Every new server downloads it at datacenter speed instead of you re-uploading it.
- **Checkpoints:** a private Hugging Face *model* repo, written by the training while it runs. If the server disappears, the newest checkpoint is at most one save interval old.
- **Progress:** `hub_state.json` (step, best validation, last validation numbers), `history.json` and the full log, all in the model repo. You can watch them from a browser or phone, or with `python -m vla_training.hub_sync status --repo ...`.
- **Versions:** one model repo per experiment (for example `-joint-v3`, `-joint-v3-60k`). Inside it are `milestones/step_*` every 10,000 steps, `best`, and `final`. Tag a finished repo (`hf repo tag create <repo> v3-final`) before you change anything.

## 4. Step by step

### Once, on your laptop

```bash
cd ~/unified-vla-quality-control
git add -A && git commit -m "..." && git push        # the code the servers will clone
export HF_TOKEN=hf_...                               # write token (huggingface.co/settings/tokens)
.venv/bin/python -m vla_training.hub_sync push-data --repo me-nabi/conveyor-v3-data
```

`push-data` uploads `lerobot_data/` and the eye-test weights to a private dataset repo. If your connection drops, run the same command again: it continues where it stopped. Never put the token in a file in the repo.

### On the H200 (JupyterLab → Terminal)

```bash
echo ${HF_TOKEN:+HF_TOKEN is set}            # the launchable parameter; else: export HF_TOKEN=hf_...
nvidia-smi                                   # H200 free? driver 560+?
git clone https://github.com/me-nabi/unified-vla-quality-control.git && cd unified-vla-quality-control
nohup bash vla_training/run_joint_training.sh \
      --hub-data me-nabi/conveyor-v3-data \
      --hub-repo me-nabi/smolvla-conveyor-joint-v3 > run.log 2>&1 &
tail -f run.log                              # Ctrl+C here only stops watching
```

The launcher:

1. installs Python 3.12 and the exact packages (~10 min; cu128 automatically on Blackwell)
2. pulls the dataset from the Hub and checks every file
3. downloads the base models
4. runs the 6-step self-check
5. trains, uploading each checkpoint in the background

`nohup` keeps it running when the browser tab closes.

To pause on purpose: `pkill -INT -f vla_training.train_joint`. It saves a checkpoint, uploads it and exits.

### If the server goes away

Deploy any of the three servers and run the **same commands**. The training downloads `checkpoints/last` and `checkpoints/best` from the Hub and continues at the saved step, with the same optimizer, learning-rate schedule and random-number state. This was tested on 2026-12-05: outputs wiped at step 4, resumed at step 4, finished at step 6.

### Live tests while it trains (RTX Pro 6000, L40S or your laptop)

```bash
git clone https://github.com/me-nabi/unified-vla-quality-control.git && cd unified-vla-quality-control
bash tools/setup_line_env.sh && source .venv/bin/activate
python -m vla_training.hub_sync pull-model --repo me-nabi/smolvla-conveyor-joint-v3 --path checkpoints/best
MUJOCO_GL=egl python -m vla_training.eval_joint --model training_output/hub/checkpoints/best --video 5
python -m vla_training.eval_joint --model training_output/hub/checkpoints/best --gripper-commit 0.3 -0.5 --ensemble
```

The same 50 scenes as the first training's 17/50 (`docs/joint_v1_results.json`), so the results compare scene by scene.

## 5. Checkpoints: what is saved when

| What | When | Where | Size |
|---|---|---|---|
| Full resume state (weights, LoRA, defect head, AdamW, scheduler, RNG, step) | every `--save-every` steps (2000), and on Ctrl+C / SIGINT | local `checkpoints/last` + Hub `checkpoints/last` | 1.28 GB |
| Best validation action loss | when it improves | local + Hub `checkpoints/best` | 0.87 GB |
| Milestone | every `--hub-milestone-every` steps (10,000) | Hub `milestones/step_NNNNNN` | 0.87 GB each |
| Final model | end | local `final/` + Hub `final/`, plus `report.json` | 0.87 GB |

- **How often to save:** at ~0.25 s/step, 2000 steps is ~8 minutes, so at most ~8 minutes of work can be lost. Each save also runs a validation. Use `--save-every 1000` if a server keeps vanishing.
- **Uploads never block training:** each one runs in a background thread with retries.
- **Hub storage stays small:** the repo history is squashed after every upload, so it holds about 6-7 GB, not 30+ GB (`--hub-no-squash` keeps every version). Add the 11 GB dataset repo and check the private-storage allowance on your Hugging Face plan.

## 6. Changes made for the cloud (2026-12-05)

- `vla_training/hub_sync.py` (new): the dataset push and pull, background checkpoint upload, and resume from the Hub.
- `train_joint.py`:
  - Hub options: `--hub-repo`, `--hub-milestone-every`, `--hub-no-squash`
  - `--video-backend` (PyAV by default; torchcodec where its FFmpeg libraries load)
  - the automatic micro-batch now tries up to the full effective batch (32), so a big GPU needs no gradient accumulation

  Training maths unchanged.
- `run_joint_training.py`: `--hub-data`; data workers scale to the CPUs (14 on 16 vCPUs, was capped at 8).
- `run_joint_training.sh`, `tools/setup_line_env.sh`: the CUDA build follows the GPU (cu126, or cu128 on Blackwell; `TORCH_CUDA` overrides).

## 7. Getting the best model, not just a fast one

- **First run: keep the v3 recipe as it is** (40k steps, batch 32, lr 1e-4, LoRA r8, grasp weight 2). It tests everything v3 changed against the first run's 17/50. Changing several things at once would leave you unable to tell what helped.
- **Then use the speed for experiments**, each in its own model repo:
  - more steps (`--steps 60000`, a new run: the cosine schedule is tied to the step count, so don't stretch a finished run)
  - effective batch 64 with lr 1.4e-4
  - LoRA on more vision layers (`--lora-layers 8`)

  Judge them by the live test, not the validation loss. The first run looked perfect offline and got 17/50 live.
- **Test-time settings cost no training:** `--gripper-commit 0.3 -0.5`, `--ensemble`, `--replan 5`.
- **The biggest lever is data: DAgger.** Run the trained model in the simulator, record the teacher's correct action wherever the model drifts, add it to the data and train again. A DAgger recorder still has to be written. The RTX Pro 6000 or L40S would record while the H200 trains.
- **For the robotics community:** publish the final model and the dataset (make the repos public, add a model card), with `eval_joint --video` clips of good and failed scenes, the 50-scene numbers next to the teacher's 46/50, and the code. A reproducible benchmark with an honest failure analysis is worth more than a single good video.
