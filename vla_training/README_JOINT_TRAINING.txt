SmolVLA JOINT TRAINING v3 - the one model for the whole conveyor line
====================================================================

What it does: trains ONE SmolVLA that watches the line (front camera, the new tilted wrist
camera and the two close-up cameras at the pick area), stops the belt for defective bottles,
picks them into the reject box, restarts the belt, and says what defect it sees.

New in v3 (compared with the first training):
  * new, clean dataset: 1302 recorded runs, 635,000 frames, 1513 picks (2x), every run checked
    (no bottle tipped or dropped into the box, nothing knocked over), smooth teacher motion
  * 488 recovery examples: the first grasp misses, the robot lifts, looks again and retries
  * many more rare defects (crack 385, dented 224 picks), tilted wrist camera (fingers in view)
  * the robot state also has the hand position and the finger opening (12 values)
  * the vision encoder learns too (small LoRA adapters), grasp moments are shown more often,
    and it trains for 40,000 steps instead of 20,000

1. Extract vla_joint_train_v3.zip. You get one folder, vla_joint_train_v3.
   The disk needs about 30 GB free AFTER extracting (dataset 11 GB is inside the folder;
   Python + PyTorch ~7 GB; models, checkpoints and results ~10 GB). The script checks this.
   You can delete the zip once it is extracted.

   Saves downloads: if the folder of the FIRST training (vla_joint_train) is still there, move
   its .uv, .venv and .hf_home folders into vla_joint_train_v3 before starting. The script
   checks every version and only reinstalls if something does not match exactly.

2. You need: the NVIDIA driver (version 560 or newer) and internet for the first run.
   You do NOT need to install Python or anything else: the script installs its own copies
   inside the folder, at exactly the versions it was tested with (the same as last time):
       uv 0.11.19, Python 3.12.0, torch 2.11.0 + torchvision 0.26.0 (CUDA 12.6),
       lerobot 0.6.1, transformers 5.5.4, and every other package pinned in
       vla_training/requirements_joint.txt (then "uv pip check" confirms they fit together)
   Nothing is installed outside the folder and nothing on the system is changed.

3. Start it (one command):
     Linux:    bash vla_joint_train_v3/vla_training/run_joint_training.sh
     Windows:  open vla_joint_train_v3\vla_training and double-click run_joint_training.bat

   First time: installs everything into vla_joint_train_v3/.venv (5-10 minutes), downloads
   SmolVLA (~3 GB, into vla_joint_train_v3/.hf_home). Then:
     * checks: Python and package versions, GPU, disk space, every dataset file
     * self-check (a few minutes): trains 6 steps, saves a checkpoint, reloads it, validates
     * the real training: 40,000 steps of 32 frames, about 30 hours on the RTX 2000 Ada
       (estimated from the first training's speed + a test of the new parts; the progress
       lines show the real time left). Add --steps 30000 for about 22 hours.
       Keep the laptop plugged in and stop it from sleeping. If the GPU runs out of memory,
       it restarts by itself with a smaller batch and continues from the last checkpoint.

4. Stopped for any reason (Ctrl+C, crash, power cut, laptop needed)? Start the same command
   again. It continues from the last checkpoint (one is saved every 2000 steps; Ctrl+C saves
   one right away).

5. At the end it packs the results into ONE file:
     vla_joint_train_v3/joint_v3_training_results.zip   (about 1 GB)
   Copy that file back to your own computer. It holds the trained SmolVLA (pretrained_model
   + lora.pt), the defect head, the report, the training history and the log.

Options (add after the script name):   --steps 30000   shorter training
                                       --check-only    only the checks and the self-check
                                       --skip-check    skip the self-check
                                       --no-resume     start the training from the beginning
A full log is written to vla_joint_train_v3/joint_training_log.txt.
