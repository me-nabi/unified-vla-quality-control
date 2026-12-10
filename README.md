# Unified VLA for Industrial Quality Control: <sub>Perception, Detection, Decision and Manipulation in One Network</sub>

**One vision-language-action model runs a whole quality-control station on a simulated bottling line.** It watches four cameras, decides which bottles are defective, stops the conveyor belt, picks the bad bottle, and places it in the reject box. When it misses a grasp, it notices and tries again. No separate detector, no scripted motion: a single [SmolVLA](https://huggingface.co/papers/2506.01844) does all of it, in one forward pass.

<p align="center">
  <img src="docs/media/teaser.gif" width="420" alt="The robot misses its first grasp on a bottle with a missing cap, sees the miss, grasps again and puts the bottle in the reject box. The on-screen banner shows the defect, the reason and the model's confidence."><br>
  <em>Above: the first grasp misses, the model sees it and re-grasps. Everything the arm and belt do here comes from the model.</em>
</p>

Built on **[LIBERO](https://github.com/Lifelong-Robot-Learning/LIBERO)** (robosuite + MuJoCo) and **[LeRobot](https://github.com/huggingface/lerobot)**. Simulation only: the robot, the bottles and the line are all simulated.

**Model:** [🤗 me-nabi/unified-vla-quality-control](https://huggingface.co/me-nabi/unified-vla-quality-control) (the final v4 weights; see [Use the trained model](#use-the-trained-model)).  
**Dataset:** [🤗 me-nabi/conveyor-v4-data](https://huggingface.co/datasets/me-nabi/conveyor-v4-data) (3,102 runs, 1.41 M frames, LeRobot format; the data this model was trained on).

## Results

Live test on **200 scenes the model never saw** (seeds 300000–300199, same scenes for every model). The model drives the line alone from start to end: belt, detection, picking and placing.

| | **v4 (current)** | v3 | scripted teacher |
|---|---|---|---|
| Scenes completely right | **174 / 200 (87 %)** | 143 / 200 (72 %) | 199 / 200 |
| Defective bottles rejected | **263 / 274 (96 %)** | 203 / 274 (74 %) | 273 / 274 |
| Scenes with 2 defective bottles right | **81 / 94** | 53 / 94 | 93 / 94 |
| Defect frames recognised live (type right) | **99.8 %** (97.7 %) | 95.5 % (92.7 %) | |
| Median hand-to-bottle distance at grasp | **0.7 cm** | 4.7 cm | |
| Gripper closings that hold the bottle 1 s later | **62 %** | 36 % | |
| Good bottles wrongly rejected | 21 / 726 *(worse)* | 4 / 726 | 0 / 726 |

<p align="center"><img src="docs/media/results.jpg" width="380" alt="Results card: v4 vs v3 bars for the four headline numbers"></p>

**What improved in v4:** the grasp (median error 4.7 → 0.7 cm), scenes with two defective bottles (53 → 81 of 94), and recovery from a missed grasp, learned from demonstrations with planned mistakes.

**What got worse:** good bottles are flagged more often live (16.7 % of good-bottle frames, v3: 3.1 %), and 15 of the 26 failed scenes are a good bottle put in the box. The validation frames did not show this (1.0 % false flags), so it appears only in live scenes. Without those false picks v4 would be at 189 / 200. More varied good-bottle data is the next step. Details: [docs/DATASET_V4.md](docs/DATASET_V4.md#result-v4-live-test-2026-12-07-laptop-rtx-3050).

## How it works

<p align="center"><img src="docs/media/architecture.svg" width="100%" alt="System architecture. Runtime loop: the simulated line (LIBERO, robosuite, MuJoCo) gives four camera images, the 12-number robot state and the instruction to SmolVLA (450 M parameters): SigLIP vision encoder with LoRA, connector, SmolVLM2 language model with 16 layers, and a flow-matching action expert. It outputs a 50 x 8 action chunk (arm end-effector deltas, gripper, belt run/stop) that a 20 Hz controller executes, and a defect head names the defect. Training: scripted teacher, quality gate, LeRobot dataset v4 (3,102 runs, 1.41 M frames), training on one H100, Hugging Face Hub."></p>

- **Inputs:** four cameras (an overhead view, a tilted wrist camera with the fingertips in view, and two close-ups of the pick area), 12 numbers of robot state (7 joints, finger joint, hand position, finger opening), and one fixed instruction: *"inspect the bottles on the conveyor and put every defective bottle in the reject box"*.
- **Outputs:** 50 future actions of 8 numbers each: the arm's end-effector motion (through an operational-space controller), the gripper, and **the belt command**. A small defect head reads the close-up camera tokens and names what is at the pick area. The model re-plans every 10 control steps (20 Hz control).
- **The line:** juice bottles of four designs (glass 250/330/500 ml, PET 330 ml) ride a conveyor past a Franka Panda arm in a simulated warehouse. Which bottles are defective, and how, is random in every scene: missing cap, tilted cap, low fill, hairline crack or dent, from obvious to subtle. MuJoCo has no moving surfaces, so the belt is a friction-limited drive force on each bottle ([details](#the-simulation)).

### Training

| | |
|---|---|
| Start | [me-nabi/smolvla-libero-100k-final](https://huggingface.co/me-nabi/smolvla-libero-100k-final) (SmolVLA fine-tuned on LIBERO), with its vision encoder and connector replaced by an "eye test" fine-tune ([`vla_training/train_eyes.py`](vla_training/train_eyes.py)) that catches 99.3 % of the line's defects |
| Trained | 103.7 M of 450 M parameters: action expert and its projections, defect head, LoRA rank 8 on the last 4 vision layers. Vision encoder and connector frozen |
| Loss | flow-matching action loss + 0.2 × defect cross-entropy. Idle frames down-weighted (0.3), grasp moments up-weighted (2.0) |
| Data | **3,102 demonstration runs, 1.41 M frames** (dataset v4: v3's 1,302 runs + 1,800 targeted v4 runs), on the Hub as [me-nabi/conveyor-v4-data](https://huggingface.co/datasets/me-nabi/conveyor-v4-data) |
| Compute | 80,000 steps, batch 32, one H100, about 9 hours. Best step 74,000 |

**Demonstrations with planned mistakes.** A scripted teacher with full knowledge of the scene records the demonstrations. 600 of them contain a deliberate mistake (the grasp aimed 2.5–4.5 cm beside the bottle, or closing above the cap) followed by the correct recovery. The mistake's frames are left out of the loss; the recovery is learned. Another 400 push the arm 2–4 cm off course and record the teacher's correction. That is where the re-grasp in the video comes from. The rest of v4 adds two-defect scenes, crowded belts, shifted layouts, and lighting/colour/camera randomization in half the runs. Every run passes a quality gate ([`data_collection/validate_v4.py`](data_collection/validate_v4.py)) before it is kept. Full description: [docs/DATASET_V4.md](docs/DATASET_V4.md).

### Edge cases in the video

| Edge case | What happens |
|---|---|
| Missed grasp | The fingers close on nothing; the model sees the empty grip, re-aims and picks the bottle |
| Two defects back to back | The belt stops for a tilted cap; seconds after that bottle is in the box, a cracked one arrives and is caught too |
| Subtle defects | A hairline crack in clear glass (96 % confident) and a small dent in the bottle body |
| All good bottles | Every bottle is checked and let through; the belt never stops |

## Use the trained model

The weights are on the Hugging Face Hub (889 MB, too large for git):

```bash
bash tools/setup_line_env.sh          # once: ./.venv with Python 3.12, torch, lerobot 0.6.1, MuJoCo, robosuite
source .venv/bin/activate
export MUJOCO_GL=egl                  # headless rendering

hf download me-nabi/unified-vla-quality-control --local-dir models/joint_v4

# live test: the model runs the line alone on new scenes
python -m vla_training.eval_joint --model models/joint_v4 --scenes 20 --video 3
python -m vla_training.eval_joint --model models/joint_v4 --scenes 200 --noise-seed 0   # the table above
python -m vla_training.eval_joint --teacher --scenes 200                                # the scripted teacher
```

`eval_joint` writes `results.json` (per scene: success, cause of failure, defects caught, grasp attempts) and, with `--video n`, a video of the first *n* scenes with all four cameras. It runs on a 6 GB laptop GPU (RTX 3050). A scene takes about 45 s.

## Reproduce the dataset and training

To train without recording, download the finished dataset: `hf download me-nabi/conveyor-v4-data --repo-type dataset --local-dir .` (about 24.5 GB; it lands in `lerobot_data/conveyor_v4/`). To record it yourself:

```bash
# v3 base data: whole-line runs and pick-only runs from the scripted teacher
python -m data_collection.record_line_v3 --mode line --episodes 702 --workers 3
python -m data_collection.record_line_v3 --mode pick --episodes 600 --workers 3
python -m data_collection.convert_line_v3                         # -> lerobot_data/conveyor_v3

# v4 additions (A-E), each run checked by the quality gate, then converted and merged
python -m data_collection.record_line_v4 --all --workers 3
python -m data_collection.build_v4                                # -> lerobot_data/conveyor_v4

# train (the H100 run used --steps 80000); --hub-repo keeps every checkpoint on the Hub
python -m vla_training.train_joint --dataset lerobot_data/conveyor_v4 --out training_output/joint_v4 --steps 80000
```

Cloud training (dataset in from the Hub, checkpoints out, resume on any server): [docs/CLOUD_TRAINING.md](docs/CLOUD_TRAINING.md).

## Repository layout

| Path | What it is |
|---|---|
| [`vla_training/`](vla_training/) | [`train_joint.py`](vla_training/train_joint.py) (the one-model training), [`eval_joint.py`](vla_training/eval_joint.py) (live test), [`train_eyes.py`](vla_training/train_eyes.py) (vision pre-training for defects), [`hub_sync.py`](vla_training/hub_sync.py) (Hub up/download, resume) and the run scripts for a training server |
| [`data_collection/`](data_collection/) | [`line_v3.py`](data_collection/line_v3.py) (cameras, state, labels: what the line looks like to the model), the v3 and v4 recorders, the quality gate and the converters to LeRobot datasets |
| [`scripted_pick.py`](scripted_pick.py) | The scripted teacher's pick-and-place: minimum-jerk moves, planned misses and corrections |
| [`pipeline_demo.py`](pipeline_demo.py), [`inspection/`](inspection/) | The line itself (reset, belt, bookkeeping) and the first project stage: a separate ResNet-18 inspection station + scripted robot ([below](#project-history)) |
| [`libero/`](libero/) | LIBERO with this project's environment: [`conveyor_belt_manipulation.py`](libero/libero/envs/problems/conveyor_belt_manipulation.py) (belt physics, cameras, success check), [`inspection_defects.py`](libero/libero/envs/inspection_defects.py) (defects and harmless variation), the belt arena and warehouse props |
| [`tools/`](tools/) | Bottle and texture generators, the environment setup, and the training-package builder |
| [`docs/`](docs/) | [DATASET_V4.md](docs/DATASET_V4.md) (data, quality gate, v3/v4 results), [DATASET_ANALYSIS.md](docs/DATASET_ANALYSIS.md) (v3 gaps and the data plan), [CLOUD_TRAINING.md](docs/CLOUD_TRAINING.md) |

## The simulation

- **Bottles.** [`tools/make_inspection_bottle.py`](tools/make_inspection_bottle.py) generates the bottle meshes, labels and XML. At every reset the defects are drawn at random, and every bottle, good or bad, also gets harmless variation the model must not confuse with a defect: air bubbles, condensation, a shifted label, and fill level, juice colour and glass tint within spec.
- **Conveyor physics.** MuJoCo has no moving surfaces, so the belts are static, near-frictionless geoms. Each bottle touching a belt is pulled towards the local belt velocity by a force at its centre of mass, capped at what friction could transmit. A blocked bottle slips instead of being shoved over, and a stopped belt holds bottles in place.
- **Scene.** A warehouse with pallet racking, pallets, a fenced robot cell and signage, kept out of the pick cameras' view. v4 randomizes lighting, colours and the overhead camera pose in half the runs.

## Project history

1. **Inspection station + scripted robot.** A ResNet-18 classifier on two inspection cameras decides, and a scripted arm removes flagged bottles: 99.6 % test accuracy, 20 / 20 line episodes right with the scripted robot. The line runs with ground-truth decisions via `python pipeline_demo.py --oracle`; the classifier is retrained with `python -m inspection.generate_dataset` + `python -m inspection.train` (its metrics are in [`inspection_models/`](inspection_models/)).
2. **First joint VLA (v1).** One SmolVLA for belt, detection and pick: 17 / 50 scenes right.
3. **v3.** New teacher with smooth moves and miss-and-retry demonstrations, 1,302 runs: 143 / 200 (72 %).
4. **v4.** Targeted data for v3's failures (two-defect scenes, planned mistakes, corrections, layouts, randomization), 3,102 runs: **174 / 200 (87 %)**.

## Limitations

- **Simulation only.** The model has never seen a real bottle or a real robot. Real images, or much broader randomization, would be needed before it means anything on a real line.
- **False alarms on good bottles** (see [Results](#results)): the main open problem of v4.
- **Sampling noise.** SmolVLA samples its plans from noise, so one scene can end differently run to run; `--noise-seed` makes a test repeatable.
- **Fixed instruction.** The language input is always the same sentence; the model is not tested on other instructions.

### Roadmap
- [x] Scripted line with a vision inspection station trained on simulated images
- [x] One SmolVLA for belt control, defect detection and pick-and-place
- [x] Recovery from missed grasps, learned from demonstrations with planned mistakes
- [x] Final model and training dataset on the Hugging Face Hub
- [ ] Fewer false alarms on good bottles (more varied good-bottle data, live hard-negative mining)
- [ ] Broader randomization and a real-image test set

## Credits

This project builds directly on the work of others:

- **[LIBERO](https://github.com/Lifelong-Robot-Learning/LIBERO)** by Bo Liu, Yifeng Zhu, Chongkai Gao, Yihao Feng, Qiang Liu, Yuke Zhu and Peter Stone. The `libero/` package, its environments, assets and tooling come from LIBERO; its original README, benchmarks, datasets and scripts are in [the upstream repository](https://github.com/Lifelong-Robot-Learning/LIBERO).
- **[SmolVLA](https://huggingface.co/papers/2506.01844)** and **[LeRobot](https://github.com/huggingface/lerobot)** by Hugging Face: the policy architecture and the training and dataset framework.
- **[ResNet](https://arxiv.org/abs/1512.03385)** (He et al.), via [torchvision](https://github.com/pytorch/vision): the first-stage inspection classifier.
- **[robosuite](https://github.com/ARISE-Initiative/robosuite)** and **[MuJoCo](https://mujoco.org/)**: the robot simulation framework and physics engine.

## Citations

If you use this work, please cite the projects it builds on:

```bibtex
@article{liu2023libero,
  title={LIBERO: Benchmarking Knowledge Transfer for Lifelong Robot Learning},
  author={Liu, Bo and Zhu, Yifeng and Gao, Chongkai and Feng, Yihao and Liu, Qiang and Zhu, Yuke and Stone, Peter},
  journal={arXiv preprint arXiv:2306.03310},
  year={2023}
}

@article{shukor2025smolvla,
  title={SmolVLA: A Vision-Language-Action Model for Affordable and Efficient Robotics},
  author={Shukor, Mustafa and others},
  journal={arXiv preprint arXiv:2506.01844},
  year={2025}
}

@misc{cadene2024lerobot,
  author={Cadene, Remi and Alibert, Simon and Soare, Alexander and Gallouedec, Quentin and Zouitine, Adil and Palma, Steven and Kooijmans, Pepijn and Aractingi, Michel and Shukor, Mustafa and Aubakirova, Dana and Russi, Martino and Capuano, Francesco and Pascal, Caroline and Choghari, Jade and Moss, Jess and Wolf, Thomas},
  title={LeRobot: State-of-the-art Machine Learning for Real-World Robotics in Pytorch},
  howpublished={\url{https://github.com/huggingface/lerobot}},
  year={2024}
}

@article{zhu2020robosuite,
  title={robosuite: A Modular Simulation Framework and Benchmark for Robot Learning},
  author={Zhu, Yuke and Wong, Josiah and Mandlekar, Ajay and Mart{\'i}n-Mart{\'i}n, Roberto and others},
  journal={arXiv preprint arXiv:2009.12293},
  year={2020}
}

@inproceedings{he2016resnet,
  title={Deep Residual Learning for Image Recognition},
  author={He, Kaiming and Zhang, Xiangyu and Ren, Shaoqing and Sun, Jian},
  booktitle={IEEE Conference on Computer Vision and Pattern Recognition (CVPR)},
  pages={770--778},
  year={2016}
}

@inproceedings{todorov2012mujoco,
  title={MuJoCo: A physics engine for model-based control},
  author={Todorov, Emanuel and Erez, Tom and Tassa, Yuval},
  booktitle={2012 IEEE/RSJ International Conference on Intelligent Robots and Systems},
  pages={5026--5033},
  year={2012}
}
```

## License

MIT. See [LICENSE](LICENSE). The original LIBERO code is © its authors under the MIT license, and that notice is kept in `LICENSE`.
