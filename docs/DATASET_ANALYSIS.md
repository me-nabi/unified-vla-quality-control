# Dataset analysis: is the data good enough for a strong VLA?

Analysis of 2026-12-05. Every number below was measured on the files in this repo. The scene-level
statistics come from rebuilding all 702 line scenes from their seeds; each rebuild was checked
against the recorded pick sequence, and all 702 match.

## 0. What data exists

| Dataset | Status | Role |
|---|---|---|
| `lerobot_data/conveyor_v3` | **present, complete** (11 GB) | The only VLA training set |
| Eye-test close-up images | lost (2026-12-01); weights and report kept in `training_output/eyes/finetuned/` | Trained the vision encoder and defect head that train_joint starts from |
| Inspection-classifier renders | lost; metrics kept in `inspection_models/*.json` | Older two-stage pipeline (not used by the VLA) |
| First joint dataset `conveyor_line` (603 runs) | lost; numbers in `docs/joint_v1_results.json` | The 17/50 baseline |

So the question is about `conveyor_v3`. The two vision models were already trained on their own image sets, and their quality is known:
- eye test: defect recall 0.90 at 2.7 % false flags on held-out images
- the defect head inside the first joint model: 98 % of defect frames caught live

## 1. Structure and integrity

| Check | Result |
|---|---|
| Episodes / frames | 1302 / 634,806 (8.8 h of robot time at 20 Hz) |
| Sources | 702 full line runs (seeds 400000-400771) + 600 pick-only runs (500000-500712) |
| Format | LeRobot v3.0; 4 AV1 videos (agentview 256 px; wrist, pick_front, pick_back 512 px); state 12; action 8; defect_label, phase, recovery, source_seed |
| NaN / inf in state or action | 0 / 0 |
| Frame-index gaps, timestamp errors, metadata length mismatches | 0 / 0 / 0 |
| Video decoding | first and last frame of every episode, all 4 cameras (10,416 decodes): 0 failures, 0 blank, 0 frozen |
| Duplicate seeds | 0 (1302 unique) |
| Duplicate action sequences | 73, all in the 82 zero-defect runs (the belt just runs, so equal lengths give identical actions; the images differ). **Harmless; keep** |
| Duplicate start states | 0 (initial joint noise std 0.02 rad) |
| Belt stopped on a good bottle, or with nothing at the pick area | 0 of 1513 stops |
| Gripper command inconsistent with the phase | 0 frames |
| Belt command inconsistent with the phase | 1513 frames, all the deliberate last retreat frame (belt restarts as the arm leaves). By design |
| Defect label "none" in the middle of a pick | 664 frames (0.10 %) in 10 episodes; mostly the planned miss nudged the bottle out of the 2-10 cm pick window. Label technically correct, semantically odd. Minor |
| State outliers (> 6σ) | 257 frames: wrist and elbow joints near their limits during low grasps. Real poses; keep |
| Fast hand steps (> 2 cm per step) | 30,384 frames, all in approach / descend / lift / retreat (peak 0.63 m/s). Normal fast moves, not jumps |
| Action saturation (abs(a) = 1) | 0.02 % of frames |

**Quality verdict: clean.** Nothing is corrupted, missing or contradictory. No sample needs to be removed.

## 2. Distribution

**Phases** (share of frames):

| run | end | approach | descend | grasp | lift | transfer | lower | settle | release | retreat | pause |
|---|---|---|---|---|---|---|---|---|---|---|---|
| 42.9 % | 5.1 % | 8.5 % | 2.9 % | 9.9 % | 3.8 % | 7.8 % | 8.5 % | 2.6 % | 5.0 % | 2.3 % | 0.7 % |

- **Belt running, nothing to do:** 48 % of frames. train_joint samples them at weight 0.3.
- **Grasp-critical phases (approach to lift):** 25.1 %, weighted ×2.

**Picks:** 1513 in total.

| defect | line runs | pick-only runs | total |
|---|---|---|---|
| crack | 175 | 210 | 385 |
| low_fill | 240 | 73 | 313 |
| missing_cap | 223 | 76 | 299 |
| tilted_cap | 226 | 66 | 292 |
| dented | 49 | 175 | 224 |

- Picks per line run: 0 → 82, 1 → 327, 2 → 293. Pick-only runs: exactly 1 each.
- Attempts per pick: 1 → 1025, 2 → 468, 3 → 20.
- Pick duration (belt stop to belt run): median 202 steps (p5 182, p95 276, max 393).

**Frame labels:** none 56.3 %, good 13.8 %, crack 7.6 %, low_fill 6.1 %, missing_cap 5.9 %, tilted_cap 5.9 %, dented 4.4 %.

**Recovery:**
- 467 episodes contain a deliberate miss and retry.
- 30,014 frames (4.7 %) are the mis-aimed attempt itself, left out of the action loss.
- 95,275 frames are the recovery that follows.

**Scenes** (702 line runs, rebuilt from their seeds):

| design | bottles | crack | dented | low_fill | missing_cap | tilted_cap |
|---|---|---|---|---|---|---|
| glass_250 | 1112 | 74 | 0 | 80 | 61 | 64 |
| glass_330 | 705 | 46 | 0 | 45 | 43 | 53 |
| glass_500 | 808 | 55 | 0 | 53 | 56 | 52 |
| pet_330 | 885 | 0 | 49 | 62 | 63 | 57 |

- Distinct designs per scene: 1 → 4, 2 → 151, 3 → 388, 4 → 159.
- Defect position in the line: uniform (166-195 per slot).
- 293 runs have 2 defects; in 109 of them the two defects are neighbours, 13 cm apart.

**Split** (as train_joint does it, every 20th episode held out):
- train: 1236 episodes / 602,527 frames
- validation: 66 episodes (36 line, 30 pick) / 32,279 frames
- the split is by episode, with no leakage
- the dataset has no test split; the live test (seeds 300000+, never recorded) is the test

**Compared with the data of the first model (17/50 live):**

| | first model (`conveyor_line`) | v3 |
|---|---|---|
| Runs / frames | 603 / 352,057 | 1302 / 634,806 (×1.8) |
| Picks | ~700 | 1513 (×2.2) |
| Cracked / dented picks | 120 / 61 | 385 / 224 (×3.2 / ×3.7) |
| Grasp-critical share | 13 % | 25 % |
| Recovery examples | 0 | 467 episodes |
| Wrist camera | 256 px, fingers out of view | 512 px, tilted, fingertips in view |
| State | 8 (joints) | 12 (+ hand position, finger opening) |

## 3. What the data does *not* cover (measured gaps)

| Gap | Evidence | Why it matters |
|---|---|---|
| **Recovery only from one kind of miss** | All 465 planned misses land 4-11 cm (median 6.9 cm) *downstream* of the bottle (every one within ±45° of the −x direction); sideways ±3 cm. None within 4 cm, none upstream, none too high or too low, none after a slip or a drop | The first model's live failures were near-misses that compounded: hand ending a little beside the bottle (15 stalls), grasp missed then the belt restarted (12), drops (3). The recovery data shows a different, easier situation |
| **No data from the policy's own mistakes** | Every frame is the scripted teacher's state distribution (privileged positions, smooth paths). Runs with a knocked-over or lying bottle were thrown away | The core failure of behaviour cloning. The first run looked perfect offline (belt 99 %, defects 100 %) and got 17/50 live |
| **Almost no layout variation** | Sideways bottle position ±1 cm (std 4 mm); reject box ±1 cm; belt speed always 5 cm/s; always 5 bottles in fixed slots 13 cm apart (±1.5 cm); never more than 2 defects | Any change of layout is out of distribution, so robustness claims can't be made |
| **No environment variation** | Lighting, floor, belt, backdrop and camera poses fixed in code. First-frame brightness across 1302 episodes: agentview std 0.006 (mean 0.155), wrist 0.005; close-ups 0.02 (bottles only) | Zero-shot to any new scene is not supported; the model can lean on exact pixels |
| **One instruction** | 1 task string for all 634,806 frames | Language is a constant input. The model is a visuomotor policy with a fixed prompt, not language-conditioned. No language generalization is possible or testable |
| **One task** | Inspect and reject; one definition of "defective" | No "unseen task" can be tested |
| **Few objects** | 4 bottle designs; defect type tied to material (crack only glass, dented only PET, physically realistic) | Unseen-object tests need new designs; "dented" can be recognised from the design alone |

What is **not** a gap:
- quantity for the current task (2× the picks of the first run)
- class balance (each defect has 224-385 picks)
- label quality
- consistency (one deterministic teacher, smooth actions, 0 contradictions)

More of the same kind of data is unlikely to be the most effective improvement.

## 4. Is it sufficient?

- **For training v3 now: yes.** It is clean, balanced and directly targets the first run's failures (2× picks, 3-4× rare defects, recovery data, sharper wrist view, hand position in the state). Nothing must change before the H200 run.
- **For "reliable execution": probably not on its own.** The narrow recovery data and the missing on-policy data are exactly the first run's failure modes. The v3 live result will show how much is left.
- **For zero-shot generalization: no.** There is one scene, one instruction, one task and four objects, so generalization can't be claimed or even measured with this data.

## 5. Recommendations

### Essential (before the first H200 run)

1. **Train on `conveyor_v3` unchanged.** Remove nothing: the duplicates are harmless and nothing is corrupted. Freeze it as version v3.0 in the Hugging Face dataset repo (`hub_sync push-data`), so every later dataset is a measurable change from it.
2. **Make the live test big enough to measure progress.**
   - 50 scenes gives about ±13 points of 95 % uncertainty at 34 %, so +10 points can't be told from noise.
   - Use **200 scenes** (seeds 300000-300199) for every model, and run the teacher on the same seeds: `eval_joint --scenes 200` and `--teacher --scenes 200`.
   - That takes about 2 h per model on a graphics GPU (≈ 35 s per scene measured).
   - Keep the first 50 for the direct comparison with 17/50.
3. **Fix the zero-shot test sets now, before any new data exists.** Nothing generated for them may ever be used for training. See section 7.

### Recommended (largest expected gains first)

| # | Improvement | Targets | Amount | Cost |
|---|---|---|---|---|
| R1 | **DAgger:** run the trained v3 model in the simulator; wherever it drifts (hand > 1.5 cm from the teacher's path, belt decision wrong, bottle missed), record the teacher's correct action from that exact state and continue with the teacher | The 27/33 grasp and belt-restart failures; behaviour-cloning drift in general | 2-3 rounds of ~400 line runs each (+30 % per round); retrain from v3 each round | A DAgger recorder has to be written (recorder + eval_joint already contain all the parts); ~1 h recording per round on a graphics GPU, ~3 h training on the H200 |
| R2 | **Near-miss recovery:** misses of 1-4 cm in all directions (±x, ±y), aim 1-2 cm too high or too low, slips during lift (open briefly), and a dropped-in-transit retry. Keep "never restart the belt until the defect is in the box" | Stall (15) and pass (12) | ~400 extra picks (pick-only runs, 12-17 s each to record); replace about half of the far misses | Small change to `record_line_v3.py` (miss sampler) |
| R3 | **Layout variation:** sideways offset ±4 cm, spacing 9-20 cm, belt speed 3-7 cm/s, reject box ±4 cm, 3 defects, two defects back to back | Robustness; makes the benchmark's harder settings trainable | ~300 line runs | Belt speed is already a parameter; offset, spacing and box position need wider spawn regions (the box varies ±1 cm today) |
| R4 | **Language-conditioned tasks:** the same line with different rules, e.g. "reject only bottles with cap defects", "reject only cracked bottles", "reject every glass bottle", "let everything pass", "stop the belt at the next bottle". Plus 10-20 paraphrases per instruction | Turns the model into a real VLA: the instruction changes the behaviour, and new combinations can be tested zero-shot | ~300 runs per rule × 4-5 rules (~1500 runs, ~0.6 M frames, doubles the data) | The teacher only needs a different "which bottles to reject" set; the converter writes the task per episode |
| R5 | **Visual randomization:** light intensity, colour and direction; belt, floor and wall textures; camera pose jitter (±2 cm, ±3°). Plus training-time colour jitter (brightness, contrast, hue; no crops, since positions matter for grasping) | Robustness to scene changes; the basis for any "unseen environment" claim | Apply to all new data from R1-R4 (~50 % randomized) | Environment change + an image-transform option in train_joint |

Order: train v3 → 200-scene test → R1 + R2 (reliability) → R3 + R5 (robustness) → R4 (language).
R1 and R2 attack what the evidence says limits the model now. R3-R5 add what is needed to claim generalization.

### Optional (later)

- **New bottle designs** (shape, size, colour) for training variety. Keep at least one for testing only.
- **Distractors on the belt:** cans and boxes that must pass untouched.
- **Relabel the 664 "none" frames** to the class of the bottle being picked. Trim long idle tails, which saves decode time but changes little.
- **Real-world data:** not possible without a robot. Stay in simulation and say so clearly. With a robot later, R5 plus a small real fine-tuning set is the usual path.
- **Simply more v3-style data:** only if the 200-scene test shows the model is still data-limited on in-distribution scenes after R1 and R2.

## 6. Expected benefits

These are the expected direction and size, to be confirmed by the 200-scene test. They are not promises.

| Change | Expected effect |
|---|---|
| v3 as is | Fewer grasp stalls and misses than 17/50 (2× picks, recovery, better wrist view and state); detection already ≥ 98 % |
| R1 DAgger | The standard fix for compounding error; usually the largest single jump for a scripted-teacher BC policy |
| R2 near-miss recovery | Converts "stuck beside the bottle" into retries; fewer belt restarts with the defect still on the line |
| R3 layout | Holds performance when positions and speeds change; without it, expect sharp drops off-distribution |
| R4 language | New capability (rule-following, instruction zero-shot); in-distribution success unchanged or slightly lower |
| R5 visual | Holds performance under lighting and texture changes; without it, expect large drops |

## 7. Zero-shot evaluation plan

Define these test sets now. Each is a seed range plus settings that the training data never contains.

| Axis | Test set | Needs |
|---|---|---|
| Unseen layout | Sideways offsets ±4 cm, belt 3 and 7 cm/s, spacing 9 cm, 3 defects | R3 env options (eval only) |
| Unseen environment | 3 held-out lighting setups, 2 held-out belt/floor textures, camera jitter | R5 env options (eval only) |
| Unseen object | 1 held-out bottle design (never in training) | `tools/make_inspection_bottle.py` |
| Unseen instruction wording | 10 held-out paraphrases of each trained rule | R4 |
| Unseen task combination | Train "reject cap defects" and "reject cracks" separately; test "reject cap defects and cracks" | R4 |
| Unseen defect severity | Milder versions of each defect (thinner crack, slighter tilt, smaller fill drop) | defect-parameter option in `inspection_defects.py` (eval only) |

Report every set next to the in-distribution score and the teacher's score on the same seeds. "In-distribution 80 %, unseen layout 60 %, unseen lighting 30 %" is an honest, useful result for the community. A single success number is not.

## 8. Preparing the final training dataset

1. **v3.0:** `conveyor_v3` as is (done).
2. **New sources:** record into new folders (`dagger_r1`, `recovery_near`, `layout_v4`, `rules_v4`). Never overwrite.
3. **Convert:** `convert_line_v3.py --sources line_v3 pick_v3 dagger_r1 ... --out lerobot_data/conveyor_v4`.
   - Per-episode task strings will be needed for R4: a small converter change.
   - Keep the episode-level validation split, and check each source appears in validation.
4. **Sampling:** keep the idle 0.3 / grasp 2.0 weights. Weight DAgger and recovery data up (e.g. 1.5) in the first round.
5. **Training length:** time depends on steps, not dataset size. On the H200, 40k steps take about 3 h whatever the size. For a 2× dataset, use 60-80k steps (about 2 passes, as now).
6. **Where to record:** recording is CPU simulation plus rendering, about 25 s per line run per worker. Record on a graphics GPU (laptop, L40S or RTX Pro 6000) while the H200 trains. Don't spend H200 time on it.
7. **Versioning:** each dataset version is its own Hugging Face dataset repo or tag, and each model repo names the dataset version it used.
