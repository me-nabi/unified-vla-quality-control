# v4 recordings: targeted, validated additions to conveyor_v3

Recorded from 2026-12-06 on the laptop while the H200 trains v3. Plan: `docs/DATASET_ANALYSIS.md`
("what to add", rows A-F). Code: `data_collection/record_line_v4.py` (recorder),
`data_collection/validate_v4.py` (quality gate), new opt-in teacher options in `scripted_pick.py`.

## What is recorded

| | Folder | Runs | Seeds | What it adds | Fixes (first model's live failures) |
|---|---|---|---|---|---|
| A | `recordings/v4_hard` | 300 line | 600000+ | 2 defects per run, glass_500 3x as likely to be the defective one | 2-defect scenes (3/23), the scenes the v3 teacher threw away |
| B | `recordings/v4_nearmiss` | 600 pick | 700000+ | One deliberate mistake, then the correct recovery with the belt kept stopped (see below) | Stalls beside the bottle (15), belt restarted after a miss (12) |
| C | `recordings/v4_corrected` | 400 pick | 800000+ | The arm is pushed 2-4 cm off course (smooth pulses) during the approach and the start of the descent; the labels are the teacher's clean correction | Small errors that add up (the closest thing to DAgger without a model) |
| D | `recordings/v4_crowded` | 200 line | 900000+ | Bottles 8-10 cm apart (v3: 13 cm), 2 defects | Picked a good bottle (2) |
| E | `recordings/v4_layout` | 300 line | 1000000+ | Bottles off-centre up to 4 cm, belt 3-7 cm/s, box moved up to 4 cm | Robustness: every layout change was unseen |
| F | (in all of the above) | 50 % of runs | | Light intensity, colour and position; floor, wall, belt and frame tint; agentview camera +-2 cm, +-3 deg (box and pick area always fully in view). Inspection lights and close-up cameras fixed | Robustness to scene changes |

1,800 runs, 774,480 frames (conveyor_v3: 1,302 runs, 634,806 frames). The merged conveyor_v4 has about 1.41 M frames.

**B in detail.** Each run has one planned mistake:
- *beside* (65 %): the grasp is aimed 2.5-4.5 cm beside the bottle, in one of 8 directions. Either a finger lands on the bottle and the descent is blocked, so the hand rises, re-aims and descends again (new teacher behaviour), or the fingers close on nothing and the teacher retries at once.
- *high* (20 %): the fingers close 3-5 cm above the cap, on nothing.
- *slip* (15 %): a correct grasp, then the fingers open briefly 1.5 cm up. The bottle drops back standing and is grasped again.

The mistake's frames are `recovery = 1` (left out of the action loss, as in v3); the rest of the pick is `recovery = 2` (learned).

**No slip runs were kept.** During the 1.5 cm lift and drop the bottle leaves the pick area for 3-4 frames, so the defect label switches off while the pick is still running. The validator rejects that, and it deleted every slip run (140 of the 215 B deletions). The kept B runs are 447 *beside* (75 %) and 153 *high* (25 %).

## Purity: what is different from v3

- **Less jitter:** executed-action noise 0.02 (v3: 0.05). Same minimum-jerk teacher.
- **Clean line runs:** no deliberate misses in A, D, E (v3 had 31 %). Recovery data comes only from B and C, where it is designed.
- **Smarter retries (B):**
  - a retry follows the bottle's current position during the approach, but not during the descent, so it never chases a pushed bottle
  - a descent starts only with the fingers fully open
  - the grip check waits for the fingers to settle
- **Every episode passes the validator before it is kept.** A failure is deleted at once and a new seed is recorded instead.

## The validator (`validate_v4.py`)

Runs inside the recorder on every episode, and standalone over finished folders:

| Group | Rule |
|---|---|
| Outcome | Every defect in the box and upright (<= 12 deg); no good bottle in it; nothing on the floor; one pick per defect, all succeeded; no unplanned failed grasp; no timeout |
| Data | All values finite; actions in [-1, 1]; gripper label exactly -1/+1; equal array lengths |
| Motion | No hand jump > 4 cm per frame; no label jump > 0.35 inside a phase; no gripper chatter (closed >= 20, open >= 4 frames); no joint within 0.01 rad of its limit |
| Carrying | The carried bottle never slips > 1.5 cm in the hand, is never lost, never touches the box on the way |
| Contacts | The robot never touches another bottle or the belt. It touches the box only with a fingertip while releasing, and the box never moves (> 8 mm) |
| Other bottles | Never tilted > 8 deg or pushed sideways > 1.2 cm on the belt |
| Target | Upright until lifted; not pushed > 1.2 cm before the fingers close (B: 3 cm) |
| Labels | The defect label at the pick area equals the picked bottle's defect for the whole pick; the belt stopped exactly while a pick runs |
| Recovery | B: the planned mistake really failed and was recovered; no recovery frames outside B |
| Videos | All 4 decode, one frame per step, right size, not blank, not frozen |

Measured while building it (test runs, 2026-12-06):
- **Near misses closer than ~2.5 cm** are not misses: the open gripper still catches the bottle off-centre, and it often lands tilted in the box. So B uses 2.5-4.5 cm.
- **3 defects per crowded run** were tried: with three bottles in the box, the open fingers touch the bottles already there, and one run knocked one out. So D uses 2.

## Result (recorded 2026-12-06, 02:22-07:40, 3 workers)

| | Kept | Deleted while recording | Frames | Visual changes |
|---|---|---|---|---|
| A hard | 300 | 11 | 213,318 | 145 |
| B nearmiss | 600 | 215 | 158,322 (33,820 with `recovery = 1`) | 321 |
| C corrected | 400 | 17 | 88,101 | 199 |
| D crowded | 200 | 9 | 128,727 | 111 |
| E layout | 300 | 12 | 186,012 | 139 |
| **Total** | **1,800** | **264** | **774,480** | **915** |

5.5 GB on disk. Re-checked afterwards with `validate_v4` (all rules and all 7,200 videos): 1,800 pass, 0 fail (`recordings/v4_final_check.log`).

Most common deletion reasons:
- defect label wrong: 140, all slip runs
- bottle not upright in the box: 53
- planned miss grasped the bottle anyway: 40
- wrong bottles in the box: 37
- pick did not finish: 31

## Commands

```bash
# record (resumes; already done here, in the background)
MUJOCO_GL=egl OMP_NUM_THREADS=1 .venv/bin/python -m data_collection.record_line_v4 --all --workers 3 > recordings/v4_record.log 2>&1 &

# progress
for d in recordings/v4_*/episodes; do echo "$d $(ls $d | wc -l)"; done
grep -c KEPT recordings/v4_record.log; grep -c deleted recordings/v4_record.log

# final check before converting (re-checks every saved episode, deletes failures; then re-run the recorder to refill)
.venv/bin/python -m data_collection.validate_v4 recordings/v4_hard recordings/v4_nearmiss recordings/v4_corrected recordings/v4_crowded recordings/v4_layout --delete

# convert the v4 recordings (about 6-8 h on the laptop), then merge with conveyor_v3 into conveyor_v4
.venv/bin/python -m data_collection.convert_line_v3 --sources v4_hard v4_nearmiss v4_corrected v4_crowded v4_layout \
      --out lerobot_data/conveyor_v4_add
.venv/bin/python -c "
from pathlib import Path; from lerobot.datasets.aggregate import aggregate_datasets
aggregate_datasets(['local/v3', 'local/v4_add'], 'local/conveyor_line',
                   roots=[Path('lerobot_data/conveyor_v3'), Path('lerobot_data/conveyor_v4_add')],
                   aggr_root=Path('lerobot_data/conveyor_v4'))"
```

**Why convert and merge:** the v3 *recordings* (`line_v3`, `pick_v3`) were lost on 2026-12-01; only the converted `lerobot_data/conveyor_v3` exists. So v4 is converted on its own and merged with conveyor_v3 by LeRobot's `aggregate_datasets` (tested 2026-12-06: the merged dataset loads, and its features are identical to conveyor_v3's: 4 cameras at 256/512/512/512 px, state 12, action 8, defect_label, phase, recovery, source_seed).

**Training on it:**
- point train_joint at `lerobot_data/conveyor_v4`
- use a new model repo (`-joint-v4`) and about 80k steps (2 passes over the larger data)
- its validation split (every 20th episode) then holds episodes from both v3 and v4
