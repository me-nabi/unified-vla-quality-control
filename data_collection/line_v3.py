"""What the v3 conveyor line looks like to SmolVLA: one place for the recorder, the dataset
converter and the live test, so all three see exactly the same thing.

Rebuilt on 2026-12-01 after the original was lost, from the v3 dataset itself
(lerobot_data/conveyor_v3/meta/{info,conveyor}.json and its per-frame values) and the training
script vla_training/train_joint.py. Values marked "measured" come from the dataset.

Only numpy at import time: the converter runs in the training environment without robosuite.
"""
import os
import sys

import numpy as np

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if REPO not in sys.path:
    sys.path.insert(0, REPO)

FPS = 20
INSTRUCTION = "inspect the bottles on the conveyor and put every defective bottle in the reject box"
CLASSES = ("none", "good", "crack", "chip", "missing_cap", "tilted_cap", "low_fill", "particle", "dented")
LINE_DEFECTS = ("crack", "missing_cap", "tilted_cap", "low_fill", "dented")     # measured: the 5 on the line
PHASES = ["run", "pause", "approach", "descend", "grasp", "lift", "transfer", "lower", "settle",
          "release", "retreat", "done", "end"]
STATE_NAMES = ["joint_0", "joint_1", "joint_2", "joint_3", "joint_4", "joint_5", "joint_6", "gripper",
               "eef_x", "eef_y", "eef_z", "finger_opening"]
ACTION_NAMES = ["x", "y", "z", "ax", "ay", "az", "gripper", "belt"]

# camera key -> (robosuite camera, rendered size, size in the dataset / given to the model)
CAMERAS = {
    "agentview": ("agentview", 512, 256),
    "wrist": ("robot0_eye_in_hand", 512, 512),
    "pick_front": ("pick_front", 512, 512),
    "pick_back": ("pick_back", 512, 512),
}

# The defect label = the bottle "at the pick area": base x inside PICK_WINDOW (where the close-up
# cameras look, PICK_CAM_X = 0.06), standing on the belt (base less than ON_BELT_DZ above it).
# measured: the label switches to "none" once the lifted bottle is ~4 cm up.
PICK_WINDOW = (0.02, 0.10)
BELT_Z = 0.90
ON_BELT_DZ = 0.04
PICK_HALF_WIDTH_Y = 0.08

# The teacher stops the belt once a defective bottle's base is at x <= STOP_X (most downstream
# first). measured: grasps centre on x = 0.044 (10-90 %: 0.034-0.054), 3 "pause" frames.
STOP_X = 0.05
STOP_X_MIN = -0.02
PAUSE_STEPS = 4                      # gives the 3 recorded "pause" frames (measured), as v1


def state_vector(obs):
    """observation.state (12): 7 joints, one finger joint, hand position, finger opening."""
    q = obs["robot0_gripper_qpos"]
    return np.concatenate([obs["robot0_joint_pos"], [q[0]], obs["robot0_eef_pos"],
                           [abs(q[0]) + abs(q[1])]]).astype(np.float32)


def state_from_log(joint_pos, gripper_qpos, eef_pos):
    """The same, from a recording's arrays (T, ...)."""
    return np.concatenate([joint_pos, gripper_qpos[:, :1], eef_pos,
                           np.abs(gripper_qpos).sum(1, keepdims=True)], axis=1).astype(np.float32)


def defect_label(bottle_pos, defects):
    """Class index of the bottle at the pick area. bottle_pos (5, 3), defects: list of
    None/defect name in the same order. 'none' when no bottle is there."""
    best, best_d = 0, None
    for p, d in zip(bottle_pos, defects):
        if (PICK_WINDOW[0] <= p[0] <= PICK_WINDOW[1] and abs(p[1]) < PICK_HALF_WIDTH_Y
                and abs(p[2] - BELT_Z) < ON_BELT_DZ):
            dist = abs(p[0] - sum(PICK_WINDOW) / 2)
            if best_d is None or dist < best_d:
                best, best_d = CLASSES.index(d) if d else CLASSES.index("good"), dist
    return best


def model_image(frame_upright, key):
    """A rendered (already upright) frame -> the size SmolVLA sees for this camera, as uint8 HxWx3.
    The dataset was built with exactly this, so live images match the training images."""
    import cv2
    size = CAMERAS[key][2]
    if frame_upright.shape[0] != size:
        frame_upright = cv2.resize(frame_upright, (size, size), interpolation=cv2.INTER_AREA)
    return np.ascontiguousarray(frame_upright)


RECORD_DEFECT_PROBS = (0.10, 0.45, 0.45)      # recordings: 0, 1 or 2 defective bottles
EVAL_DEFECT_PROBS = (0.10, 0.45, 0.45)        # live test: reproduces the first live test's 50 scenes exactly
                                              # (defect count of all 50 seeds checked against the report)


def make_env(cameras=None, wrist_camera="tilted", defect_count_probs=RECORD_DEFECT_PROBS,
             defect_types=LINE_DEFECTS, camera_size=None, use_camera_obs=True):
    """The v3 line: same scene as pipeline_demo, tilted wrist camera, the 5 line defects.
    use_camera_obs=False: no image in the observations (render() them when needed)."""
    import pipeline_demo as line
    from libero.libero.envs import TASK_MAPPING
    cams = list(cameras or CAMERAS)
    names = [CAMERAS[c][0] if c in CAMERAS else c for c in cams]
    sizes = [camera_size or (CAMERAS[c][1] if c in CAMERAS else 512) for c in cams]
    return TASK_MAPPING["conveyor_belt_manipulation"](
        bddl_file_name=line.BDDL_FILE,
        robots=["Panda"],
        controller_configs=line.CONTROLLER_CONFIG,
        has_renderer=False,
        has_offscreen_renderer=True,
        render_camera="agentview",
        ignore_done=True,
        use_camera_obs=use_camera_obs,
        camera_names=names,
        camera_heights=sizes,
        camera_widths=sizes,
        reward_shaping=True,
        control_freq=FPS,
        belt_active=True,
        belt_speed=line.BELT_SPEED,
        belt_extension=line.BELT_EXTENSION,
        defect_count_probs=defect_count_probs,
        defect_types=defect_types,
        wrist_camera=wrist_camera,
    )


def render(env, key):
    """One camera, upright, at the size SmolVLA sees (same pixels as the recordings' frames)."""
    cam, size, _ = CAMERAS[key]
    frame = env.sim.render(camera_name=cam, width=size, height=size)[::-1]
    return model_image(frame, key)


def bottle_state(env):
    """(names, positions (5,3), upright flags (5,)) straight from the simulator."""
    names = env.inspection_bottles
    body = [env.obj_body_id[n] for n in names]
    pos = env.sim.data.body_xpos[body].copy()
    upright = env.sim.data.body_xmat[body].reshape(-1, 3, 3)[:, 2, 2] > 0.7
    return names, pos, upright
