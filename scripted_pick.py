"""Scripted pick-and-place of one bottle into the reject bin.

Shared by pipeline_demo.py and the teacher demonstrations (data_collection/record_line_v*.py), so all use the same,
collision-aware motion. The target comes from the vision system (inspection/vision.py):
where the overhead camera located the bottle and how tall it is. The picker never reads the
simulator's bottle positions; it checks a grasp by how far the fingers closed.

    approach -> descend -> grasp -> lift -> transfer -> lower -> settle -> release -> retreat

The carried bottle travels high enough that its base clears the bin rim and the bottles
standing on the belt or in the bin (at least SAFE_Z; higher for tall bottles). It only goes
down vertically, once it is over its release slot in the bin. Successive bottles use
different slots so they don't land on top of each other. A failed grasp (the fingers closed
on nothing) is retried once.

Gripper convention: -1 = open, +1 = close. Actions are OSC_POSE deltas in [-1, 1].
Every action also levels the gripper so it points straight down. With zero
rotation commands the OSC just keeps whatever orientation it was knocked into;
a tilted gripper swings the bottle and needs more reach.

Teacher options used for the v3 recordings (both off by default, so the line demo and the
inference scripts behave exactly as before):
  * smooth=True: every move (approach, descend, lift, transfer, lower, retreat) follows a
    minimum-jerk reference from where the hand was when the phase began to the phase's goal,
    and the proportional action tracks that reference. Each phase's command starts near 0,
    swells and fades out (bell-shaped speed), with no momentum carried into the next phase.
    This is the shape measured in the v3 dataset (e.g. approach |a| 0.03, 0.10, 0.22, 0.36,
    0.50 ... peak ~0.77 at step 8; descend peak ~0.75 at step 3). REF_SPEED sets the mean
    reference speed per phase.
  * miss_offset: (dx, dy) in metres added to the grasp target on the FIRST attempt only: a
    deliberately mis-aimed grasp, so the recording shows the miss, the lift and the retry on
    the true target. The fingers close on nothing, the lift's grip check fails and attempt 2
    goes to the real bottle. `planned_misses` says how many attempts were planned to fail.

Teacher options added for the v4 recordings (all off by default):
  * miss_high: on the first attempt the fingers close this far (m) above the bottle top, on
    nothing; the retry grasps at the normal height.
  * slip: dict(after_dz, steps): on the first attempt the grasp is correct, but once the hand
    has lifted `after_dz` the fingers open for `steps` steps and the bottle drops back onto the
    belt (a slip). The opening frames are the deliberate error (`deliberate_error`).
  * reaim_on_stall: a descent blocked well above the grasp height (a finger landed on the
    bottle) does not close the gripper there: the hand rises, re-aims on the bottle (retarget)
    and descends again. Counts as a failed attempt.
  * early_empty_check: during the lift the grip is checked from the 4th step on; empty
    fingers go straight back to the approach instead of lifting all the way first.
"""
import numpy as np
import robosuite.utils.transform_utils as T

# Heights in world metres. The belt surface is at z = 0.90 (cell calibration); bottles are
# 9-16 cm tall depending on the design. The bin rim is at ~0.99.
BELT_Z = 0.90
SAFE_Z = 1.16       # minimum carry height of the gripper
CARRY_CLEARANCE_Z = 1.08   # the carried bottle's base stays above this: bin rim (~0.99) and the tops of
                           # bottles standing in the bin or on the belt nearby
APPROACH_DZ = 0.15  # hover at least this far above the belt (and 5 cm above the bottle top) before descending
GRASP_FRACTION = 0.69   # grasp at this fraction of the bottle height: the shoulder / upper body. The palm
                        # may meet the cap first; the descent then stops there (stall check).
MIN_GRASP_DZ = 0.05     # never aim the gripper lower than this above the belt. The depth camera doesn't see
                        # clear glass/PET or the drink (like real RGB-D sensors), only the cap and label, so
                        # a bottle without its cap can measure as short as its label; the palm then stops
                        # on the glass lip during the descent and the grasp closes there.
RELEASE_GAP = 0.016 # release with the bottle's base this far above the bin base, so it lands upright
GRIP_HOLDING = 0.006    # finger opening (m) above which the gripper is holding something
FINGERS_OPEN = 0.07     # (v4 teacher) fully open: only then start a descent

# Pick a defect once it reaches this stretch of belt (world x). The arm is mounted at
# x = -0.66, and further out than x ~ 0.08 a low grasp straightens the elbow to its joint
# limit, so the arm can no longer move freely. Bottles flow toward the robot, so just wait.
PICK_ZONE_X = (-0.04, 0.04)

# Release spots relative to the bin centre, along its 15 cm long (x) axis.
# Two bottles (4.4 cm wide) fit side by side.
BIN_SLOTS = [(-0.035, 0.0), (0.035, 0.0)]
# Three bottles (3-defect runs): two side by side at the front, one centred at the back.
BIN_SLOTS_3 = [(-0.040, -0.022), (0.040, -0.022), (0.0, 0.024)]
BIN_HALF_X = 0.074      # inner half length of the box (reject_bin.xml: walls at +-0.077, 3 mm thick)
BIN_HALF_Y = 0.054      # inner half width (walls at +-0.057)
BIN_MARGIN = 0.012      # with bottle_radius given, the slot keeps the bottle this far from the end walls

GRASP_STEPS = 30
SETTLE_STEPS = 10   # hold still above the slot before opening, so a swinging bottle doesn't tip
CARRY_VMAX = 0.5    # slower moves while holding a bottle: it hangs from a neck grasp and swings
LOWER_VMAX = 0.3
RELEASE_STEPS = 20
MAX_ATTEMPTS = 2
# smooth=True: mean speed (m per step) of the minimum-jerk reference in each phase, and its
# shortest duration. Chosen so the phase lengths match the v3 recordings (approach ~27 steps,
# descend ~9, lift ~12, transfer ~33, lower ~36, retreat ~10).
REF_SPEED = {"approach": 0.010, "descend": 0.020, "lift": 0.016, "transfer": 0.009, "lower": 0.0035, "retreat": 0.014}
REF_MIN_STEPS = 4

STATUS = {
    "approach": "POSITIONING OVER TARGET",
    "descend": "DESCENDING TO TARGET",
    "grasp": "GRASPING DEFECTIVE BOTTLE",
    "lift": "REMOVING DEFECT FROM LINE",
    "transfer": "MOVING TO REJECT BIN",
    "lower": "LOWERING INTO REJECT BIN",
    "settle": "LOWERING INTO REJECT BIN",
    "release": "DEPOSITING IN REJECT BIN",
    "retreat": "RETURNING TO STANDBY",
    "done": "RETURNING TO STANDBY",
}


def p_action(current, target, gain, vmax=1.0):
    """Proportional position action, clipped to +-vmax (the controller accepts [-1, 1])."""
    return np.clip((np.asarray(target) - np.asarray(current)) * gain, -vmax, vmax)


def level_action(eef_quat, gain=1.5):
    """Rotation action that turns the gripper's approach (z) axis back to straight down.

    OSC_POSE takes world-frame axis-angle deltas, with input 1.0 = 0.5 rad. Yaw is left free.
    """
    z_axis = T.quat2mat(eef_quat)[:, 2]
    down = np.array([0.0, 0.0, -1.0])
    axis = np.cross(z_axis, down)
    sin_a, cos_a = np.linalg.norm(axis), float(np.dot(z_axis, down))
    if sin_a < 1e-6:
        return np.zeros(3)
    angle = np.arctan2(sin_a, cos_a)
    return np.clip(gain * axis / sin_a * angle, -1.0, 1.0)


class ScriptedPicker:
    """Step-by-step controller for one pick. Call step(obs) each env step until done.

    target: what the vision system measured, dict(label, xy, top_z).
    bin_xy, bin_z: where the reject box stands (cell calibration)."""

    def __init__(self, target, bin_xy, bin_z, slot=0, log=print, smooth=False, miss_offset=None, slot_jitter=(0.0, 0.0),
                 bottle_radius=None, held_offset=None, slots=None, retarget=None, miss_high=None, slip=None,
                 reaim_on_stall=False, early_empty_check=False):
        self.target = target["label"]
        self.true_xy = np.asarray(target["xy"], float)
        self.miss_offset = None if miss_offset is None else np.asarray(miss_offset, float)
        self.miss_high = None if miss_high is None else float(miss_high)
        self.slip = None if slip is None else dict(slip)
        self.planned_misses = int(self.miss_offset is not None or self.miss_high is not None or self.slip is not None)
        self.reaim_on_stall = bool(reaim_on_stall)
        self.early_empty_check = bool(early_empty_check)
        self._reaim = False          # the current "lift" is a re-aim after a blocked descent (gripper open)
        self._slip_left = None       # steps of the deliberate opening still to run (None: not started)
        self._slip_z0 = None
        self._prev_opening = None
        self.max_attempts = MAX_ATTEMPTS + self.planned_misses
        self.xy = self.true_xy + (self.miss_offset if self.miss_offset is not None else 0.0)
        self.smooth = bool(smooth)
        self._ref_start = None
        self.top_z = float(target["top_z"])
        height = self.top_z - BELT_Z
        self.grasp_z = BELT_Z + max(GRASP_FRACTION * height, MIN_GRASP_DZ)
        self.true_grasp_z = self.grasp_z
        if self.miss_high is not None:
            self.grasp_z = self.top_z + self.miss_high
        self.approach_z = max(BELT_Z + APPROACH_DZ, self.top_z + 0.05)
        self.bin_xy, self.bin_z = np.asarray(bin_xy, float), float(bin_z)
        slots = BIN_SLOTS if slots is None else slots
        self.slot_offset = np.array(slots[slot % len(slots)], float) + np.asarray(slot_jitter, float)
        # retarget: optional callable () -> (x, y) of the bottle now (a teacher with ground truth):
        # a retry aims where the bottle is after a miss may have nudged it, not where it was
        self.retarget = retarget
        # held_offset: optional callable obs -> (dx, dy) of the held bottle's base relative to the hand
        # (a teacher with ground truth): the bottle, not the hand, is then put on the slot.
        self.held_offset = held_offset
        if bottle_radius is not None:      # wide bottles: keep clear of the box's end walls
            limit = BIN_HALF_X - bottle_radius - BIN_MARGIN
            self.slot_offset[0] = float(np.clip(self.slot_offset[0], -limit, limit))
            limit_y = BIN_HALF_Y - bottle_radius - 0.004
            self.slot_offset[1] = float(np.clip(self.slot_offset[1], -limit_y, limit_y))
        self.log = log
        self._last_z = None
        self._still_steps = 0
        self._prev_eef = None
        self.drop_xy = None
        self.phase = "approach"
        self.steps_in_phase = 0
        self.attempt = 1
        self.hold_dz = self.grasp_z - BELT_Z     # gripper height above the bottle base while carrying
        self.carry_z = SAFE_Z
        self.succeeded = False

    @property
    def done(self):
        return self.phase == "done"

    @property
    def missing_on_purpose(self):
        """True while the deliberately mis-aimed first attempt runs (approach, descend, grasp)."""
        return self.attempt <= self.planned_misses and self.phase in ("approach", "descend", "grasp")

    @property
    def deliberate_error(self):
        """True on the frames whose action is a planned mistake (left out of the action loss):
        the mis-aimed first attempt, or the deliberate opening of a slip."""
        if self.slip is not None:
            return self._slip_left is not None and self._slip_left > 0 and self.phase == "lift"
        return self.missing_on_purpose

    @property
    def recovering(self):
        """True once the planned mistake has happened (the rest of the pick is the recovery)."""
        if self.slip is not None:
            return self._slip_left is not None and self._slip_left <= 0
        return self.planned_misses > 0 and not self.missing_on_purpose

    @property
    def unplanned_failures(self):
        """Grasp attempts that failed although they aimed at the true target."""
        failed = self.attempt - 1 + (0 if self.succeeded or self.phase != "done" else 1)
        return max(0, failed - self.planned_misses)

    @property
    def status(self):
        return STATUS[self.phase]

    def _goto(self, phase, note=""):
        self.log(f"    {self.phase} -> {phase}{(' ' + note) if note else ''}")
        self.phase = phase
        self.steps_in_phase = 0
        self._still_steps = 0

    def _stalled(self, eef_z):
        """True once the gripper has stopped moving vertically for 5 steps (blocked by contact)."""
        if self._last_z is not None and abs(eef_z - self._last_z) < 0.001:
            self._still_steps += 1
        else:
            self._still_steps = 0
        self._last_z = eef_z
        return self.steps_in_phase > 5 and self._still_steps >= 5

    @staticmethod
    def finger_opening(obs):
        q = obs["robot0_gripper_qpos"]
        return float(abs(q[0]) + abs(q[1]))

    def _retarget_true(self):
        """Retries aim at the true target (where the bottle is now, with retarget), at the
        normal grasp height."""
        if self.retarget is not None:
            self.true_xy = np.asarray(self.retarget(), float)[:2]
        self.xy = self.true_xy.copy()
        self.grasp_z = self.true_grasp_z

    def _ref(self, eef, goal, t):
        """Point to track: the goal itself, or (smooth) the minimum-jerk reference from the hand
        position at the start of this phase to the goal."""
        goal = np.asarray(goal, float)
        if not self.smooth:
            return goal
        if t == 0 or self._ref_start is None:
            self._ref_start = np.array(eef, float)
        dist = float(np.linalg.norm(goal - self._ref_start))
        duration = max(REF_MIN_STEPS, dist / REF_SPEED[self.phase])
        tau = min(1.0, (t + 1) / duration)
        s = tau ** 3 * (10 - 15 * tau + 6 * tau ** 2)
        return self._ref_start + (goal - self._ref_start) * s

    def step(self, obs):
        eef = obs["robot0_eef_pos"]
        speed = 0.0 if self._prev_eef is None else float(np.linalg.norm(eef - self._prev_eef))
        self._prev_eef = np.array(eef)
        action = np.zeros(7)
        action[6] = -1.0
        t = self.steps_in_phase
        self.steps_in_phase += 1
        x, y = self.xy

        if self.retarget is not None and self.attempt > max(1, self.planned_misses) and self.phase == "approach":
            self.true_xy = np.asarray(self.retarget(), float)[:2]     # a retry follows the bottle if it still moves
            self.xy = self.true_xy.copy()
            x, y = self.xy

        if self.phase == "approach":
            target = [x, y, self.approach_z]
            action[:3] = p_action(eef, self._ref(eef, target, t), gain=12.0)
            close_xy = np.linalg.norm(eef[:2] - self.xy) < 0.015
            fingers_open = not self.early_empty_check or self.finger_opening(obs) > FINGERS_OPEN
            if (close_xy and abs(eef[2] - target[2]) < 0.02 and fingers_open) or t > 100:
                self._goto("descend", "(timeout)" if t > 100 else "")

        elif self.phase == "descend":
            target = [x, y, self.grasp_z]
            action[:3] = p_action(eef, self._ref(eef, target, t), gain=10.0)
            stalled = self._stalled(eef[2])
            if self.reaim_on_stall and stalled and eef[2] > self.grasp_z + 0.02:
                self._reaim = True
                self.attempt += 1
                self._goto("lift", f"(descent blocked {eef[2] - self.grasp_z:.3f} above the grasp height, re-aiming)")
            elif eef[2] < target[2] + 0.01 or stalled or t > 60:
                self.hold_dz = float(eef[2] - BELT_Z)
                self._goto("grasp", f"(gripper {self.hold_dz:.3f} above the belt{', stalled' if stalled else ''})")

        elif self.phase == "grasp":
            target = [x, y, BELT_Z + self.hold_dz]
            action[:3] = p_action(eef, target, gain=4.0)
            action[6] = 1.0
            if t >= GRASP_STEPS:
                self._goto("lift")

        elif self.phase == "lift" and self._reaim:
            lift_xy = eef[:2] if not self.smooth or self._ref_start is None or t == 0 else self._ref_start[:2]
            action[:3] = p_action(eef, self._ref(eef, [lift_xy[0], lift_xy[1], self.approach_z], t), gain=10.0)
            if eef[2] > self.approach_z - 0.02 or t > 60:
                self._reaim = False
                self._retarget_true()
                self._goto("approach", "(re-aimed)")

        elif self.phase == "lift":
            self.carry_z = max(SAFE_Z, CARRY_CLEARANCE_Z + self.hold_dz)
            lift_xy = eef[:2] if not self.smooth or self._ref_start is None or t == 0 else self._ref_start[:2]
            action[:3] = p_action(eef, self._ref(eef, [lift_xy[0], lift_xy[1], self.carry_z], t), gain=10.0)
            action[6] = 1.0
            if self.slip is not None and self.attempt == 1:
                if t == 0:
                    self._slip_z0 = float(eef[2])
                if self._slip_left is None and eef[2] > self._slip_z0 + self.slip["after_dz"]:
                    self._slip_left = int(self.slip["steps"])
                if self._slip_left is not None and self._slip_left > 0:
                    action[6] = -1.0
                    self._slip_left -= 1
                    if self._slip_left == 0:                     # the bottle has dropped: grasp it again
                        self.attempt += 1
                        self._retarget_true()
                        self._goto("approach", "(slipped out, re-grasping)")
                        action[3:6] = level_action(obs["robot0_eef_quat"])
                        return action
            opening_now = self.finger_opening(obs)
            settled = self._prev_opening is None or abs(opening_now - self._prev_opening) < 0.0005
            self._prev_opening = opening_now
            if self.slip is not None or self.early_empty_check:
                settled = settled and (self._slip_left is None or self._slip_left <= 0)
            else:
                settled = True                                   # v3 behaviour
            empty_early = self.early_empty_check and t >= 3 and opening_now < GRIP_HOLDING and settled
            if empty_early or ((eef[2] > self.carry_z - 0.02) and settled) or t > 80:
                opening = self.finger_opening(obs)
                if opening < GRIP_HOLDING:
                    if self.attempt < self.max_attempts:
                        self.attempt += 1
                        if self.attempt > self.planned_misses:
                            self._retarget_true()
                        self._goto("approach", f"(fingers closed on nothing ({opening:.3f}), retrying)")
                    else:
                        self._goto("retreat", "(grasp missed, giving up)")
                else:
                    self.drop_xy = self.bin_xy + self.slot_offset
                    if self.held_offset is not None:
                        self.drop_xy = self.drop_xy - np.asarray(self.held_offset(obs), float)[:2]
                    self._goto("transfer", f"(holding, finger opening {opening:.3f})")

        elif self.phase == "transfer":
            action[:3] = p_action(eef, self._ref(eef, [self.drop_xy[0], self.drop_xy[1], self.carry_z], t),
                                  gain=10.0, vmax=CARRY_VMAX)
            action[6] = 1.0
            arrived = np.linalg.norm(eef[:2] - self.drop_xy) < (0.006 if self.smooth else 0.01) and speed < 0.002
            if arrived or t > 120:
                self._goto("lower", "(timeout)" if t > 120 else "")

        elif self.phase == "lower":
            target = [self.drop_xy[0], self.drop_xy[1], self.bin_z + self.hold_dz + RELEASE_GAP]
            action[:3] = p_action(eef, self._ref(eef, target, t), gain=8.0, vmax=LOWER_VMAX)
            action[6] = 1.0
            stalled = self._stalled(eef[2])
            if eef[2] < target[2] + 0.005 or stalled or t > 60:
                self._goto("settle", "(stalled)" if stalled else "")

        elif self.phase == "settle":
            target = [self.drop_xy[0], self.drop_xy[1], self.bin_z + self.hold_dz + RELEASE_GAP]
            action[:3] = p_action(eef, target, gain=4.0, vmax=LOWER_VMAX)
            action[6] = 1.0
            if t >= SETTLE_STEPS:
                self._goto("release")

        elif self.phase == "release":
            action[6] = -1.0
            if t >= RELEASE_STEPS:
                self.succeeded = True
                self._goto("retreat")

        elif self.phase == "retreat":
            back_xy = eef[:2] if not self.smooth or self._ref_start is None or t == 0 else self._ref_start[:2]
            action[:3] = p_action(eef, self._ref(eef, [back_xy[0], back_xy[1], max(SAFE_Z, self.carry_z - 0.04)], t),
                                  gain=8.0)
            if eef[2] > SAFE_Z - 0.02 or t > 60:
                self._goto("done")

        action[3:6] = level_action(obs["robot0_eef_quat"])
        return action
