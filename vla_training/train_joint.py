"""Train the ONE SmolVLA of the conveyor line: belt control, defect detection and pick/place together.

    python -m vla_training.train_joint                          # full run (resumes if a checkpoint exists)
    python -m vla_training.train_joint --steps 40000 --batch-size auto
    python -m vla_training.train_joint --self-check             # 2-3 minute test of the whole pipeline

One model, one forward pass per frame:

    cameras (agentview, wrist, pick_front, pick_back) + robot state + instruction
        -> SmolVLA (SigLIP vision + connector -> SmolVLM layers -> action expert)
        -> action chunk (50 steps x 8): arm (OSC_POSE deltas, gripper) + belt (1 run / 0 stop)
        -> defect head on the pick_front/pick_back image tokens: what is at the pick area
           (none, good or the defect type), the line's "annotation" output

  * starts from the LIBERO-trained SmolVLA (me-nabi/smolvla-libero-100k-final)
  * its vision encoder and connector are replaced by the ones the eye test trained
    (training_output/eyes/finetuned/best.pt), and the defect head starts from the eye test's head,
    so detection begins at the eye test's level (99.3 % on the 5 defects the line uses)
  * vision encoder and connector stay frozen by default (the eye test's quality is kept exactly;
    nothing in the action loss can wash the defect features out). --train-connector lets the
    connector learn from the defect loss only.
  * trained: the action expert, state/action projections (as SmolVLA's own fine-tuning) and the
    defect head; loss = flow-matching action loss + --defect-weight * defect cross-entropy
  * frames where nothing happens (belt running, no bottle at the pick area, no belt change
    coming) are sampled less often (--idle-weight), so the rare stop/pick moments get seen more;
    grasp moments (approach, descend, grasp, lift) more often (--grasp-weight)
  * dataset v3 (lerobot_data/conveyor_v3, the default): state of 12 (joints, finger, hand position,
    finger opening); frames of a deliberately mis-aimed first grasp (recovery == 1) are left out
    of the action loss step by step (marked as padding), the miss-and-retry that follows is learned
  * LoRA on the vision encoder (--lora-rank, default 8, on the q/v projections of its last
    --lora-layers layers): the eyes can learn where bottle and fingers are. The adapters start
    at zero (the eye test's features exactly) and also get the defect loss, so detection is kept.
    Every saved model folder has lora.pt next to pretrained_model: load it with VisionLoRA.attach
    (eval_joint does). Folding the adapters into the bfloat16 weights would round away ~1 % of
    the output, as much as a small learned change, so they stay separate and exact
  * a checkpoint every --save-every steps (and on Ctrl+C); running again resumes from it
  * validation on held-out episodes at every checkpoint: action loss, belt decision accuracy,
    arm action error, defect recall / false flags

  * --hub-repo <you>/<name>: every checkpoint also goes to a private Hugging Face model repo in
    the background (vla_training/hub_sync.py), and a start on a fresh server resumes from the
    Hub's latest checkpoint. Built for servers that can disappear at any time.

Writes <out>/: checkpoints/last, checkpoints/best (lowest validation action loss), final/,
history.json, report.json. A checkpoint folder holds pretrained_model/ (SmolVLA weights + config
+ pre/post-processors, loadable with SmolVLAPolicy.from_pretrained and make_pre_post_processors)
and defect_head.pt; checkpoints also hold training_state.pt for resuming.
"""
import argparse
import json
import math
import os
import shutil
import signal
import sys
import time

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, REPO)
os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")   # less GPU memory fragmentation

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

CLASSES = ("none", "good", "crack", "chip", "missing_cap", "tilted_cap", "low_fill", "particle", "dented")
DEFECT_IDX = [i for i, c in enumerate(CLASSES) if c not in ("none", "good")]
GOOD = CLASSES.index("good")
DEFAULT_BASE = "me-nabi/smolvla-libero-100k-final"
DEFAULT_CAMERAS = ("agentview", "wrist", "pick_front", "pick_back")
PICK_CAMERAS = ("pick_front", "pick_back")        # the defect head reads these two views (as in the eye test)
CHUNK = 50
FPS = 20
IDLE_PHASES = (0, 12)                              # "run", "end" (record_demos.PHASES)
OOM_EXIT = 75                                      # exit code: GPU ran out of memory, a smaller batch is needed


# ----------------------------------------------------------------------------------------------
# model
# ----------------------------------------------------------------------------------------------
class DefectHead(nn.Module):
    """The eye test's head (same parameter names, so its weights load as they are): attention
    pooling over the image tokens of both close-up views, then a linear layer over CLASSES."""

    def __init__(self, dim, n_classes=len(CLASSES)):
        super().__init__()
        self.view_embed = nn.Parameter(torch.zeros(2, 1, dim))
        self.query = nn.Parameter(torch.randn(1, 1, dim) * 0.02)
        self.attn = nn.MultiheadAttention(dim, num_heads=8, batch_first=True)
        self.head = nn.Sequential(nn.LayerNorm(dim), nn.Linear(dim, n_classes))

    def forward(self, front_tokens, back_tokens):
        b = front_tokens.shape[0]
        t = torch.cat([front_tokens.float() + self.view_embed[0], back_tokens.float() + self.view_embed[1]], dim=1)
        pooled, _ = self.attn(self.query.expand(b, -1, -1), t, t)
        return self.head(pooled[:, 0])


class TokenTap:
    """Catches the connector's output (the 64 image tokens per camera) during SmolVLA's own
    forward pass, so the defect head needs no second pass through the vision encoder. SmolVLA
    embeds the cameras one after the other, in the order of config.image_features.
    With detach=True the policy gets a detached copy: the connector then learns from the
    defect loss only."""

    def __init__(self, connector, detach):
        self.tokens, self.detach = [], detach
        self.handle = connector.register_forward_hook(self._hook)

    def _hook(self, module, inputs, output):
        self.tokens.append(output)
        return output.detach() if self.detach else None

    def clear(self):
        self.tokens = []


class VisionLoRA(nn.Module):
    """LoRA adapters (rank r, scale alpha/r) on the q and v projections of the last `layers`
    layers of the vision encoder, added with forward hooks, so the policy's own weights and
    state dict stay untouched. B starts at zero: at step 0 the encoder is exactly the eye test's.
    merged(): context in which the adapters are folded into the weights (for saving); the
    original weights are put back exactly afterwards."""

    def __init__(self, vision_model, rank, alpha, layers):
        super().__init__()
        self.rank, self.alpha, self.layers = rank, alpha, layers
        self.scale = alpha / rank
        self.enabled = True
        self.targets = []
        self.A, self.B = nn.ParameterList(), nn.ParameterList()
        for layer in vision_model.encoder.layers[-layers:]:
            for lin in (layer.self_attn.q_proj, layer.self_attn.v_proj):
                a = nn.Parameter(torch.randn(rank, lin.in_features) / math.sqrt(lin.in_features))
                b = nn.Parameter(torch.zeros(lin.out_features, rank))
                self.A.append(a)
                self.B.append(b)
                k = len(self.targets)
                self.targets.append(lin)
                lin.register_forward_hook(
                    lambda m, inp, out, k=k: out + self._delta(k, inp[0]).to(out.dtype) if self.enabled else out)

    def _delta(self, k, x):
        return (x.float() @ self.A[k].t() @ self.B[k].t()) * self.scale

    def weight_delta(self, k):
        return (self.B[k] @ self.A[k]) * self.scale

    class _Merged:
        def __init__(self, lora):
            self.lora, self.saved = lora, []

        def __enter__(self):
            with torch.no_grad():
                for k, lin in enumerate(self.lora.targets):
                    self.saved.append(lin.weight.data.clone())
                    lin.weight.data = (lin.weight.data.float() + self.lora.weight_delta(k)).to(lin.weight.dtype)
            self.lora.enabled = False
            return self

        def __exit__(self, *exc):
            with torch.no_grad():
                for lin, w in zip(self.lora.targets, self.saved):
                    lin.weight.data = w
            self.lora.enabled = True

    def merged(self):
        return VisionLoRA._Merged(self)

    def state(self):
        """Adapters + the original (unmerged) target weights, for resuming."""
        return dict(A=[a.detach().cpu() for a in self.A], B=[b.detach().cpu() for b in self.B],
                    base=[lin.weight.detach().cpu().clone() for lin in self.targets], scale=self.scale,
                    rank=self.rank, alpha=self.alpha, layers=self.layers)

    @staticmethod
    def attach(policy, folder, device):
        """For inference: put the adapters saved in <folder>/lora.pt onto a loaded SmolVLA
        (no-op if the folder has none). Returns the VisionLoRA or None."""
        path = os.path.join(folder, "lora.pt")
        if not os.path.exists(path):
            return None
        st = torch.load(path, map_location="cpu", weights_only=False)
        vision = policy.model.vlm_with_expert.get_vlm_model().vision_model
        lora = VisionLoRA(vision, st["rank"], st["alpha"], st["layers"]).to(device)
        lora.load(st)
        return lora.eval()

    def load(self, st):
        with torch.no_grad():
            for a, v in zip(self.A, st["A"]):
                a.copy_(v)
            for b, v in zip(self.B, st["B"]):
                b.copy_(v)
            for lin, w in zip(self.targets, st["base"]):
                lin.weight.copy_(w.to(lin.weight.device, lin.weight.dtype))


def build_policy(args, ds_meta, device):
    from lerobot.configs.policies import PreTrainedConfig
    from lerobot.configs.types import FeatureType, PolicyFeature
    from lerobot.policies.smolvla.modeling_smolvla import SmolVLAPolicy
    from lerobot.policies.smolvla.processor_smolvla import make_smolvla_pre_post_processors

    cfg = PreTrainedConfig.from_pretrained(args.base)
    cams = {}
    for c in args.cameras:
        h, w, ch = ds_meta.features[f"observation.images.{c}"]["shape"]
        cams[f"observation.images.{c}"] = PolicyFeature(type=FeatureType.VISUAL, shape=(ch, h, w))
    state_dim = ds_meta.features["observation.state"]["shape"][0]          # 8 (dataset v2) or 12 (v3)
    cfg.input_features = {**cams, "observation.state": PolicyFeature(type=FeatureType.STATE, shape=(state_dim,))}
    cfg.output_features = {"action": PolicyFeature(type=FeatureType.ACTION, shape=(8,))}
    cfg.chunk_size = cfg.n_action_steps = CHUNK
    cfg.device = device
    cfg.push_to_hub = False
    cfg.repo_id = None
    policy = SmolVLAPolicy.from_pretrained(args.base, config=cfg)
    pre, post = make_smolvla_pre_post_processors(policy.config, dataset_stats=ds_meta.stats)

    vlm = policy.model.vlm_with_expert.get_vlm_model()
    dim = vlm.connector.modality_projection.proj.out_features
    head = DefectHead(dim)
    eyes = torch.load(args.eyes, map_location="cpu", weights_only=False)
    sd = eyes["state_dict"]
    for prefix, module in (("vision.", vlm.vision_model), ("connector.", vlm.connector)):
        part = {k[len(prefix):]: v for k, v in sd.items() if k.startswith(prefix)}
        module.load_state_dict({k: v.to(module.state_dict()[k].dtype) for k, v in part.items()}, strict=True)
    head.load_state_dict({k: v.float() for k, v in sd.items() if not k.startswith(("vision.", "connector."))},
                         strict=True)
    if tuple(eyes["classes"]) != CLASSES:
        raise SystemExit(f"{args.eyes} has classes {eyes['classes']}, expected {CLASSES}")

    # what trains: SmolVLA's own fine-tuning set (expert + projections; vision and VLM frozen)
    # plus, with --train-connector, the connector (from the defect loss only, see TokenTap)
    vlm.connector.requires_grad_(args.train_connector)
    policy.to(device)
    head.to(device)
    lora = VisionLoRA(vlm.vision_model, args.lora_rank, args.lora_alpha, args.lora_layers).to(device) \
        if args.lora_rank > 0 else None
    tap = TokenTap(vlm.connector, detach=args.train_connector)
    order = list(policy.config.image_features)
    pick_idx = [order.index(f"observation.images.{c}") for c in PICK_CAMERAS]
    return policy, pre, post, head, tap, pick_idx, eyes.get("threshold", 0.5), lora


def defect_logits(head, tap, pick_idx):
    if len(tap.tokens) < len(pick_idx) or max(pick_idx) >= len(tap.tokens):
        raise RuntimeError(f"expected one connector call per camera, got {len(tap.tokens)}")
    return head(tap.tokens[pick_idx[0]], tap.tokens[pick_idx[1]])


# ----------------------------------------------------------------------------------------------
# data
# ----------------------------------------------------------------------------------------------
def split_episodes(n_episodes, val_every):
    val = list(range(0, n_episodes, val_every))
    train = [e for e in range(n_episodes) if e % val_every]
    return train, val


def load_dataset(root, episodes, cameras, video_backend="pyav"):
    from lerobot.datasets.lerobot_dataset import LeRobotDataset, LeRobotDatasetMetadata
    chunk = [i / FPS for i in range(CHUNK)]
    delta = {"action": chunk}
    if "recovery" in LeRobotDatasetMetadata("local/conveyor_line", root=root).features:
        delta["recovery"] = chunk                    # per future step: masked when 1 (see strip)
    ds = LeRobotDataset("local/conveyor_line", root=root, episodes=episodes, video_backend=video_backend,
                        delta_timestamps=delta)
    drop = [k for k in ds.meta.video_keys if k.split(".")[-1] not in cameras]
    return ds, drop


def frame_table(ds):
    """Columns of the (episode-filtered) dataset, in the dataset's own index order."""
    hf = ds.hf_dataset.with_format(None)
    cols = {k: np.asarray(hf[k]) for k in ("episode_index", "frame_index", "phase", "defect_label")}
    cols["belt"] = np.asarray(hf["action"], dtype=np.float32)[:, 7]
    for k in ("phase", "defect_label"):
        cols[k] = cols[k].reshape(-1)
    return cols


GRASP_PHASES = (2, 3, 4, 5)                        # approach, descend, grasp, lift (record_demos.PHASES)


def sample_weights(cols, idle_weight, grasp_weight=1.0):
    """1 for every frame, idle_weight for frames where nothing happens and nothing is coming:
    teacher in 'run'/'end', nothing at the pick area and no belt change in the next chunk;
    grasp_weight for the grasp moments (approach, descend, grasp, lift)."""
    ep, belt, n = cols["episode_index"], cols["belt"], len(cols["belt"])
    change = np.zeros(n, bool)
    change[:-1] = (belt[1:] != belt[:-1]) & (ep[1:] == ep[:-1])
    # any change within the next CHUNK frames of the same episode
    csum = np.concatenate([[0], np.cumsum(change)])
    starts = np.flatnonzero(np.r_[True, ep[1:] != ep[:-1]])
    ends = np.r_[starts[1:], n]
    episode_end = np.repeat(ends, ends - starts)                  # end of each frame's episode
    idx = np.arange(n)
    upcoming = (csum[np.minimum(idx + CHUNK, episode_end)] - csum[idx]) > 0
    idle = np.isin(cols["phase"], IDLE_PHASES) & (cols["defect_label"] == 0) & ~upcoming
    w = np.where(idle, idle_weight, 1.0)
    grasp = np.isin(cols["phase"], GRASP_PHASES)
    w = np.where(grasp, grasp_weight, w)
    return w, idle, grasp


class WeightedStream(torch.utils.data.Sampler):
    """Endless weighted sampling with replacement; reseeded from the step on resume."""

    def __init__(self, weights, seed):
        self.w = torch.as_tensor(weights, dtype=torch.double)
        self.seed = seed

    def __iter__(self):
        g = torch.Generator().manual_seed(self.seed)
        while True:
            yield from torch.multinomial(self.w, 4096, replacement=True, generator=g).tolist()


def strip(batch, drop):
    for k in drop:
        batch.pop(k, None)
        batch.pop(f"{k}_is_pad", None)
    labels = batch.pop("defect_label").reshape(-1).long()
    rec = batch.pop("recovery", None)
    batch.pop("recovery_is_pad", None)
    if rec is not None:
        # future steps of a deliberately mis-aimed grasp: no action loss there (as padding)
        rec = rec.reshape(rec.shape[0], -1)
        batch["action_is_pad"] = batch["action_is_pad"] | (rec == 1)
    for k in ("phase", "source_seed"):
        batch.pop(k, None)
    return batch, labels


# ----------------------------------------------------------------------------------------------
# validation
# ----------------------------------------------------------------------------------------------
def pick_val_frames(cols, n, seed):
    """Fixed validation frames: a third around belt decisions (stopped / about to stop),
    a third with a bottle at the pick area, a third anything."""
    rng = np.random.default_rng(seed)
    stopped = np.flatnonzero(cols["belt"] < 0.5)
    judged = np.flatnonzero(cols["defect_label"] > 0)
    every = np.arange(len(cols["belt"]))
    take = lambda a, k: rng.choice(a, min(k, len(a)), replace=False) if len(a) else np.array([], int)
    idx = np.concatenate([take(stopped, n // 3), take(judged, n // 3), take(every, n - 2 * (n // 3))])
    return np.unique(idx)


def choose_threshold(p_def, labels, max_false=0.02):
    good = p_def[labels == GOOD]
    if len(good) == 0:
        return 0.5
    return float(min(max(np.quantile(good, 1 - max_false, method="higher") + 1e-6, 0.05), 0.95))


def defect_metrics(probs, labels, threshold):
    p = probs[:, DEFECT_IDX].sum(1)
    flagged = p >= threshold
    is_def, is_good, is_none = np.isin(labels, DEFECT_IDX), labels == GOOD, labels == 0
    pred = probs.argmax(1)
    f = lambda m: float(m.mean()) if m.size else None
    return dict(threshold=threshold, defect_recall=f(flagged[is_def]), good_false_flags=f(flagged[is_good]),
                none_flagged=f(flagged[is_none]), type_accuracy=f(pred[is_def] == labels[is_def]),
                accuracy=f(pred == labels),
                per_class={c: f(flagged[labels == k]) if k in DEFECT_IDX else f(pred[labels == k] == k)
                           for k, c in enumerate(CLASSES) if (labels == k).any()},
                frames=int(len(labels)))


@torch.no_grad()
def validate(policy, pre, post, head, tap, pick_idx, val_ds, drop, frames, batch_size, workers, device, threshold=None):
    """Validation on fixed held-out frames. Action loss uses fixed noise and flow times, so
    numbers are comparable between checkpoints; belt/arm come from the sampled action chunk."""
    policy.eval()
    head.eval()
    sub = torch.utils.data.Subset(val_ds, frames.tolist())
    dl = torch.utils.data.DataLoader(sub, batch_size=batch_size, num_workers=workers, shuffle=False)
    g = torch.Generator(device="cpu").manual_seed(1234)
    losses, probs, labels, belt_ok, belt_true, arm_err = [], [], [], [], [], []
    max_dim = policy.config.max_action_dim
    for batch in dl:
        batch, y = strip(batch, drop)
        gt_action = batch["action"].clone()                       # raw, for belt/arm errors
        pad = batch["action_is_pad"].clone()
        b = pre(batch)
        n = y.shape[0]
        noise = torch.randn(n, CHUNK, max_dim, generator=g).to(device)
        t = (torch.rand(n, generator=g) * 0.999 + 0.001).to(device)
        tap.clear()
        with torch.autocast("cuda", dtype=torch.bfloat16, enabled=device == "cuda"):
            loss, _ = policy.forward(b, noise=noise, time=t, reduction="none")
            logits = defect_logits(head, tap, pick_idx)
        losses.append(loss.float().cpu())
        probs.append(F.softmax(logits.float(), 1).cpu())
        labels.append(y)
        tap.clear()
        with torch.autocast("cuda", dtype=torch.bfloat16, enabled=device == "cuda"):
            chunk = policy.predict_action_chunk(b)
        chunk = post(chunk).float().cpu()                         # (n, CHUNK, 8) raw units
        belt_pred = chunk[:, 0, 7] > 0.5
        belt_gt = gt_action[:, 0, 7] > 0.5
        belt_ok.append((belt_pred == belt_gt).float())
        belt_true.append(belt_gt)
        valid = ~pad[:, :10]
        err = (chunk[:, :10, :7] - gt_action[:, :10, :7]).abs().mean(-1)
        arm_err.append((err * valid).sum(1) / valid.sum(1).clamp_min(1))
    policy.train()
    head.train()
    probs, labels = torch.cat(probs).numpy(), torch.cat(labels).numpy()
    if threshold is None:
        threshold = choose_threshold(probs[:, DEFECT_IDX].sum(1), labels)
    ok, bt = torch.cat(belt_ok), torch.cat(belt_true)
    return dict(action_loss=float(torch.cat(losses).mean()),
                belt_accuracy=float(ok.mean()),
                belt_accuracy_stopped=float(ok[~bt].mean()) if (~bt).any() else None,
                belt_accuracy_running=float(ok[bt].mean()) if bt.any() else None,
                arm_l1_first10=float(torch.cat(arm_err).mean()),
                defect=defect_metrics(probs, labels, threshold))


# ----------------------------------------------------------------------------------------------
# checkpoints
# ----------------------------------------------------------------------------------------------
def save_model(folder, policy, pre, post, head, meta, lora=None):
    os.makedirs(folder, exist_ok=True)
    pm = os.path.join(folder, "pretrained_model")
    policy.save_pretrained(pm)                     # the vision weights WITHOUT the adapters
    if lora is not None:
        torch.save(lora.state(), os.path.join(folder, "lora.pt"))
    pre.save_pretrained(pm)
    post.save_pretrained(pm)
    torch.save(dict(state_dict=head.state_dict(), classes=CLASSES, pick_cameras=PICK_CAMERAS, **meta),
               os.path.join(folder, "defect_head.pt"))


def save_checkpoint(out, name, policy, pre, post, head, opt, sched, step, history, args, meta, lora=None):
    final = os.path.join(out, "checkpoints", name)
    tmp = final + ".tmp"
    shutil.rmtree(tmp, ignore_errors=True)
    save_model(tmp, policy, pre, post, head, meta, lora)
    torch.save(dict(optimizer=opt.state_dict(), scheduler=sched.state_dict(), step=step, history=history,
                    args=vars(args), rng=torch.get_rng_state(),
                    cuda_rng=torch.cuda.get_rng_state() if torch.cuda.is_available() else None),
               os.path.join(tmp, "training_state.pt"))
    shutil.rmtree(final, ignore_errors=True)
    os.replace(tmp, final)


def load_checkpoint(folder, policy, head, opt, sched, device, lora=None):
    from safetensors.torch import load_file
    sd = load_file(os.path.join(folder, "pretrained_model", "model.safetensors"), device="cpu")
    missing, unexpected = policy.load_state_dict(sd, strict=False)          # copies into the GPU tensors in place
    del sd
    if unexpected or [m for m in missing if "lm_head" not in m]:
        raise SystemExit(f"checkpoint {folder} doesn't fit the model (missing {missing[:5]}, unexpected {unexpected[:5]})")
    head.load_state_dict(torch.load(os.path.join(folder, "defect_head.pt"), map_location=device,
                                    weights_only=False)["state_dict"])
    if lora is not None:
        lp = os.path.join(folder, "lora.pt")
        if not os.path.exists(lp):
            raise SystemExit(f"{folder} has no lora.pt but this run uses LoRA (--lora-rank 0 to resume without)")
        lora.load(torch.load(lp, map_location="cpu", weights_only=False))
    st = torch.load(os.path.join(folder, "training_state.pt"), map_location="cpu", weights_only=False)
    st_step, st_history = st["step"], st["history"]
    opt.load_state_dict(st["optimizer"])
    sched.load_state_dict(st["scheduler"])
    torch.set_rng_state(st["rng"])
    if st.get("cuda_rng") is not None and torch.cuda.is_available():
        torch.cuda.set_rng_state(st["cuda_rng"])
    del st
    free_gpu_cache()
    return st_step, st_history


# ----------------------------------------------------------------------------------------------
# batch size
# ----------------------------------------------------------------------------------------------
def free_gpu_cache():
    import gc
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()


def fit_batch_size(policy, pre, head, tap, pick_idx, ds, drop, params, opt, device, limit=None,
                   candidates=(64, 48, 32, 24, 16, 12, 10, 8, 6, 4, 3, 2), max_bs=None):
    """Largest micro-batch whose forward + backward, plus the AdamW state (two buffers per trained
    weight, allocated at the first optimizer step), stays below 80 % of the GPU's memory.
    `limit`: a micro-batch that already ran out of memory in an earlier run (only smaller ones are tried)."""
    if device != "cuda":
        return 2
    total = torch.cuda.get_device_properties(0).total_memory
    have_state = any(len(opt.state.get(q, {})) for q in params)
    opt_bytes = 0 if have_state else sum(2 * q.numel() * q.element_size() for q in params)
    if limit:
        candidates = tuple(c for c in candidates if c < limit) or (2,)
    if max_bs:                                    # never more than one optimizer step's worth of frames
        candidates = tuple(c for c in candidates if c <= max_bs) or (2,)
    samples = [ds[i] for i in np.linspace(0, len(ds) - 1, max(candidates)).astype(int)]
    for bs in candidates:
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats()
        try:
            batch = torch.utils.data.default_collate(samples[:bs])
            batch, y = strip(batch, drop)
            b = pre(batch)
            tap.clear()
            with torch.autocast("cuda", dtype=torch.bfloat16):
                loss, _ = policy.forward(b)
                loss = loss + F.cross_entropy(defect_logits(head, tap, pick_idx).float(), y.to(device))
            loss.backward()
            peak = torch.cuda.max_memory_allocated() + opt_bytes
            for p in params:
                p.grad = None
            tap.clear()
            batch = b = loss = None
            free_gpu_cache()
            if peak < 0.80 * total:
                print(f"micro-batch {bs}: peak GPU memory {peak / 2**30:.1f} of {total / 2**30:.1f} GB "
                      f"(incl. {opt_bytes / 2**30:.1f} GB optimizer state)", flush=True)
                return bs
            print(f"micro-batch {bs}: peak {peak / 2**30:.1f} GB, too close to {total / 2**30:.1f} GB", flush=True)
        except torch.OutOfMemoryError:
            print(f"micro-batch {bs}: out of GPU memory", flush=True)
        for p in params:
            p.grad = None
        tap.clear()
        batch = b = loss = None
        torch.cuda.empty_cache()
    raise SystemExit("not even a micro-batch of 2 fits on this GPU")


def out_of_memory(out, bs, step):
    """GPU memory ran out mid-training: remember that this micro-batch is too big and exit with
    OOM_EXIT. Nothing since the last checkpoint is saved (the state may be half-updated); the runner
    starts again, which resumes from that checkpoint with a smaller micro-batch (the effective batch,
    and so the training, stays the same)."""
    os.makedirs(out, exist_ok=True)
    with open(os.path.join(out, "batch_limit.txt"), "w") as f:
        f.write(str(bs))
    print(f"\nGPU out of memory at step {step} with micro-batch {bs}: the next start uses a smaller one "
          "and continues from the last checkpoint.", flush=True)
    sys.exit(OOM_EXIT)


# ----------------------------------------------------------------------------------------------
def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--dataset", default=os.path.join(REPO, "lerobot_data", "conveyor_v3"))
    p.add_argument("--eyes", default=os.path.join(REPO, "training_output", "eyes", "finetuned", "best.pt"))
    p.add_argument("--base", default=DEFAULT_BASE, help="SmolVLA checkpoint to start from (HF id or folder)")
    p.add_argument("--out", default=os.path.join(REPO, "training_output", "joint_v3"))
    p.add_argument("--cameras", nargs="+", default=list(DEFAULT_CAMERAS), choices=list(DEFAULT_CAMERAS))
    p.add_argument("--steps", type=int, default=40000, help="optimizer steps")
    p.add_argument("--batch-size", default="auto", help="frames per GPU step, or 'auto' (fit the GPU)")
    p.add_argument("--effective-batch", type=int, default=32, help="frames per optimizer step (gradient accumulation)")
    p.add_argument("--lr", type=float, default=1e-4)
    p.add_argument("--lr-head", type=float, default=1e-4)
    p.add_argument("--lr-connector", type=float, default=2e-5)
    p.add_argument("--warmup", type=int, default=1000)
    p.add_argument("--min-lr", type=float, default=2.5e-6)
    p.add_argument("--defect-weight", type=float, default=0.2)
    p.add_argument("--idle-weight", type=float, default=0.3)
    p.add_argument("--grasp-weight", type=float, default=2.0,
                   help="sampling weight of grasp moments (v3 data already has twice the share of v2: "
                        "together about 3x as many grasp frames per step as the first training)")
    p.add_argument("--lora-rank", type=int, default=8, help="LoRA rank on the vision encoder (0 = frozen eyes)")
    p.add_argument("--lora-alpha", type=float, default=16.0)
    p.add_argument("--lora-layers", type=int, default=4, help="LoRA on the last n of the 12 vision layers")
    p.add_argument("--lr-lora", type=float, default=5e-5)
    p.add_argument("--train-connector", action="store_true")
    p.add_argument("--save-every", type=int, default=2000)
    p.add_argument("--log-every", type=int, default=50)
    p.add_argument("--val-every-episode", type=int, default=20, help="every n-th episode is held out")
    p.add_argument("--val-frames", type=int, default=600)
    p.add_argument("--workers", type=int, default=6)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--no-resume", action="store_true", help="start again even if a checkpoint exists")
    p.add_argument("--video-backend", default="pyav", choices=["pyav", "torchcodec"],
                   help="video decoder for the dataset (torchcodec is faster where its FFmpeg libraries load)")
    p.add_argument("--hub-repo", default=None, help="private Hugging Face model repo for checkpoints, e.g. you/smolvla-conveyor-joint-v3")
    p.add_argument("--hub-milestone-every", type=int, default=10000,
                   help="also keep a model-only snapshot on the Hub every n steps (0 = none)")
    p.add_argument("--hub-no-squash", action="store_true",
                   help="keep every uploaded version in the repo history (uses much more Hub storage)")
    p.add_argument("--self-check", action="store_true",
                   help="tiny run of everything: train, checkpoint, resume, validate, save (minutes)")
    args = p.parse_args()

    if args.self_check:
        args.out = args.out.rstrip("/") + "_self_check"
        lim = os.path.join(args.out, "batch_limit.txt")         # kept: a micro-batch that ran out of memory
        lim = open(lim).read() if os.path.exists(lim) else None
        shutil.rmtree(args.out, ignore_errors=True)
        if lim:
            os.makedirs(args.out, exist_ok=True)
            open(os.path.join(args.out, "batch_limit.txt"), "w").write(lim)
        args.steps, args.save_every, args.log_every, args.warmup = 6, 3, 1, 2
        args.val_frames, args.effective_batch = 12, 4
    torch.manual_seed(args.seed)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True
    os.makedirs(args.out, exist_ok=True)

    # ---- Hugging Face Hub: resume from its latest checkpoint, back up every new one ----
    hub = None
    if args.hub_repo and not args.self_check:
        from vla_training.hub_sync import HubSync, restore_latest
        restore_latest(args.hub_repo, args.out)
        hub = HubSync(args.hub_repo, os.path.join(args.out, "hub_staging"), squash=not args.hub_no_squash,
                      log=lambda m: print(m, flush=True))
        print(f"checkpoints are also backed up to https://huggingface.co/{args.hub_repo} (private)", flush=True)

    # ---- data ----
    from lerobot.datasets.lerobot_dataset import LeRobotDatasetMetadata
    meta = LeRobotDatasetMetadata("local/conveyor_line", root=args.dataset)
    train_eps, val_eps = split_episodes(meta.total_episodes, args.val_every_episode)
    if args.self_check:
        train_eps, val_eps = train_eps[:3], val_eps[:1]
    train_ds, drop = load_dataset(args.dataset, train_eps, args.cameras, args.video_backend)
    val_ds, _ = load_dataset(args.dataset, val_eps, args.cameras, args.video_backend)
    cols = frame_table(train_ds)
    if len(cols["belt"]) != len(train_ds):
        raise SystemExit(f"frame table ({len(cols['belt'])}) and dataset ({len(train_ds)}) differ")
    weights, idle, grasp = sample_weights(cols, args.idle_weight, args.grasp_weight)
    val_frames = pick_val_frames(frame_table(val_ds), args.val_frames, args.seed)
    print(f"dataset: {meta.total_episodes} episodes, {meta.total_frames} frames; train {len(train_eps)} episodes "
          f"({len(train_ds)} frames, {idle.mean():.0%} idle at weight {args.idle_weight}, {grasp.mean():.0%} grasp "
          f"moments at weight {args.grasp_weight} -> {(weights * grasp).sum() / weights.sum():.0%} of the samples), "
          f"validation {len(val_eps)} episodes ({len(val_frames)} fixed frames); cameras {args.cameras}", flush=True)

    # ---- model ----
    policy, pre, post, head, tap, pick_idx, eye_threshold, lora = build_policy(args, meta, device)
    groups = [dict(params=[q for q in policy.get_optim_params() if q.requires_grad and
                           not any(q is c for c in policy.model.vlm_with_expert.get_vlm_model().connector.parameters())],
                   lr=args.lr, weight_decay=1e-10),
              dict(params=list(head.parameters()), lr=args.lr_head, weight_decay=0.01)]
    if args.train_connector:
        groups.append(dict(params=list(policy.model.vlm_with_expert.get_vlm_model().connector.parameters()),
                           lr=args.lr_connector, weight_decay=0.01))
    if lora is not None:
        groups.append(dict(params=list(lora.parameters()), lr=args.lr_lora, weight_decay=0.0))
    params = [q for g in groups for q in g["params"]]
    n_train = sum(q.numel() for q in params)
    dtypes = sorted({str(q.dtype) for q in params})
    print(f"model: {sum(q.numel() for q in policy.parameters()) / 1e6:.0f} M parameters, {n_train / 1e6:.1f} M trained "
          f"({dtypes}); vision + connector from {os.path.relpath(args.eyes, REPO) if args.eyes.startswith(REPO) else args.eyes}"
          f"{' (connector trained by the defect loss)' if args.train_connector else ' (connector frozen)'}"
          f"{f'; vision LoRA rank {args.lora_rank} on the last {args.lora_layers} layers' if lora else '; vision frozen'}",
          flush=True)
    opt = torch.optim.AdamW(groups, betas=(0.9, 0.95), eps=1e-8)
    base_lrs = [g["lr"] for g in groups]

    def lr_factor(s):
        if s < args.warmup:
            return (s + 1) / args.warmup
        prog = min((s - args.warmup) / max(args.steps - args.warmup, 1), 1.0)
        return (args.min_lr / args.lr) + (1 - args.min_lr / args.lr) * 0.5 * (1 + math.cos(math.pi * prog))

    sched = torch.optim.lr_scheduler.LambdaLR(opt, lr_factor)

    # ---- resume ----
    step, history = 0, []
    last = os.path.join(args.out, "checkpoints", "last")
    if os.path.exists(os.path.join(last, "training_state.pt")) and not args.no_resume:
        step, history = load_checkpoint(last, policy, head, opt, sched, device, lora)
        print(f"resumed from {last} at step {step}", flush=True)

    # ---- batch size ----
    limit_file = os.path.join(args.out, "batch_limit.txt")
    limit = int(open(limit_file).read()) if os.path.exists(limit_file) else None
    if args.batch_size == "auto" or (limit and int(args.batch_size) >= limit):
        bs = fit_batch_size(policy, pre, head, tap, pick_idx, train_ds, drop, params, opt, device, limit,
                            max_bs=args.effective_batch)
    else:
        bs = int(args.batch_size)
    accum = max(1, round(args.effective_batch / bs))
    print(f"batch: {bs} frames x {accum} accumulation = {bs * accum} per step; {args.steps} steps "
          f"(~{args.steps * bs * accum / len(train_ds):.1f} passes over the training frames)", flush=True)

    head_meta = dict(cameras=args.cameras, base=args.base, eyes=os.path.basename(args.eyes),
                     eye_threshold=eye_threshold, threshold=eye_threshold,
                     wrist_camera="tilted" if "recovery" in meta.features else "original")
    best = min([h["val"]["action_loss"] for h in history if "val" in h], default=float("inf"))

    def checkpoint(name="last"):
        save_checkpoint(args.out, name, policy, pre, post, head, opt, sched, step, history, args, head_meta, lora)

    log_file = os.path.join(REPO, "joint_training_log.txt")

    def hub_push(new_best=False):
        """Queue the checkpoint just saved for upload (returns at once)."""
        if hub is None:
            return
        ck = os.path.join(args.out, "checkpoints")
        vals = [h for h in history if "val" in h]
        best_rec = min(vals, key=lambda h: h["val"]["action_loss"]) if vals else None
        state = dict(last_step=step, steps_total=args.steps, best_step=best_rec["step"] if best_rec else None,
                     best_action_loss=best_rec["val"]["action_loss"] if best_rec else None,
                     last_validation=vals[-1]["val"] if vals else None,
                     updated=time.strftime("%Y-%m-%d %H:%M:%S %Z"), args=vars(args))
        extras = [(os.path.join(args.out, "history.json"), "history.json"), (log_file, "joint_training_log.txt")]
        hub.push_folder(os.path.join(ck, "last"), "checkpoints/last", f"step {step}: checkpoint", extra_files=extras,
                        state=state)
        if new_best and os.path.isdir(os.path.join(ck, "best")):
            hub.push_folder(os.path.join(ck, "best"), "checkpoints/best",
                            f"step {step}: best (validation action loss {best:.4f})", ignore=("training_state.pt",))
        if args.hub_milestone_every and step % args.hub_milestone_every == 0:
            hub.push_folder(os.path.join(ck, "last"), f"milestones/step_{step:06d}", f"step {step}: milestone",
                            ignore=("training_state.pt",))

    def hub_wait(what, timeout):
        if hub is None:
            return
        print(f"waiting for the Hub upload of {what} ({hub.pending()} queued) ...", flush=True)
        ok = hub.wait(timeout)
        print(f"  Hub: {'everything uploaded' if ok and not hub.failed else 'NOT complete'}"
              f"{'; failed: ' + '; '.join(hub.failed) if hub.failed else ''}", flush=True)

    stop = {"now": False}

    def on_signal(sig, frame):
        if stop["now"]:
            raise KeyboardInterrupt
        stop["now"] = True
        print("\nstopping after this step and saving a checkpoint (Ctrl+C again to quit at once) ...", flush=True)

    signal.signal(signal.SIGINT, on_signal)

    def make_loader():
        sampler = WeightedStream(weights, seed=args.seed * 1_000_003 + step)
        return torch.utils.data.DataLoader(train_ds, batch_size=bs, sampler=sampler, num_workers=args.workers,
                                           pin_memory=device == "cuda", persistent_workers=args.workers > 0,
                                           prefetch_factor=4 if args.workers > 0 else None, drop_last=True)

    dl = make_loader()
    it = iter(dl)
    loader_restarts = 0
    policy.train()
    head.train()
    t0, t_log, run_steps = time.time(), time.time(), 0
    sums = dict(loss=0.0, action=0.0, defect=0.0, n=0)
    while step < args.steps and not stop["now"]:
        opt.zero_grad(set_to_none=True)
        broken = False
        for _ in range(accum):
            try:
                raw = next(it)
            except Exception as e:               # Ctrl+C also stops the data workers: save what we have
                if stop["now"]:
                    broken = True
                    break
                # a data worker died (e.g. its shared memory was removed by the OS): start fresh workers
                # and carry on; the batch is drawn again, so the training itself is unaffected
                loader_restarts += 1
                if loader_restarts > 20:
                    raise
                lines = [l.strip() for l in str(e).splitlines() if l.strip()]
                cause = lines[-1][:200] if len(lines) > 1 else ""     # the worker's own error, the useful part
                print(f"  data loading failed at step {step} ({type(e).__name__}: {lines[0][:120] if lines else ''}"
                      f"{' -> ' + cause if cause else ''}); restarting the data workers ({loader_restarts}/20)",
                      flush=True)
                del it, dl
                free_gpu_cache()
                time.sleep(5)
                dl = make_loader()
                it = iter(dl)
                raw = next(it)
            batch, y = strip(raw, drop)
            try:
                b = pre(batch)
                tap.clear()
                with torch.autocast("cuda", dtype=torch.bfloat16, enabled=device == "cuda"):
                    action_loss, _ = policy.forward(b)
                    d_loss = F.cross_entropy(defect_logits(head, tap, pick_idx).float(), y.to(device),
                                             label_smoothing=0.05)
                    loss = action_loss + args.defect_weight * d_loss
                (loss / accum).backward()
            except torch.OutOfMemoryError:
                out_of_memory(args.out, bs, step)
            tap.clear()
            sums["loss"] += loss.item()
            sums["action"] += action_loss.item()
            sums["defect"] += d_loss.item()
            sums["n"] += 1
        if broken:                               # half-accumulated step: dropped, the checkpoint is at `step`
            break
        torch.nn.utils.clip_grad_norm_(params, 10.0)
        opt.step()
        sched.step()
        step += 1
        run_steps += 1
        if not all(math.isfinite(sums[k]) for k in ("loss",)):
            raise SystemExit(f"loss became {sums['loss']} at step {step}; lower --lr and resume from the last checkpoint")
        if step % args.log_every == 0 or step == args.steps:
            n = max(sums["n"], 1)
            per = (time.time() - t0) / run_steps
            print(f"step {step}/{args.steps}  loss {sums['loss'] / n:.4f} (action {sums['action'] / n:.4f}, defect "
                  f"{sums['defect'] / n:.3f})  lr {sched.get_last_lr()[0]:.2e}  {per:.2f} s/step, "
                  f"about {per * (args.steps - step) / 3600:.1f} h left", flush=True)
            sums = dict(loss=0.0, action=0.0, defect=0.0, n=0)
        if step % args.save_every == 0 or step == args.steps:
            try:
                v = validate(policy, pre, post, head, tap, pick_idx, val_ds, drop, val_frames, bs,
                             min(args.workers, 4), device)
            except torch.OutOfMemoryError:
                out_of_memory(args.out, bs, step)
            free_gpu_cache()
            head_meta["threshold"] = v["defect"]["threshold"]
            history.append(dict(step=step, hours=(time.time() - t0) / 3600, val=v))
            d = v["defect"]
            print(f"  validation @ {step}: action loss {v['action_loss']:.4f}, belt right {v['belt_accuracy']:.3f} "
                  f"(stopped {v['belt_accuracy_stopped']}, running {v['belt_accuracy_running']}), arm L1 "
                  f"{v['arm_l1_first10']:.4f}; defects caught {d['defect_recall']} at {d['good_false_flags']} "
                  f"false flags", flush=True)
            checkpoint("last")
            new_best = False
            if v["action_loss"] < best and not args.self_check:     # self-check: one checkpoint is enough
                best = v["action_loss"]
                checkpoint("best")
                new_best = True
            with open(os.path.join(args.out, "history.json"), "w") as f:
                json.dump(history, f, indent=1)
            hub_push(new_best)
            if args.self_check and step == args.save_every:
                # resume test: reload the checkpoint just written into the live model
                s2, _ = load_checkpoint(os.path.join(args.out, "checkpoints", "last"), policy, head, opt, sched, device,
                                        lora)
                assert s2 == step, (s2, step)
                print(f"  self-check: checkpoint at step {step} reloaded", flush=True)

    if stop["now"] and step < args.steps:
        checkpoint("last")
        with open(os.path.join(args.out, "history.json"), "w") as f:
            json.dump(history, f, indent=1)
        hub_push()
        hub_wait("the stop checkpoint", 1800)
        print(f"stopped at step {step}; run again to continue from there.")
        sys.exit(130)

    # ---- final: the best checkpoint (lowest validation action loss) becomes final/ ----
    src = os.path.join(args.out, "checkpoints", "best" if os.path.exists(os.path.join(args.out, "checkpoints", "best")) else "last")
    final = os.path.join(args.out, "final")
    shutil.rmtree(final, ignore_errors=True)
    shutil.copytree(src, final, ignore=shutil.ignore_patterns("training_state.pt"))
    best_rec = min((h for h in history if "val" in h), key=lambda h: h["val"]["action_loss"])
    report = dict(steps=step, best_step=best_rec["step"], final_from=os.path.basename(src), cameras=args.cameras,
                  batch=dict(micro=bs, accumulation=accum), dataset=dict(episodes=meta.total_episodes,
                  frames=meta.total_frames, train_episodes=len(train_eps), val_episodes=len(val_eps)),
                  args=vars(args), best_validation=best_rec["val"], last_validation=history[-1]["val"])
    with open(os.path.join(args.out, "report.json"), "w") as f:
        json.dump(report, f, indent=1)
    v = best_rec["val"]
    if hub is not None:
        hub.push_folder(final, "final", f"final: step {step}, best step {best_rec['step']}",
                        extra_files=[(os.path.join(args.out, "report.json"), "report.json"),
                                     (os.path.join(args.out, "history.json"), "history.json"),
                                     (log_file, "joint_training_log.txt")],
                        state=dict(last_step=step, steps_total=args.steps, best_step=best_rec["step"],
                                   best_action_loss=best_rec["val"]["action_loss"], finished=True,
                                   updated=time.strftime("%Y-%m-%d %H:%M:%S %Z"), args=vars(args)))
        hub_wait("the final model", 3 * 3600)
    print(f"\nDONE: {step} steps. Best checkpoint: step {best_rec['step']} -> {final}")
    print(f"  validation: action loss {v['action_loss']:.4f}, belt decision right {v['belt_accuracy']:.3f}, "
          f"defects caught {v['defect']['defect_recall']} at {v['defect']['good_false_flags']} good false flags")


if __name__ == "__main__":
    main()
