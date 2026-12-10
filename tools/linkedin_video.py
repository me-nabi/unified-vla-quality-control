"""The LinkedIn showcase video (2:30, 1080x1350 portrait, 30 fps), edited from the showcase recordings.

    .venv/bin/python tools/linkedin_video.py assets      # cinematic b-roll rendered from the recorded scenes
    .venv/bin/python tools/linkedin_video.py edit        # the cut -> recordings/showcase/linkedin/vla_defect_rejection_linkedin.mp4
    .venv/bin/python tools/linkedin_video.py edit --preview 62.0 70.5 100   # stills at these times, to check the cut

Footage: recordings/showcase/clips/*.mp4 (tools/showcase_video.py clips) and the assets below. Every number on screen
comes from training_output/hub_v4/eval_200/results.json and docs/DATASET_V4.md / docs/CLOUD_TRAINING.md.
"""
import argparse
import os
import subprocess
import sys

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, REPO)
sys.path.insert(0, os.path.join(REPO, "tools"))
os.environ.setdefault("MUJOCO_GL", "egl")

import numpy as np

SHOW = os.path.join(REPO, "recordings", "showcase")
CLIPS = os.path.join(SHOW, "clips")
OUTDIR = os.path.join(SHOW, "linkedin")
ASSETS = os.path.join(OUTDIR, "assets")
W, H, FPS, SRC_FPS = 1080, 1350, 30, 20

# name: (scene, camera, first frame, last frame)  -- rendered full-bleed portrait from the recorded physics
BROLL = {
    "hook_closeup":  (300163, "pick_closeup", 190, 300),
    "title_orbit":   (300196, "orbit", 0, 240),
    "train_lowhero": (300196, "low_hero", 280, 560),
    "replay_hero":   (300163, "hero_34", 250, 372),
    "replay_low":    (300163, "low_hero", 250, 372),
    "replay_box":    (300163, "reject_box", 250, 372),
    "results_orbit": (300163, "orbit", 380, 800),
    "outro_wide":    (300196, "wide_high", 560, 841),
}
GRID = (300163, ["agentview", "robot0_eye_in_hand", "pick_front", "pick_back"], 150, 540)


def _writer(path, w, h, fps):
    return subprocess.Popen(["ffmpeg", "-y", "-loglevel", "error", "-f", "rawvideo", "-pix_fmt", "rgb24",
                             "-s", f"{w}x{h}", "-r", str(fps), "-i", "-", "-c:v", "libx264", "-preset", "slow",
                             "-crf", "16", "-pix_fmt", "yuv420p", path], stdin=subprocess.PIPE)


def assets(args):
    """one process per scene: two simulators (= two OpenGL contexts) in one process render each other's scene wrong"""
    os.makedirs(ASSETS, exist_ok=True)
    if args.seed is None:
        for seed in sorted({v[0] for v in BROLL.values()} | {GRID[0]}):
            subprocess.run([sys.executable, os.path.abspath(__file__), "assets", "--seed", str(seed)]
                           + (["--force"] if args.force else []), check=True)
        return
    import showcase_video as S
    replays = {}

    def rp(seed):
        if seed not in replays:
            replays[seed] = S.Replay(os.path.join(SHOW, f"scene_{seed}"))
        return replays[seed]
    for name, (seed, cam, a, b) in BROLL.items():
        if seed != args.seed:
            continue
        path = os.path.join(ASSETS, f"{name}.mp4")
        if os.path.exists(path) and not args.force:
            continue
        r = rp(seed)
        ff = _writer(path, W, H, SRC_FPS)
        for i in range(a, min(b, len(r.states) - 1) + 1):
            ff.stdin.write(np.ascontiguousarray(r.frame(cam, i, (W, H))).tobytes())
        ff.stdin.close(); ff.wait()
        print("saved", path, flush=True)
    path = os.path.join(ASSETS, "model_inputs.mp4")
    if GRID[0] == args.seed and (not os.path.exists(path) or args.force):
        seed, cams, a, b = GRID
        r = rp(seed)
        ff = _writer(path, 1080, 1080, SRC_FPS)
        for i in range(a, b + 1):
            r.set(i)
            tiles = [r.sim.render(camera_name=c, width=540, height=540)[::-1] for c in cams]
            ff.stdin.write(np.ascontiguousarray(np.vstack([np.hstack(tiles[:2]), np.hstack(tiles[2:])])).tobytes())
        ff.stdin.close(); ff.wait()
        print("saved", path, flush=True)


# ----------------------------------------------------------------------------------------------------------
# editing toolkit
# ----------------------------------------------------------------------------------------------------------
FONT = "/usr/share/fonts/truetype/lato/Lato-{}.ttf"
ACCENT = (255, 196, 48)          # safety yellow, as in the scene
RED, GREEN, BLUE = (240, 72, 64), (80, 214, 120), (90, 175, 255)
INK = (10, 11, 14)


def font(weight, size):
    from PIL import ImageFont
    return ImageFont.truetype(FONT.format(weight), size)


def ease(x):
    x = min(max(x, 0.0), 1.0)
    return 1 - (1 - x) ** 3


def ramp(t, t0, d):
    return ease((t - t0) / d) if d > 0 else float(t >= t0)


class Reader:
    """sequential frames from an mp4: get(src_time) reads forward as needed (sources are only played forwards)"""
    def __init__(self, path, start=0.0):
        import json
        info = subprocess.run(["ffprobe", "-v", "error", "-select_streams", "v:0", "-show_entries",
                               "stream=width,height,r_frame_rate", "-of", "json", path], capture_output=True, text=True)
        st = json.loads(info.stdout)["streams"][0]
        self.w, self.h = st["width"], st["height"]
        num, den = st["r_frame_rate"].split("/")
        self.fps = float(num) / float(den)
        self.start = start
        self.p = subprocess.Popen(["ffmpeg", "-loglevel", "error", "-ss", f"{start:.3f}", "-i", path, "-f", "rawvideo",
                                   "-pix_fmt", "rgb24", "-"], stdout=subprocess.PIPE)
        self.idx, self.frame = -1, None

    def get(self, t):
        """frame at source time t (s, absolute in the file)"""
        want = max(0, int(round((t - self.start) * self.fps)))
        n = self.w * self.h * 3
        while self.idx < want:
            buf = self.p.stdout.read(n)
            if len(buf) < n:
                break
            self.frame = np.frombuffer(buf, np.uint8).reshape(self.h, self.w, 3)
            self.idx += 1
        return self.frame

    def close(self):
        self.p.stdout.close(); self.p.kill(); self.p.wait()


def fit(img, w, h, zoom=1.0):
    """cover-fit + centre crop (+ zoom) to w x h"""
    import cv2
    ih, iw = img.shape[:2]
    s = max(w / iw, h / ih) * zoom
    r = cv2.resize(img, (int(np.ceil(iw * s)), int(np.ceil(ih * s))), interpolation=cv2.INTER_AREA if s < 1 else cv2.INTER_CUBIC)
    y0, x0 = (r.shape[0] - h) // 2, (r.shape[1] - w) // 2
    return r[y0:y0 + h, x0:x0 + w]


def shade(img, amount):
    return (img.astype(np.float32) * (1 - amount)).astype(np.uint8)


def gradient(h, top, bottom):
    """vertical alpha ramp (h,1,1) from top to bottom alpha"""
    return np.linspace(top, bottom, h, dtype=np.float32)[:, None, None]


class Text:
    """a block of text lines rendered once to RGBA, composited with alpha / slide"""
    cache = {}

    def __init__(self, lines, width=W - 120, align="left", spacing=10):
        """lines: [(text, weight, size, colour)]"""
        from PIL import Image, ImageDraw
        key = (tuple(lines), width, align, spacing)
        if key in Text.cache:
            self.rgba = Text.cache[key]
            return
        heights = [font(wt, sz).getbbox("Ag")[3] + spacing for _, wt, sz, _ in lines]
        im = Image.new("RGBA", (width, sum(heights) + 10), (0, 0, 0, 0))
        d = ImageDraw.Draw(im)
        y = 0
        for (txt, wt, sz, col), hh in zip(lines, heights):
            f = font(wt, sz)
            x = 0 if align == "left" else (width - d.textlength(txt, font=f)) / 2
            d.text((x, y), txt, font=f, fill=tuple(col) + (255,))
            y += hh
        self.rgba = np.asarray(im).astype(np.float32)
        Text.cache[key] = self.rgba

    @property
    def size(self):
        return self.rgba.shape[1], self.rgba.shape[0]

    def draw(self, img, x, y, alpha=1.0):
        if alpha <= 0:
            return
        x, y = int(x), int(y)
        h, w = self.rgba.shape[:2]
        x0, y0, x1, y1 = max(x, 0), max(y, 0), min(x + w, img.shape[1]), min(y + h, img.shape[0])
        if x1 <= x0 or y1 <= y0:
            return
        src = self.rgba[y0 - y:y1 - y, x0 - x:x1 - x]
        a = src[..., 3:] / 255.0 * alpha
        reg = img[y0:y1, x0:x1].astype(np.float32)
        img[y0:y1, x0:x1] = (reg * (1 - a) + src[..., :3] * a).astype(np.uint8)


def box(img, x0, y0, x1, y1, col, alpha):
    x0, y0, x1, y1 = (int(v) for v in (x0, y0, x1, y1))
    if alpha <= 0 or x1 <= x0 or y1 <= y0:
        return
    reg = img[y0:y1, x0:x1].astype(np.float32)
    img[y0:y1, x0:x1] = (reg * (1 - alpha) + np.array(col, np.float32) * alpha).astype(np.uint8)


# ----------------------------------------------------------------------------------------------------------
# segments: each is (duration, render(t_local, total_t) -> frame)
# ----------------------------------------------------------------------------------------------------------
class Seg:
    def __init__(self, dur, name):
        self.dur, self.name = dur, name

    def open(self):
        pass

    def close(self):
        pass


def clip_path(seed):
    import json
    idx = json.load(open(os.path.join(CLIPS, "index.json")))
    return os.path.join(CLIPS, idx[str(seed)]["file"])


def speed_map(pieces):
    """pieces: [(src_from, src_to, speed)] -> (duration, f(t_local) -> src time)"""
    spans, t = [], 0.0
    for a, b, sp in pieces:
        d = (b - a) / sp
        spans.append((t, t + d, a, sp))
        t += d

    def f(tl):
        for t0, t1, a, sp in spans:
            if tl < t1:
                return a + (tl - t0) * sp
        t0, t1, a, sp = spans[-1]
        return a + (t1 - t0) * sp
    return t, f, spans


class Header:
    """the framed look for the demo clips: a title bar on top, the clip below (scaled to fit)"""
    TOP = 150

    def __init__(self, kicker, title, kcol=ACCENT):
        self.k = Text([(kicker, "Black", 26, kcol)], width=W - 100)
        self.t = Text([(title, "Bold", 40, (255, 255, 255))], width=W - 100)

    def frame(self, clip_img, tl, dur):
        img = np.full((H, W, 3), INK, np.uint8)
        ch = H - self.TOP
        cw = int(round(1080 * ch / 1350 / 2) * 2)
        img[self.TOP:, (W - cw) // 2:(W - cw) // 2 + cw] = fit(clip_img, cw, ch)
        a = ramp(tl, 0.1, 0.45)
        box(img, 50, 44, 50 + 6, 44 + 86, ACCENT, a)
        self.k.draw(img, 72 - 30 * (1 - a), 40, a)
        self.t.draw(img, 72 - 30 * (1 - a), 78, ramp(tl, 0.25, 0.45))
        return img


class ClipSeg(Seg):
    """a showcase clip (layout A with reasons) under a header, speed-ramped, with captions at given times"""
    def __init__(self, name, seed, pieces, kicker, title, captions=(), kcol=ACCENT):
        # pieces: [(from, to, speed)] of one clip, or [(seed, from, to, speed)] = hard cuts between clips
        self.src = [p[0] if len(p) == 4 else seed for p in pieces]
        dur, self.f, self.spans = speed_map([p[-3:] for p in pieces])
        super().__init__(dur, name)
        self.seed, self.header = seed, Header(kicker, title, kcol)
        self.captions = [(t0, t1, Text([(txt, "Bold", 34, (255, 255, 255))], width=W - 160), col)
                         for t0, t1, txt, col in captions]

    def open(self):
        self.k = None

    def close(self):
        if self.k is not None:
            self.r.close()

    def render(self, tl, _T):
        k = next((i for i, (t0, t1, _, _) in enumerate(self.spans) if tl < t1), len(self.spans) - 1)
        if self.k is None or self.src[k] != self.src[self.k]:
            if self.k is not None:
                self.r.close()
            self.r = Reader(clip_path(self.src[k]), max(0, self.spans[k][2] - 0.2))
        self.k = k
        img = self.header.frame(self.r.get(self.f(tl)), tl, self.dur)
        slow = any(t0 <= tl < t1 and sp < 0.99 for t0, t1, _, sp in self.spans)
        fast = next((sp for t0, t1, _, sp in self.spans if t0 <= tl < t1 and sp >= 1.3), None)
        if slow or fast:
            tag = Text([("SLOW MOTION" if slow else f"{fast:g}x SPEED", "Black", 22, INK)], width=300)
            tw, th = tag.size
            box(img, W - 72 - 190, 58, W - 52, 58 + 40, ACCENT, 0.95)
            tag.draw(img, W - 72 - 190 + 14, 63)
        for t0, t1, txt, col in self.captions:
            a = min(ramp(tl, t0, 0.3), 1 - ramp(tl, t1 - 0.3, 0.3))
            if a > 0:
                tw, th = txt.size
                y = 690 + 24 * (1 - a)
                box(img, 70, y - 14, 70 + 12 + min(tw, W - 160) + 34, y + 54, INK, 0.82 * a)
                box(img, 70, y - 14, 80, y + 54, col, a)
                txt.draw(img, 100, y - 2, a)
        return img


class BrollSeg(Seg):
    """full-bleed b-roll (slow push-in), darkened, with a text layout drawn by draw(img, tl)"""
    def __init__(self, name, dur, asset, draw, speed=1.0, src_start=0.0, dim=0.45, zoom=(1.0, 1.07), blur=0.0):
        super().__init__(dur, name)
        self.blur = blur
        self.asset, self.drawfn, self.speed, self.s0, self.dim, self.zoom = asset, draw, speed, src_start, dim, zoom

    def open(self):
        self.r = Reader(os.path.join(ASSETS, f"{self.asset}.mp4"), self.s0)

    def close(self):
        self.r.close()

    def render(self, tl, _T):
        z = self.zoom[0] + (self.zoom[1] - self.zoom[0]) * tl / self.dur
        img = fit(self.r.get(self.s0 + tl * self.speed), W, H, z)
        if self.blur:                   # soft background behind text-heavy cards
            import cv2
            small = cv2.GaussianBlur(cv2.resize(img, (W // 4, H // 4), interpolation=cv2.INTER_AREA), (0, 0), self.blur)
            img = cv2.resize(small, (W, H), interpolation=cv2.INTER_LINEAR)
        if self.dim:
            img = (img.astype(np.float32) * (1 - self.dim * gradient(H, 0.55, 1.0))).astype(np.uint8)
        self.drawfn(img, tl, self.dur)
        return img


class MultiSeg(Seg):
    """several b-roll angles, hard cuts at fixed source times (the replay)"""
    def __init__(self, name, cuts, draw):
        """cuts: [(asset, src_from, src_to, speed)]"""
        self.cuts = []
        t = 0.0
        for a, s0, s1, sp in cuts:
            d = (s1 - s0) / sp
            self.cuts.append((t, t + d, a, s0, sp))
            t += d
        super().__init__(t, name)
        self.drawfn, self.readers = draw, {}

    def render(self, tl, _T):
        for t0, t1, a, s0, sp in self.cuts:
            if tl < t1 or (t0, t1) == self.cuts[-1][:2]:
                if a + str(t0) not in self.readers:
                    for r in self.readers.values():
                        r.close()
                    self.readers = {a + str(t0): Reader(os.path.join(ASSETS, f"{a}.mp4"), s0)}
                img = fit(self.readers[a + str(t0)].get(s0 + (tl - t0) * sp), W, H, 1.0 + 0.05 * (tl - t0) / (t1 - t0))
                break
        self.drawfn(img, tl, self.dur)
        return img

    def close(self):
        for r in self.readers.values():
            r.close()
        self.readers = {}


class FnSeg(Seg):
    def __init__(self, name, dur, fn, open_fn=None, close_fn=None):
        super().__init__(dur, name)
        self.fn, self.o, self.c = fn, open_fn, close_fn

    def open(self):
        if self.o:
            self.o(self)

    def close(self):
        if self.c:
            self.c(self)

    def render(self, tl, T):
        return self.fn(self, tl, T)


# ----------------------------------------------------------------------------------------------------------
# the cut
# ----------------------------------------------------------------------------------------------------------
def build():
    segs = []

    # 1. HOOK: the miss, close up, slow
    hook_l1 = Text([("It missed the bottle.", "Black", 64, (255, 255, 255))], align="center")
    hook_l2 = Text([("So it tried again.", "Black", 64, ACCENT)], align="center")

    def hook_draw(img, tl, dur):
        a1 = min(ramp(tl, 1.5, 0.35), 1 - ramp(tl, dur - 0.4, 0.3))
        a2 = min(ramp(tl, 4.0, 0.35), 1 - ramp(tl, dur - 0.4, 0.3))
        img[:] = (img.astype(np.float32) * (1 - 0.55 * gradient(H, 0.0, 1.0) ** 2)).astype(np.uint8)
        hook_l1.draw(img, 60, 1020 + 20 * (1 - a1), a1)
        hook_l2.draw(img, 60, 1110 + 20 * (1 - a2), a2)
    # hook_closeup starts at frame 190 (9.5 s): miss at 10.7 s, the re-grasp closes at 13.3 s
    segs.append(BrollSeg("hook", 7.0, "hook_closeup", hook_draw, speed=0.62, src_start=0.4, dim=0, zoom=(1.08, 1.18)))

    # 2. TITLE
    t_kick = Text([("VISION-LANGUAGE-ACTION MODEL  ·  END TO END", "Black", 26, ACCENT)])
    t_main = Text([("A robot arm that spots", "Black", 76, (255, 255, 255)),
                   ("defective bottles,", "Black", 76, (255, 255, 255)),
                   ("and fixes its own mistakes", "Black", 76, ACCENT)], spacing=6)
    t_sub = Text([("One model runs the whole line: it stops the belt,", "Medium", 34, (225, 225, 225)),
                  ("spots the defect, picks the bottle and rejects it.", "Medium", 34, (225, 225, 225))])

    def title_draw(img, tl, dur):
        img[:] = (img.astype(np.float32) * (1 - 0.6 * gradient(H, 0.2, 1.0))).astype(np.uint8)
        a = ramp(tl, 0.2, 0.6)
        box(img, 60, 860, 60 + 120 * a, 866, ACCENT, 1)
        t_kick.draw(img, 60, 820, a)
        for k, y in enumerate([890]):
            t_main.draw(img, 60 - 40 * (1 - ramp(tl, 0.4, 0.6)), y, ramp(tl, 0.4, 0.6))
        t_sub.draw(img, 60, 1180, ramp(tl, 1.3, 0.6))
    segs.append(BrollSeg("title", 7.5, "title_orbit", title_draw, dim=0.35))

    # 3. HOW IT WORKS: what the model sees + the diagram
    cam_labels = [Text([(s, "Black", 24, (255, 255, 255))], width=400) for s in
                  ("OVERHEAD", "WRIST", "PICK CAM FRONT", "PICK CAM BACK")]
    how_k = Text([("HOW IT WORKS", "Black", 26, ACCENT)])
    how_t = Text([("What the model sees: 4 cameras, live", "Bold", 40, (255, 255, 255))])
    steps = [
        ("IN", "4 camera images + the arm's 12 joint/gripper values", (225, 225, 225)),
        ("MODEL", "SmolVLA, 450 M parameters: one network, one pass", ACCENT),
        ("OUT", "defect call: missing cap · tilted cap · low fill · crack · dent", RED),
        ("OUT", "belt command: run or stop", BLUE),
        ("OUT", "arm + gripper motion for the next steps", GREEN),
    ]
    step_txt = [(Text([(k, "Black", 22, c)], width=120), Text([(s, "Semibold", 29, (240, 240, 240))], width=W - 260))
                for k, s, c in steps]

    one_k = Text([("NO SEPARATE DETECTOR  ·  NO SCRIPTED MOTION", "Black", 26, ACCENT)], width=W, align="center")
    one_t = Text([("One VLA runs the whole line", "Black", 58, (255, 255, 255))], width=W, align="center")
    one_f = Text([("all from the same 4 camera feeds, in one forward pass", "Semibold", 28, (200, 200, 205))],
                 width=W, align="center")
    one_steps = []
    for k, (verb, rest) in enumerate([("SPOTS", "the defective bottle"), ("STOPS", "the conveyor belt"),
                                      ("PICKS", "the bottle off the belt"), ("PLACES", "it in the reject box")]):
        v = Text([(verb, "Black", 44, (255, 255, 255))], width=220)
        from PIL import ImageDraw, Image
        v.wd = int(ImageDraw.Draw(Image.new("L", (1, 1))).textlength(verb + " ", font=font("Black", 44)))
        one_steps.append((Text([(str(k + 1), "Black", 40, INK)], width=60), v,
                          Text([(rest, "Semibold", 36, (225, 225, 225))], width=560)))

    def how_open(seg):
        seg.r = Reader(os.path.join(ASSETS, "model_inputs.mp4"))

    def how_close(seg):
        seg.r.close()

    def how_render(seg, tl, _T):
        img = np.full((H, W, 3), INK, np.uint8)
        a = ramp(tl, 0.1, 0.45)
        box(img, 50, 44, 56, 130, ACCENT, a)
        how_k.draw(img, 72, 40, a)
        how_t.draw(img, 72, 78, ramp(tl, 0.25, 0.45))
        g = seg.r.get(0.5 + tl * 0.6)
        gs = 860
        gx, gy = (W - gs) // 2, 160
        img[gy:gy + gs, gx:gx + gs] = fit(g, gs, gs)
        for k, lab in enumerate(cam_labels):
            x, y = gx + (k % 2) * gs // 2 + 10, gy + (k // 2) * gs // 2 + 10
            lw, lh = lab.size
            box(img, x, y, x + 200 + 40 * (k > 1), y + 40, INK, 0.7)
            lab.draw(img, x + 10, y + 6)
        box(img, gx + gs // 2 - 2, gy, gx + gs // 2 + 2, gy + gs, INK, 1)
        box(img, gx, gy + gs // 2 - 2, gx + gs, gy + gs // 2 + 2, INK, 1)
        # the diagram builds up below
        # 12.5 s on: "one model, the whole line" card over the camera grid
        c = ramp(tl, 12.3, 0.6)
        if c > 0:
            reg = img[gy:gy + gs, gx:gx + gs].astype(np.float32)
            img[gy:gy + gs, gx:gx + gs] = (reg * (1 - 0.93 * c)).astype(np.uint8)
            one_k.draw(img, 0, gy + 70, c)
            one_t.draw(img, 0, gy + 118 + 20 * (1 - c), c)
            for k, (num, verb, rest) in enumerate(one_steps):
                aa = ramp(tl, 13.2 + 0.7 * k, 0.4)
                y = gy + 300 + 108 * k
                x = gx + 80 - 30 * (1 - aa)
                box(img, x, y, x + 64, y + 64, ACCENT, aa)
                num.draw(img, x + 20, y + 8, aa)
                verb.draw(img, x + 92, y + 6, aa)
                rest.draw(img, x + 92 + verb.wd, y + 12, aa)
            one_f.draw(img, 0, gy + 750, ramp(tl, 16.2, 0.5))
        for k, (kt, st) in enumerate(step_txt):
            t0 = 2.0 + 2.0 * k
            aa = ramp(tl, t0, 0.5)
            y = 1036 + 60 * k
            box(img, 60, y, 64, y + 48, steps[k][2], aa)
            kt.draw(img, 80, y + 10, aa)
            st.draw(img, 190 - 25 * (1 - aa), y + 4, aa)
        return img
    segs.append(FnSeg("how", 19.0, how_render, how_open, how_close))

    # 4. TRAINING
    tr_k = Text([("TRAINING", "Black", 26, ACCENT)])
    tr_t = Text([("Learned from demonstrations", "Black", 58, (255, 255, 255))])
    facts = [("3,102", "demonstration runs on the simulated line"),
             ("1.41 M", "camera frames with the expert's actions"),
             ("600", "runs with a planned mistake + the recovery"),
             ("9 h", "on one H100 GPU, 80,000 training steps")]
    fact_txt = [(Text([(n, "Black", 64, ACCENT)], width=300), Text([(s, "Semibold", 31, (235, 235, 235))], width=700))
                for n, s in facts]

    def train_draw(img, tl, dur):
        img[:] = (img.astype(np.float32) * (1 - 0.72 * gradient(H, 0.6, 1.0))).astype(np.uint8)
        a = ramp(tl, 0.1, 0.5)
        box(img, 60, 300, 60 + 120 * a, 306, ACCENT, 1)
        tr_k.draw(img, 60, 262, a)
        tr_t.draw(img, 60, 320, ramp(tl, 0.3, 0.5))
        for k, (n, s) in enumerate(fact_txt):
            aa = ramp(tl, 1.2 + 1.6 * k, 0.5)
            y = 500 + 165 * k
            n.draw(img, 60 - 30 * (1 - aa), y, aa)
            s.draw(img, 340, y + 22, aa)
    segs.append(BrollSeg("training", 12.0, "train_lowhero", train_draw, dim=0.0, blur=1.6))

    # 5. DEMO: a clean rejection (300013, low fill)
    segs.append(ClipSeg("demo", 300013, [(9.6, 21.8, 1.0)], "THE TASK",
                        "One model: spot it, stop the belt, reject it",
                        captions=[(1.0, 5.4, "It flags a low-fill bottle, stops the belt", RED),
                                  (6.4, 11.6, "...then picks it and drops it in the box", GREEN)]))

    # 5b. five defect types, one model (hard cuts at the moment of the pick)
    segs.append(ClipSeg("types", None, [(300042, 14.6, 17.2, 1.0), (300002, 17.8, 20.4, 1.0), (300029, 12.1, 14.7, 1.0),
                                        (300008, 9.2, 11.8, 1.0), (300031, 17.9, 20.5, 1.0)],
                        "ONE MODEL", "Five defect types, every one caught",
                        captions=[(0.3 + 2.6 * k, 2.6 * (k + 1) - 0.1, f"{k + 1}/5  {n}", RED) for k, n in
                                  enumerate(["Missing cap", "Tilted cap", "Low fill", "Hairline crack", "Dent"])]))

    # 6. EDGE CASE 1: missed grasp -> re-grasp (300163), slow on the miss
    segs.append(ClipSeg("retry", 300163, [(7.6, 10.2, 1.0), (10.2, 13.8, 0.55), (13.8, 18.8, 1.15)],
                        "EDGE CASE 1", "Missed grasp, then it recovers on its own", kcol=RED,
                        captions=[(1.0, 3.6, "Missing cap detected", RED),
                                  (3.2, 7.0, "The fingers close on nothing...", (255, 185, 50)),
                                  (7.2, 10.6, "...it sees the miss and re-grasps", GREEN),
                                  (10.8, 14.0, "Learned from demos with planned mistakes", ACCENT)]))

    # 7. REPLAY from three angles
    rp_t = Text([("THE RECOVERY, FROM 3 ANGLES", "Black", 30, ACCENT)])

    def replay_draw(img, tl, dur):
        img[:] = (img.astype(np.float32) * (1 - 0.5 * gradient(H, 0.0, 1.0) ** 3)).astype(np.uint8)
        a = min(ramp(tl, 0.2, 0.4), 1 - ramp(tl, dur - 0.5, 0.4))
        box(img, 60, 1210, 66, 1262, ACCENT, a)
        rp_t.draw(img, 84, 1216, a)
    # assets start at frame 250 (12.5 s): re-grasp closes 13.3 s, lift ~14.9 s, in the box 18.0 s
    segs.append(MultiSeg("replay", [("replay_low", 0.4, 2.9, 0.8), ("replay_hero", 2.4, 4.6, 0.9),
                                    ("replay_box", 4.4, 6.0, 0.8)], replay_draw))

    # 8. EDGE CASE 2: two defects back to back (300041: tilted cap, then a crack)
    segs.append(ClipSeg("back_to_back", 300041, [(10.0, 20.6, 1.6), (20.6, 23.6, 1.0), (23.6, 31.6, 1.6)],
                        "EDGE CASE 2", "Two defective bottles, back to back", kcol=RED,
                        captions=[(0.4, 4.6, "Tilted cap: belt stops, the arm picks it", RED),
                                  (6.3, 9.6, "In the box. Seconds later, the next one...", GREEN),
                                  (10.0, 14.2, "...a hairline crack: flagged and picked", RED)]))

    # 9. EDGE CASE 3: subtle defects (crack 300020, dent 300111)
    segs.append(ClipSeg("crack", 300020, [(4.4, 12.0, 1.35)], "EDGE CASE 3",
                        "Subtle defects: a hairline crack...", kcol=RED,
                        captions=[(0.4, 4.6, "Crack in clear glass, 96% confident", RED)]))
    segs.append(ClipSeg("dent", 300111, [(7.4, 15.4, 1.35)], "EDGE CASE 3",
                        "...and a dented bottle", kcol=RED,
                        captions=[(0.4, 4.6, "A small dent in the body: caught", RED)]))

    # 10. EDGE CASE 4: good bottles go through
    segs.append(ClipSeg("all_good", 300006, [(3.6, 17.6, 2.0)], "EDGE CASE 4",
                        "All good bottles: nothing gets rejected", kcol=BLUE,
                        captions=[(0.6, 6.4, "Every bottle checked, every one let through", BLUE)]))

    # 11. RESULTS
    rs_k = Text([("RESULTS  ·  200 SCENES THE MODEL NEVER SAW", "Black", 26, ACCENT)])
    rs_t = Text([("v4 vs. the previous model (v3)", "Black", 50, (255, 255, 255))])
    stats = [  # value, v3, label, format, bar max
        (87, 72, "scenes completely right", "{:.0f}%", 100),
        (96, 74, "defective bottles rejected", "{:.0f}%", 100),
        (99.8, 95.5, "defect frames recognised live", "{:.1f}%", 100),
        (0.7, 4.7, "median grasp error (cm, lower is better)", "{:.1f} cm", 5.0),
    ]
    stat_lab = [Text([(s[2], "Semibold", 30, (235, 235, 235))], width=900) for s in stats]

    def results_draw(img, tl, dur):
        img[:] = (img.astype(np.float32) * (1 - 0.82 * gradient(H, 0.85, 1.0))).astype(np.uint8)
        a = ramp(tl, 0.1, 0.5)
        box(img, 60, 236, 60 + 120 * a, 242, ACCENT, 1)
        rs_k.draw(img, 60, 196, a)
        rs_t.draw(img, 60, 256, ramp(tl, 0.3, 0.5))
        for k, (v, v3, lab, fmt, mx) in enumerate(stats):
            t0 = 1.2 + 2.4 * k
            aa = ramp(tl, t0, 0.5)
            grow = ramp(tl, t0 + 0.2, 1.4)
            y = 420 + 205 * k
            num = Text([(fmt.format(v * grow if k < 3 else v3 + (v - v3) * grow), "Black", 70, ACCENT)], width=420)
            num.draw(img, 60, y, aa)
            stat_lab[k].draw(img, 60, y + 86, aa)
            # bars: v4 (accent) vs v3 (grey)
            bx, bw = 470, 540
            f4, f3 = v / mx, v3 / mx
            box(img, bx, y + 22, bx + bw * f3 * aa, y + 40, (120, 120, 128), 0.9 * aa)
            box(img, bx, y + 48, bx + bw * f4 * grow, y + 66, ACCENT, aa)
            Text([("v3 " + fmt.format(v3), "Bold", 20, (170, 170, 178))], width=200).draw(img, bx + bw * f3 * aa + 10, y + 18, aa)
    segs.append(BrollSeg("results", 19.0, "results_orbit", results_draw, dim=0.0, blur=2.2))

    # 12. NEXT + OUTRO
    nx_k = Text([("WHAT'S NEXT", "Black", 26, ACCENT)])
    nx_t = Text([("Honest weak spot: some good bottles", "Bold", 40, (255, 255, 255)),
                 ("still get flagged (21 of 726 rejected).", "Bold", 40, (255, 255, 255)),
                 ("Next: more varied good-bottle data", "Semibold", 34, (215, 215, 215)),
                 ("and fewer false alarms.", "Semibold", 34, (215, 215, 215))], spacing=8)
    out_t = Text([("UNIFIED VLA FOR", "Black", 58, (255, 255, 255)),
                  ("INDUSTRIAL QUALITY CONTROL", "Black", 58, (255, 255, 255))], align="center", spacing=6)
    out_s = Text([("Perception  ·  Detection  ·  Decision  ·  Manipulation", "Bold", 32, (255, 255, 255)),
                  ("in one network", "Bold", 32, (255, 255, 255)),
                  ("SmolVLA  ·  LeRobot  ·  LIBERO (robosuite + MuJoCo)", "Semibold", 32, ACCENT),
                  ("Code: github.com/me-nabi/unified-vla-quality-control", "Medium", 30, (225, 225, 225))],
                 align="center", spacing=14)

    def outro_draw(img, tl, dur):
        img[:] = (img.astype(np.float32) * (1 - 0.7 * gradient(H, 0.6, 1.0))).astype(np.uint8)
        a = min(ramp(tl, 0.2, 0.5), 1 - ramp(tl, 4.6, 0.5))
        box(img, 60, 300, 60 + 120 * a, 306, ACCENT, a)
        nx_k.draw(img, 60, 262, a)
        nx_t.draw(img, 60, 330, a)
        b = ramp(tl, 5.2, 0.7)
        box(img, 0, 0, W, H, INK, 0.55 * b)
        out_t.draw(img, 60, 500 + 20 * (1 - b), b)
        box(img, W // 2 - 70 * b, 664, W // 2 + 70 * b, 670, ACCENT, b)
        out_s.draw(img, 60, 704, ramp(tl, 5.7, 0.7))
    segs.append(BrollSeg("outro", 0.0, "outro_wide", outro_draw, dim=0.0, blur=1.4))
    # stretch the outro so the cut is exactly 2:30 (crossfades overlap 0.3 s each)
    xf = 0.3
    total = sum(s.dur for s in segs[:-1]) - xf * (len(segs) - 1)
    segs[-1].dur = 150.0 - total
    return segs, xf


def edit(args):
    segs, xf = build()
    for s in segs:
        print(f"{s.name:14s} {s.dur:5.1f} s", flush=True)
    starts, t = [], 0.0
    for s in segs:
        starts.append(t)
        t += s.dur - xf
    total = t + xf
    print(f"total {total:.2f} s", flush=True)
    os.makedirs(OUTDIR, exist_ok=True)
    progress = lambda img, T: box(img, 0, H - 6, W * T / total, H, ACCENT, 0.9)

    if args.preview:
        from PIL import Image
        for T in args.preview:
            k = max(i for i, st in enumerate(starts) if st <= T)
            s = segs[k]
            s.open()
            img = s.render(T - starts[k], T)
            s.close()
            progress(img, T)
            p = os.path.join(OUTDIR, f"preview_{T:06.2f}.jpg")
            Image.fromarray(img).save(p, quality=90)
            print("saved", p, flush=True)
        return

    silent = os.path.join(OUTDIR, "_video.mp4")
    ff = _writer(silent, W, H, FPS)
    n = int(round(total * FPS))
    opened = set()
    for f in range(n):
        T = f / FPS
        live = [i for i, st in enumerate(starts) if st <= T < st + segs[i].dur]
        for i in live:
            if i not in opened:
                segs[i].open(); opened.add(i)
        for i in list(opened):
            if i not in live and T >= starts[i] + segs[i].dur:
                segs[i].close(); opened.discard(i)
        imgs = [(i, segs[i].render(T - starts[i], T)) for i in live]
        if len(imgs) == 2:
            (i0, a), (i1, b) = imgs
            w = ease((T - starts[i1]) / xf)
            img = (a.astype(np.float32) * (1 - w) + b.astype(np.float32) * w).astype(np.uint8)
        else:
            img = imgs[-1][1].copy()
        # fade in from / out to black
        fade = min(1.0, T / 0.4, (total - T) / 0.8)
        if fade < 1:
            img = (img.astype(np.float32) * fade).astype(np.uint8)
        progress(img, T)
        ff.stdin.write(np.ascontiguousarray(img).tobytes())
        if f % (FPS * 10) == 0:
            print(f"  {T:6.1f} s / {total:.1f}", flush=True)
    for i in opened:
        segs[i].close()
    ff.stdin.close(); ff.wait()
    out = os.path.join(OUTDIR, "vla_defect_rejection_linkedin.mp4")
    mux(silent, out, starts, total)
    os.remove(silent)
    print("saved", out, flush=True)


# ---------------------------------------------------------------- music
SR = 44100
MUSIC = os.path.join(OUTDIR, "music.wav")


def _mf(m):
    return 440.0 * 2 ** ((m - 69) / 12)


def make_music(starts, total, path=MUSIC):
    """An original, calm ambient piece (pad + soft bell arpeggio + bass, 72 bpm), written here so the
    video carries no licensed music. Chords change every 6.7 s, which lands on the title (6.7 s);
    the texture grows over the demos, swells at the results and resolves on C at the end card."""
    from scipy.signal import butter, sosfilt, fftconvolve
    rng = np.random.default_rng(7)
    n = int(total * SR)
    L, R = np.zeros(n), np.zeros(n)
    st = dict(zip(["hook", "title", "how", "training", "demo", "types", "retry", "replay", "back_to_back",
                   "crack", "dent", "all_good", "results", "outro"], starts))
    CH = dict(  # pad voicing, bass
        Am7=([57, 60, 64, 67], 45), F=([53, 57, 60, 64], 41), C=([52, 55, 59, 62], 36),
        Am=([55, 57, 60, 64], 45), G=([55, 59, 62, 69], 43), Cend=([48, 52, 55, 59, 62], 36))
    loop = ["F", "C", "Am", "G"]
    D = 6.7
    plan = [(0.0, "Am7")]
    k = 0
    while 6.7 + D * k < total - 7.0:
        plan.append((6.7 + D * k, loop[k % 4])); k += 1
    plan[-1] = (plan[-1][0], "Cend")

    def add(sig, t0, pan=0.0, gain=1.0):
        i = int(t0 * SR)
        if i >= n:
            return
        sig = sig[:n - i] * gain
        L[i:i + len(sig)] += sig * np.sqrt(0.5 * (1 - pan))
        R[i:i + len(sig)] += sig * np.sqrt(0.5 * (1 + pan))

    pad = np.zeros((2, n))
    for j, (t0, name) in enumerate(plan):
        t1 = plan[j + 1][0] if j + 1 < len(plan) else total
        dur = t1 - t0 + 2.5
        t = np.arange(int(dur * SR)) / SR
        env = np.minimum(1, t / 2.0) * np.clip((dur - t) / 2.5, 0, 1)
        env = 0.5 - 0.5 * np.cos(np.pi * env)
        notes, bass = CH[name]
        for m in notes:
            for side, cents in ((0, -4), (1, 4)):
                f = _mf(m) * 2 ** (cents / 1200)
                ph = rng.uniform(0, 2 * np.pi)
                vib = 1 + 0.0015 * np.sin(2 * np.pi * 0.23 * t + ph)
                v = sum(np.sin(2 * np.pi * f * h * np.cumsum(vib) / SR + ph * h) / h ** 1.7 for h in range(1, 7))
                trem = 0.85 + 0.15 * np.sin(2 * np.pi * 0.11 * t + ph)
                i = int(t0 * SR)
                seg = (v * env * trem)[:n - i]
                pad[side, i:i + len(seg)] += seg * 0.06
        # bass: from the title on
        if t0 >= 6.0:
            fb = _mf(bass)
            benv = np.minimum(1, t / 0.6) * np.clip((dur - t) / 2.5, 0, 1) * np.exp(-t / 9)
            b = (np.sin(2 * np.pi * fb * t) + 0.25 * np.sin(4 * np.pi * fb * t)) * benv
            add(b, t0, 0.0, 0.10)
    sos = butter(2, 1700, "low", fs=SR, output="sos")
    pad = sosfilt(sos, pad, axis=1)
    # the pad is quieter under the hook, a little fuller over the results
    tt = np.arange(n) / SR
    pgain = np.interp(tt, [0, 5, 6.7, st["results"] - 2, st["results"] + 1, st["outro"], total],
                      [0.55, 0.7, 1.0, 1.0, 1.2, 1.1, 1.0])
    L += pad[0] * pgain
    R += pad[1] * pgain

    def bell(f, vel, decay=1.4):
        t = np.arange(int((decay * 5) * SR)) / SR
        e = np.minimum(1, t / 0.004) * np.exp(-t / decay)
        return (np.sin(2 * np.pi * f * t) + 0.22 * np.exp(-t / 0.4) * np.sin(2 * np.pi * 2.001 * f * t)
                + 0.06 * np.exp(-t / 0.2) * np.sin(2 * np.pi * 3.0 * f * t)) * e * vel

    def density(T):  # 0 = no arpeggio, 1 = main layer, 2 = + high sparkle layer
        if T < st["title"]:
            return 0
        return 2 if st["demo"] <= T < st["outro"] else 1

    eighth = D / 16
    pattern = [0, -1, 2, 1, 3, -1, 2, -1, 1, -1, 3, 2, 4, -1, 3, -1]
    for j, (t0, name) in enumerate(plan):
        notes = sorted(CH[name][0])
        tones = [m + 12 for m in notes[-4:]] + [notes[-4] + 24]
        if name == "Cend":  # one slow rising figure, then let it ring
            for q, m in enumerate([60, 64, 67, 71, 74, 76]):
                add(bell(_mf(m + 12), 0.8, 2.2), t0 + 0.35 + 0.42 * q, [-0.3, 0.3][q % 2], 0.055)
            continue
        for q, idx in enumerate(pattern):
            T = t0 + q * eighth + rng.normal(0, 0.006)
            d = density(T)
            if idx < 0 or d == 0:
                continue
            vel = rng.uniform(0.8, 1.0) * (0.75 if q % 4 else 1.0)
            add(bell(_mf(tones[idx]), vel), T, [-0.35, 0.35][q % 2], 0.05)
            if d == 2 and q in (0, 8):
                add(bell(_mf(tones[(q // 8) + 2] + 12), 0.6, 2.4), T + eighth / 2, [0.5, -0.5][q // 8], 0.03)

    # reverb: decaying, decorrelated noise tails
    ir_t = np.arange(int(3.2 * SR)) / SR
    wet = []
    for ch, s in ((0, L), (1, R)):
        ir = rng.standard_normal(len(ir_t)) * np.exp(-ir_t / 0.75)
        ir = sosfilt(butter(1, 5000, "low", fs=SR, output="sos"), ir)
        ir /= np.sqrt((ir ** 2).sum())
        wet.append(fftconvolve(s, ir)[:n])
    mix = np.stack([L * 0.72 + wet[0] * 0.55, R * 0.72 + wet[1] * 0.55])
    mix = sosfilt(butter(2, 35, "high", fs=SR, output="sos"), mix, axis=1)
    fade = np.clip(np.minimum(tt / 1.5, (total - tt) / 4.0), 0, 1)
    mix *= fade
    mix = np.tanh(mix / np.abs(mix).max() * 1.2) / np.tanh(1.2) * 0.89
    from scipy.io import wavfile
    wavfile.write(path, SR, (mix.T * 32767).astype(np.int16))
    print("music", path, flush=True)
    return path


def mux(video, out, starts, total):
    """the video with the music, quiet background level: softened top end, -25 LUFS (peaks -6 dB)"""
    wav = make_music(starts, total)
    subprocess.run(["ffmpeg", "-y", "-loglevel", "error", "-i", video, "-i", wav, "-map", "0:v", "-map", "1:a",
                    "-c:v", "copy", "-af", "lowpass=f=3800,loudnorm=I=-25:TP=-6:LRA=11", "-ar", "48000", "-c:a", "aac",
                    "-b:a", "192k", "-shortest", "-movflags", "+faststart", out], check=True)


def music(args):
    """re-score the finished video without re-rendering it"""
    segs, xf = build()
    starts, t = [], 0.0
    for s in segs:
        starts.append(t); t += s.dur - xf
    total = sum(s.dur for s in segs) - xf * (len(segs) - 1)
    out = os.path.join(OUTDIR, "vla_defect_rejection_linkedin.mp4")
    tmp = os.path.join(OUTDIR, "_video.mp4")
    subprocess.run(["ffmpeg", "-y", "-loglevel", "error", "-i", out, "-map", "0:v", "-c", "copy", tmp], check=True)
    mux(tmp, out, starts, total)
    os.remove(tmp)
    print("saved", out, flush=True)


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = p.add_subparsers(dest="cmd", required=True)
    a = sub.add_parser("assets")
    a.add_argument("--force", action="store_true")
    a.add_argument("--seed", type=int, default=None, help="(internal) render only this scene's assets")
    e = sub.add_parser("edit")
    e.add_argument("--preview", type=float, nargs="+", default=None)
    sub.add_parser("music", help="re-score the finished video (no re-render)")
    args = p.parse_args()
    dict(assets=assets, edit=edit, music=music)[args.cmd](args)


if __name__ == "__main__":
    main()
