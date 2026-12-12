"""Train the MixedNet on the project's features, then calibrate and export it.

Batches mix positive windows, hard negatives (near misses, parts of the
phrase, unfinished phrases) and random windows of long background audio.
Every `eval_every` steps the model is scored on held-out positive windows and
on held-out background speech, streamed the way the device runs it (the
mean of the last five probabilities against the cutoff, then 2 s of rest),
and the best checkpoint is kept.

The device's cutoffs are fixed in firmware (Low 0.26, Default 0.22, High
0.13), so export shifts the classifier's bias until the Default cutoff gives
the target false-wake rate on held-out audio; the firmware then needs no change.
"""
from __future__ import annotations

import json
import math
import time
from pathlib import Path

import numpy as np
import torch
from torch import nn

from . import contract, features
from .model import MixedNet, WINDOW_FRAMES

SCALE = np.float32(contract.INPUT_SCALE)
# Held-out speech: the first 5 hours calibrate (and validate during training);
# the rest is only for the final false-wake count (evaluate.py).
CAL_FRAMES = 5 * 3600 * 100


def _float(u8: np.ndarray) -> torch.Tensor:
    """uint8 [B, frames, 40] -> float [B, 40, frames, 1]."""
    x = torch.from_numpy(np.ascontiguousarray(u8)).float() * float(SCALE)
    return x.permute(0, 2, 1).unsqueeze(-1).contiguous()


def _device(net: nn.Module) -> torch.device:
    return next(net.parameters()).device


def pick_device() -> torch.device:
    """A CUDA GPU when this torch has one (training is ~100x faster), else the CPU."""
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


def _cpu_state(net: nn.Module) -> dict:
    return {k: v.detach().cpu() for k, v in net.state_dict().items()}


class Data:
    def __init__(self, project, rng: np.random.Generator):
        f = project.root / "features"
        self.rng = rng
        # Hold out 5% of the clips (every copy of a held-out clip) for validation.
        self.pos_train, self.pos_val = self._split(f / "positive.npy")
        splits = [self._split(f / f"{k}.npy") for k in ("near_miss", "partial", "truncated", "voice_talk")
                  if (f / f"{k}.npy").exists()]
        # The speaker's own phrases (`heyforge voice`): all for training; the
        # phrases held out of these features are measured by `evaluate`.
        self.voice_train = np.load(f / "voice.npy", mmap_mode="r") if (f / "voice.npy").exists() else None
        self.hard_train = [s[0] for s in splits]
        self.hard_val = np.concatenate([s[1] for s in splits]) if splits else None
        self.streams, weights = [], []
        for group, w in (("speech_train", 0.55), ("music_train", 0.25), ("noise_train", 0.2)):
            p = project.cache / "features" / f"neg_{group}.u8"
            if p.with_suffix(".json").exists():
                self.streams.append(features.open_stream(p))
                weights.append(w)
        if not self.streams:
            raise FileNotFoundError("no negative streams: run `heyforge features` after `heyforge data`")
        self.stream_weights = np.asarray(weights) / sum(weights)
        # Mined hard negatives (see mine()); a list so the prefetch threads'
        # copies of this object see each new round.
        self.mined = [None]
        val = project.cache / "features" / "neg_speech_test.u8"
        self.val_stream = features.open_stream(val) if val.with_suffix(".json").exists() else None

    @staticmethod
    def _split(path):
        arr = np.load(path, mmap_mode="r")
        ids_path = path.with_suffix(".clips.npy")
        if not ids_path.exists():
            raise FileNotFoundError(f"{ids_path} is missing: rebuild the features (`heyforge features`)")
        ids = np.load(ids_path)
        if len(ids) != len(arr):
            raise ValueError(f"{ids_path} does not match {path.name}: rebuild the features")
        val = ids % 20 == 0
        return arr[~val], arr[val]

    def _windows(self, stream, n, length=WINDOW_FRAMES):
        starts = self.rng.integers(0, len(stream) - length, size=n)
        return np.stack([stream[s:s + length] for s in starts])

    def _background(self, n, length):
        counts = self.rng.multinomial(n, self.stream_weights)
        parts = [self._windows(s, m, length) for s, m in zip(self.streams, counts) if m]
        return np.concatenate(parts) if parts else np.zeros((0, length, 40), np.uint8)

    def batch(self, size: int, pos_frac: float, hard_frac: float, negative_steps: int = 1,
              mined_frac: float = 0.0, voice_frac: float = 0.0):
        """x uint8 [size, frames, 40]; y [size]; whole [size]: True where every
        step is a (background) negative, False where only the last step counts.

        With negative_steps > 1 every sample is WINDOW_FRAMES + 3*(steps-1)
        frames long. The clips' last step sees only their own 203 frames (the
        network's whole view), so they are lengthened in front with other
        background, which only the earlier, unused steps see."""
        length = WINDOW_FRAMES + contract.STRIDE * (max(1, negative_steps) - 1)
        n_pos = int(size * pos_frac)
        n_hard = int(size * hard_frac) if self.hard_train else 0
        mined = getattr(self, "mined", [None])[0]
        n_mined = int(size * mined_frac) if mined is not None and len(mined) else 0
        n_neg = size - n_pos - n_hard - n_mined
        voice = getattr(self, "voice_train", None)
        n_voice = int(n_pos * voice_frac) if voice is not None and len(voice) else 0
        parts = [self.pos_train[np.sort(self.rng.integers(0, len(self.pos_train), n_pos - n_voice))]]
        if n_voice:
            parts.append(voice[np.sort(self.rng.integers(0, len(voice), n_voice))])
        if n_mined:
            parts.append(mined[self.rng.integers(0, len(mined), n_mined)])
        if n_hard:
            sizes = np.array([len(h) for h in self.hard_train], dtype=float)
            which = self.rng.choice(len(self.hard_train), n_hard, p=sizes / sizes.sum())
            for k, h in enumerate(self.hard_train):
                m = int((which == k).sum())
                if m:
                    parts.append(h[np.sort(self.rng.integers(0, len(h), m))])
        clips = np.concatenate(parts)
        if length > WINDOW_FRAMES:
            clips = np.concatenate([self._background(len(clips), length - WINDOW_FRAMES), clips], axis=1)
        x = np.concatenate([clips, self._background(n_neg, length)])
        y = np.zeros(size, dtype=np.float32)
        y[:n_pos] = 1.0
        whole = np.zeros(size, dtype=bool)
        whole[len(clips):] = True
        return x, y, whole


@torch.no_grad()
def mine(net: MixedNet, data: Data, hours: float, count: int, rng: np.random.Generator) -> np.ndarray:
    """The `count` windows of training background the model scores highest:
    a random stretch of each stream (hours shared by the stream weights), its
    probability at every step, the best step of each 0.6 s, the top ones."""
    found = []      # (probability, stream index, start frame)
    for k, (stream, w) in enumerate(zip(data.streams, data.stream_weights)):
        frames = min(len(stream), int(hours * w * 360000))
        if frames < WINDOW_FRAMES * 2:
            continue
        start = int(rng.integers(0, len(stream) - frames + 1))
        start -= start % contract.STRIDE
        probs = stream_probabilities(net, stream[start:start + frames])
        block = 20
        n = len(probs) // block
        if not n:
            continue
        b = probs[:n * block].reshape(n, block)
        arg = b.argmax(1)
        steps = np.arange(n) * block + arg
        for p, i in zip(b[np.arange(n), arg], steps):
            found.append((float(p), k, start + int(i) * contract.STRIDE))
    found.sort(key=lambda r: -r[0])
    found = found[:count]
    if not found:
        return np.zeros((0, WINDOW_FRAMES, 40), np.uint8)
    return np.stack([np.asarray(data.streams[k][f:f + WINDOW_FRAMES]) for _, k, f in found])


def spec_augment(x: torch.Tensor, rng: np.random.Generator) -> torch.Tensor:
    """Light time and channel masking, a few examples per batch."""
    b, c, t, _ = x.shape
    for i in np.nonzero(rng.random(b) < 0.3)[0]:
        w = int(rng.integers(1, 8))
        s = int(rng.integers(0, t - w))
        x[i, :, s:s + w] = 0
    for i in np.nonzero(rng.random(b) < 0.3)[0]:
        w = int(rng.integers(1, 4))
        s = int(rng.integers(0, c - w))
        x[i, s:s + w] = 0
    return x


@torch.no_grad()
def stream_probabilities(net: MixedNet, stream: np.ndarray, max_frames: int | None = None,
                         chunk: int = 60000) -> np.ndarray:
    """One probability per 3 frames over a long feature stream, as the device
    computes them (each the whole-window model on the 203 frames up to it)."""
    net.eval()
    total = len(stream) if max_frames is None else min(len(stream), max_frames)
    out, s = [], 0
    while s + WINDOW_FRAMES <= total:
        e = min(total, s + chunk)
        steps = (e - s - WINDOW_FRAMES) // contract.STRIDE + 1
        if steps <= 0:
            break
        x = _float(np.asarray(stream[s:s + WINDOW_FRAMES + (steps - 1) * contract.STRIDE])[None])
        out.append(net(x.to(_device(net)))[0].cpu().numpy())
        s += steps * contract.STRIDE
    return np.concatenate(out) if out else np.zeros(0, np.float32)


def false_wakes(probs: np.ndarray, cutoff: float) -> int:
    from .runtime import Detector

    return len(Detector(cutoff).detections(probs))


@torch.no_grad()
def window_probabilities(net: MixedNet, windows: np.ndarray, batch: int = 512) -> np.ndarray:
    """The single-step probability at the end of each window."""
    net.eval()
    out = []
    for i in range(0, len(windows), batch):
        out.append(net(_float(windows[i:i + batch]).to(_device(net)))[:, -1].cpu().numpy())
    return np.concatenate(out) if out else np.zeros(0, np.float32)


def _prefetch(data: Data, t, steps: int, seed: int, threads: int = 3, depth: int = 8):
    """Batches made on background threads while the model trains (memmap
    reads and masking release the GIL for most of their time)."""
    import queue
    import threading

    q: queue.Queue = queue.Queue(maxsize=depth)
    per = [steps // threads + (1 if i < steps % threads else 0) for i in range(threads)]

    def work(i, n):
        try:
            rng = np.random.default_rng(seed * 1000 + i)
            local = Data.__new__(Data)
            local.__dict__.update(data.__dict__)
            local.rng = rng
            for _ in range(n):
                xb, yb, wb = local.batch(t.batch_size, t.positive_fraction, t.near_miss_fraction,
                                         t.negative_steps, t.mined_fraction, t.voice_fraction)
                q.put((spec_augment(_float(xb), rng), torch.from_numpy(yb), torch.from_numpy(wb)))
        except BaseException as exc:       # hand it to the training loop instead of hanging it
            q.put(exc)

    for i, n in enumerate(per):
        threading.Thread(target=work, args=(i, n), daemon=True).start()
    for _ in range(steps):
        item = q.get()
        if isinstance(item, BaseException):
            raise RuntimeError("making a training batch failed") from item
        yield item


def run(project, steps: int | None = None) -> Path:
    t = project.train
    steps = steps or t.steps
    torch.manual_seed(t.seed)
    rng = np.random.default_rng(t.seed)
    data = Data(project, rng)
    device = pick_device()
    print(f"training on {device}", flush=True)
    net = MixedNet(dropout=t.dropout).to(device)
    opt = torch.optim.AdamW(net.parameters(), lr=t.learning_rate, weight_decay=t.weight_decay)
    warm = min(500, steps // 10)
    sched = torch.optim.lr_scheduler.LambdaLR(
        opt, lambda s: (s + 1) / warm if s < warm else 0.5 * (1 + math.cos(math.pi * (s - warm) / max(1, steps - warm))))
    loss_fn = nn.BCEWithLogitsLoss(reduction="none")
    out_dir = project.path("train", "x").parent
    log = open(out_dir / "log.jsonl", "a", encoding="utf-8")
    best, best_path = -math.inf, out_dir / "best.pt"
    eval_every = max(500, steps // 20)
    # All the calibration hours: at 0.3 false wakes/hour, 2 h hold less than one expected wake, too noisy to pick by.
    val_frames = min(len(data.val_stream), CAL_FRAMES) if data.val_stream is not None else 0
    t0 = time.time()
    running = 0.0
    batches = _prefetch(data, t, steps, seed=t.seed)
    for step in range(1, steps + 1):
        net.train()
        x, y, whole = next(batches)
        x = x.to(device, non_blocking=True)
        y = y.to(device)
        whole = whole.to(device)
        all_logits = net.logits(x)                                   # [B, steps]
        last = all_logits[:, -1]
        w = torch.where(y > 0.5, torch.ones_like(y), torch.full_like(y, t.negative_weight))
        per = loss_fn(last, y) * w
        if t.negative_steps > 1 and bool(whole.any()):
            # Background: every step is a negative; weight the steps that
            # score highest (would-be false wakes) as well as the mean.
            bg = loss_fn(all_logits[whole], torch.zeros_like(all_logits[whole]))
            k = min(8, bg.shape[1])
            bg_loss = (1 - t.mining) * bg.mean(1) + t.mining * bg.topk(k, dim=1).values.mean(1)
            per = per.clone()
            per[whole] = bg_loss * t.negative_weight
        loss = per.mean()
        opt.zero_grad()
        loss.backward()
        opt.step()
        sched.step()
        lv = float(loss.detach())
        running = 0.98 * running + 0.02 * lv if step > 1 else lv
        if step % 100 == 0:
            print(f"step {step}/{steps} loss {running:.4f} lr {sched.get_last_lr()[0]:.5f} "
                  f"{(time.time() - t0) / step * 1000:.0f} ms/step", flush=True)
        if t.mine_every and step % t.mine_every == 0 and step < steps:
            t1 = time.time()
            data.mined[0] = mine(net, data, t.mine_hours, t.mined_windows, rng)
            print(f"  mined {len(data.mined[0])} hard negatives in {time.time() - t1:.0f} s", flush=True)
        if step % eval_every == 0 or step == steps:
            m = validate(net, data, val_frames, t.target_fa_per_hour)
            m.update(step=step, loss=running)
            log.write(json.dumps(m) + "\n")
            log.flush()
            print("  val", m, flush=True)
            if m["score"] > best:
                best = m["score"]
                torch.save({"state": _cpu_state(net), "metrics": m, "dropout": t.dropout}, best_path)
    torch.save({"state": _cpu_state(net), "dropout": t.dropout}, out_dir / "last.pt")
    calibrate_checkpoint(project, data, device)
    return best_path


def calibrate_checkpoint(project, data: "Data | None" = None, device=None,
                         target_fa_per_hour: float | None = None) -> dict:
    """best.pt -> calibrated.pt: the bias shifted so the firmware's Default
    cutoff gives the target false-wake rate on the calibration speech."""
    target = project.train.target_fa_per_hour if target_fa_per_hour is None else target_fa_per_hour
    out_dir = project.root / "train"
    data = data or Data(project, np.random.default_rng(5))
    net = load(out_dir / "best.pt").to(device or pick_device())
    shift = calibrate_bias(net, data.val_stream, target) if data.val_stream is not None else 0.0
    info = {"bias_shift": shift, "target_false_wakes_per_hour_default": target}
    torch.save({"state": _cpu_state(net), "dropout": 0.0, **info}, out_dir / "calibrated.pt")
    print("calibrated", info, flush=True)
    return info


def _logit(p: np.ndarray) -> np.ndarray:
    p = np.asarray(p, dtype=np.float64)
    return np.log(np.clip(p, 1e-7, 1 - 1e-7) / np.clip(1 - p, 1e-7, 1))


def _shift_for(logits: np.ndarray, hours: float, target_fa_per_hour: float, cutoff: float) -> float:
    """The largest bias shift (bisection over [-10, 10]) whose false wakes per
    hour at `cutoff` stay at or under the target."""
    def rate(shift):
        return false_wakes((1 / (1 + np.exp(-(logits + shift)))).astype(np.float32), cutoff) / hours

    lo, hi = -10.0, 10.0
    if rate(lo) > target_fa_per_hour:
        print(f"warning: even a bias shift of {lo} gives {rate(lo):.2f} false wakes/hour "
              f"(target {target_fa_per_hour}); the model needs more training or data", flush=True)
        return lo
    if rate(hi) <= target_fa_per_hour:
        return hi
    for _ in range(30):
        mid = (lo + hi) / 2
        if rate(mid) > target_fa_per_hour:
            hi = mid
        else:
            lo = mid
    return lo


def validate(net: MixedNet, data: Data, val_frames: int, target_fa_per_hour: float = 0.3) -> dict:
    """Validation clips and the first hours of held-out speech. The score is
    what will ship: the bias is shifted (as calibration will) to the target
    false-wake rate on that speech, then recall and near-miss accepts are
    read at the Default cutoff."""
    p_pos = window_probabilities(net, data.pos_val)
    p_hard = window_probabilities(net, data.hard_val) if data.hard_val is not None else np.zeros(0)
    m = {"val_recall@0.5": float((p_pos > 0.5).mean()),
         "val_hard_accept@0.5": float((p_hard > 0.5).mean()) if len(p_hard) else 0.0}
    cut = contract.CUTOFFS["default"]
    if val_frames:
        probs = stream_probabilities(net, data.val_stream, val_frames)
        hours = val_frames / 360000
        for name, c in contract.CUTOFFS.items():
            m[f"fa_per_hour_{name}"] = round(false_wakes(probs, c) / hours, 3)
        shift = _shift_for(_logit(probs), hours, target_fa_per_hour, cut)
        m["shift"] = round(shift, 3)
        m["recall_calibrated"] = float((_logit(p_pos) + shift > _logit(np.array([cut]))[0]).mean())
        m["hard_accept_calibrated"] = (float((_logit(p_hard) + shift > _logit(np.array([cut]))[0]).mean())
                                       if len(p_hard) else 0.0)
        m["score"] = m["recall_calibrated"] - 0.5 * m["hard_accept_calibrated"]
    else:
        m["score"] = m["val_recall@0.5"] - 0.5 * m["val_hard_accept@0.5"]
    return m


def load(path: Path) -> MixedNet:
    ck = torch.load(path, map_location="cpu", weights_only=False)
    net = MixedNet(dropout=ck.get("dropout", 0.0))
    net.load_state_dict(ck["state"])
    return net.eval()


def calibrate_bias(net: MixedNet, stream: np.ndarray, target_fa_per_hour: float,
                   frames: int | None = None, cutoff: float = contract.CUTOFFS["default"]) -> float:
    """Shift the classifier bias so the default cutoff gives about the target
    false-wake rate on held-out speech. Returns the shift (also applied)."""
    frames = frames or min(len(stream), CAL_FRAMES)
    if frames < 360000 // 4:
        raise ValueError(f"calibration needs at least 15 minutes of held-out speech, got {frames / 6000:.1f} min")
    hours = frames / 360000
    with torch.no_grad():
        # Logits at every step once; a bias shift is then a cheap add.
        logits = _logit(stream_probabilities(net, stream, frames))
        shift = _shift_for(logits, hours, target_fa_per_hour, cutoff)
        net.fc.bias += float(shift)
    return float(shift)


def export_project(project, target_fa_per_hour: float | None = None) -> dict:
    """Calibrated checkpoint -> models/<slug>.pte (+ .json model card)."""
    from . import export

    data = Data(project, np.random.default_rng(5))
    cal = project.root / "train" / "calibrated.pt"
    if target_fa_per_hour is not None or not cal.exists():
        calibrate_checkpoint(project, data, torch.device("cpu"), target_fa_per_hour)
    ck = torch.load(cal, map_location="cpu", weights_only=False)
    net = load(cal)
    shift, target_fa_per_hour = ck["bias_shift"], ck["target_false_wakes_per_hour_default"]
    # Calibration sequences: long background streams and positive windows.
    seqs = [np.asarray(data.val_stream[i * 3000:(i + 1) * 3000]).astype(np.int16) - 128
            for i in range(4)] if data.val_stream is not None else []
    seqs += [(np.asarray(data.pos_val[i]).astype(np.int16) - 128) for i in range(0, min(40, len(data.pos_val)))]
    seqs = [s.astype(np.int8) for s in seqs]
    pte = export.export_pte(net, seqs, max_steps=6000)
    check = export.compare_with_float(pte, net, seqs[:6] + seqs[-6:])
    out = project.path("models", f"{project.slug}.pte")
    export.write(out, pte)
    card = {
        "schema_version": 2,
        "model": f"{project.phrase} streaming MixedNet (microWakeWord architecture), int8",
        "wake_phrase": project.phrase,
        "also_wakes_on": project.also,
        "pte_sha256": export.sha256(pte),
        "pte_size": len(pte),
        "trained_with": "heyforge",
        "bias_shift": shift,
        "target_false_wakes_per_hour_default": target_fa_per_hour,
        "float_vs_device": check,
        "detector": {"window": 5, "refractory_s": 2.0, "cutoffs": contract.CUTOFFS},
        "training_data": {
            "synthetic_speech": "Piper (https://github.com/OHF-Voice/piper1-gpl), voices: "
                                + ", ".join(v["voice"] for v in project.train_voices),
            "background": ["LibriSpeech train-clean-100 (CC BY 4.0, Panayotov et al. 2015)",
                           "MUSAN noise and music (Snyder et al. 2015; per-file licences)"],
            "held_out_test": ["LibriSpeech test-clean and test-other", "MUSAN 15% by file",
                              "Piper voices: " + ", ".join(v["voice"] for v in project.test_voices)],
            "architecture": "microWakeWord MixedNet (Kevin Ahrendt, Apache-2.0)",
        },
        "evaluation": "evaluation_float.json beside this file; evaluation_device.json after `heyforge evaluate --device`",
    }
    out.with_suffix(".json").write_text(json.dumps(card, indent=1), encoding="utf-8")
    return {"pte": str(out), **card}
