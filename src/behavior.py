"""Step 5, BEHAVIOR: who is LOITERING, who moves AGAINST the crowd (counter-flow), who is much
FASTER than the crowd. No training: people tracking + optical flow + rules.

    python -m src.behavior --dataset shanghaitech        (DVC: behavior@shanghaitech)
    python -m src.behavior --dataset manual              our phone videos (DVC: behavior@manual)
Three steps, each cached per video (a stopped run continues): 1 track the people (test videos),
2 learn each camera's normal walking direction (normal training videos), 3 apply the rules.
Thresholds: configs/behavior.yaml.

Out: data/features/tracking/<dataset>/<video>.npz        boxes, track ids, velocities
     data/features/normal_maps/<dataset>/<scene>.npz     each camera's normal walking direction
     outputs/behavior/<dataset>/events/<video>.json|npz  events with times / flags per person
     outputs/behavior/<dataset>/metrics.json             counts (+ frame AUC on ShanghaiTech)
"""
from __future__ import annotations

import argparse
import json
import multiprocessing
import shutil
import time
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

import cv2
import numpy as np
import torch
from scipy.optimize import linear_sum_assignment

from src.utils import features_path, frames_dir, list_frames, list_videos, load_config, read_frame, video_fps

LOITER, COUNTER, FAST = 1, 2, 4
EVENTS = {LOITER: ("LOITERING", "stays in one area for a long time"), COUNTER: ("COUNTER_FLOW", "moving against the crowd"),
          FAST: ("TOO_FAST", "much faster than the crowd")}
DIRECTIONS = ["right", "down-right", "down", "down-left", "left", "up-left", "up", "up-right"]


# ====================================================================== 1. people and tracks
def per_person(tracks):
    """Row indices of each tracked person, in time order. tracks: (n, 7) frame, id, box, score."""
    for tid in np.unique(tracks[:, 1]):
        idx = np.flatnonzero(tracks[:, 1] == tid)
        yield tid, idx[np.argsort(tracks[idx, 0])]


def iou(a, b):
    """(n, 4) x (m, 4) -> (n, m) intersection over union."""
    tl, br = np.maximum(a[:, None, :2], b[None, :, :2]), np.minimum(a[:, None, 2:], b[None, :, 2:])
    inter = np.prod(np.clip(br - tl, 0, None), 2)
    area = lambda x: (x[:, 2] - x[:, 0]) * (x[:, 3] - x[:, 1])
    return inter / np.maximum(area(a)[:, None] + area(b)[None] - inter, 1e-9)


class IoUTracker:
    """Our tracker: each track's box is moved by its last velocity, then detections are matched
    to tracks by box overlap (Hungarian algorithm), confident detections first (the ByteTrack
    idea). Unmatched confident detections start new tracks; tracks unseen for max_lost frames end.

    With `reid` settings (configs/behavior.yaml, reid:) and appearance vectors passed to update(),
    confident detections are also matched by how the person LOOKS (the BoT-SORT idea):
    score = IoU + weight * cosine similarity, a pair that looks too different is never joined,
    and a lost track can take back a detection that doesn't overlap its box (the person walked
    out from behind someone) if it looks very similar and is near. Weak detections (often half
    hidden, so a poor crop) are matched by overlap only."""

    def __init__(self, match_iou=0.3, max_lost=30, high=0.6, reid=None):
        self.match_iou, self.high, self.reid = match_iou, high, reid
        self.max_lost = reid["max_lost"] if reid else max_lost
        self.reset()

    def reset(self):
        self.tracks, self.next_id = {}, 1                 # id -> {box, vel, lost, feat}

    def _scores(self, boxes, feats, free):
        """(detections, tracks) match scores for the Hungarian algorithm, and which pairs may be joined.
        Boxes only: the raw IoU (exactly the v4.x tracker). ReID: a forbidden pair scores 0, the same
        as leaving both unmatched (not -infinity: that makes the algorithm prefer MORE weak
        matches over fewer strong ones)."""
        pred = np.array([self.tracks[t]["box"] + self.tracks[t]["vel"] for t in free])
        m = iou(boxes, pred)
        if feats is None or not self.reid:
            return m, m >= self.match_iou
        r, dim = self.reid, feats.shape[1]
        tf = np.array([self.tracks[t]["feat"] if self.tracks[t]["feat"] is not None else np.zeros(dim) for t in free])
        has = np.array([self.tracks[t]["feat"] is not None for t in free])
        sim = np.where(has[None], feats @ tf.T, 0.0)
        lost = np.array([self.tracks[t]["lost"] > 0 for t in free])
        centre = lambda b: (b[:, :2] + b[:, 2:]) / 2
        dist = np.linalg.norm(centre(boxes)[:, None] - centre(pred)[None], axis=2) / np.maximum(pred[:, 3] - pred[:, 1], 1)
        overlap = (m >= self.match_iou) & (~has[None] | (sim >= r["min_similarity"]))
        refind = lost[None] & has[None] & (sim >= r["refind_similarity"]) & (dist <= r["refind_boxes"])
        ok = overlap | refind
        return np.where(ok, np.maximum(m + r["weight"] * sim, 1e-3), 0.0), ok

    def update(self, boxes, scores, feats=None) -> np.ndarray:
        """boxes (n, 4), scores (n,), feats (n, d) unit-length appearance vectors or None -> ids (n,), -1 = none."""
        ids = -np.ones(len(boxes), np.int64)
        free = list(self.tracks)
        for stage, use_feats in ((scores >= self.high, True), (scores < self.high, False)):
            dets = np.flatnonzero(stage)
            if len(dets) and free:
                score, ok = self._scores(boxes[dets], feats[dets] if use_feats and feats is not None else None, free)
                rows, cols = linear_sum_assignment(-score)
                for r, c in zip(rows, cols):
                    if ok[r, c]:
                        t, d = free[c], dets[r]
                        tr = self.tracks[t]
                        tr["vel"] = 0.5 * tr["vel"] + 0.5 * (boxes[d] - tr["box"])
                        tr["box"], tr["lost"], ids[d] = boxes[d].copy(), 0, t
                        if use_feats and feats is not None:
                            tr["feat"] = self._blend(tr["feat"], feats[d])
                free = [t for t in free if t not in set(ids)]
        for d in np.flatnonzero((ids < 0) & (scores >= self.high)):
            self.tracks[self.next_id] = {"box": boxes[d].copy(), "vel": np.zeros(4), "lost": 0,
                                         "feat": None if feats is None else feats[d].copy()}
            ids[d], self.next_id = self.next_id, self.next_id + 1
        for t in free:
            self.tracks[t]["lost"] += 1
            if self.tracks[t]["lost"] > self.max_lost:
                del self.tracks[t]
        return ids

    def _blend(self, old, new):
        """A track's appearance: running average of its crops (one bad crop changes it little)."""
        if old is None or not self.reid:
            return new.copy()
        f = self.reid["ema"] * old + (1 - self.reid["ema"]) * new
        return f / max(np.linalg.norm(f), 1e-9)


def make_tracker(cfg) -> IoUTracker:
    """The tracker with the settings of configs/behavior.yaml (ReID only if reid.enabled)."""
    t, r = cfg["tracking"], cfg.get("reid") or {}
    return IoUTracker(t["match_iou"], t["max_lost"], reid=r if r.get("enabled") else None)


def track_velocities(tracks, window=8, smooth=5, min_speed=0.4):
    """Per box: (centre[t] - centre[t - window]) / frames, after a moving average over `smooth`
    frames (so arm / leg swing doesn't flip the direction). -> velocity (n, 2), moving (n,)."""
    vel = np.zeros((len(tracks), 2), np.float32)
    if len(tracks) == 0:
        return vel, np.zeros(0, bool)
    centres = np.stack([(tracks[:, 2] + tracks[:, 4]) / 2, (tracks[:, 3] + tracks[:, 5]) / 2], 1)
    for _, idx in per_person(tracks):
        f, c = tracks[idx, 0], centres[idx]
        if smooth > 1 and len(c) > 1:
            k = min(smooth, len(c))
            pad = np.pad(c, ((k // 2, k - 1 - k // 2), (0, 0)), mode="edge")
            c = np.stack([np.convolve(pad[:, j], np.ones(k) / k, mode="valid") for j in range(2)], 1)
        for j in range(1, len(idx)):
            i0 = max(0, j - window)
            if f[j] > f[i0]:
                vel[idx[j]] = (c[j] - c[i0]) / (f[j] - f[i0])
        if len(idx) > 1:
            vel[idx[0]] = vel[idx[1]]
    return vel, np.linalg.norm(vel, axis=1) > min_speed


class PeopleTracker:
    """Keypoint R-CNN (our network, COCO weights) person boxes + IoUTracker, per video
    (+ OSNet appearance vectors for the tracker when reid.enabled)."""

    def __init__(self, cfg, device=None, weights=True):
        from src.models.nets import RCNN, to_rgb_tensor
        t = cfg["tracking"]
        self.cfg, self.to_rgb = cfg, to_rgb_tensor
        self.device = device or torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.net = RCNN(2, 17, min_size=t["detector_size"], score_thresh=t["detector_conf"])
        if weights:
            self.net.load_pretrained("keypointrcnn")
        self.net = self.net.to(self.device).eval()
        self.reid = None
        if (cfg.get("reid") or {}).get("enabled"):
            from src.models.reid import ReID
            self.reid = ReID(self.device, weights=weights)

    def video(self, frame_paths) -> dict:
        t, (W, H) = self.cfg["tracking"], self.cfg["frame_size"]
        tracker, rows = make_tracker(self.cfg), []
        for k, p in enumerate(frame_paths):
            img = cv2.imread(str(p))
            det = self.net([self.to_rgb(img, self.device)])[0]
            boxes, scores = det["boxes"].cpu().numpy(), det["scores"].cpu().numpy()
            ids = tracker.update(boxes, scores, self.reid(img, boxes) if self.reid else None)
            sx, sy = W / img.shape[1], H / img.shape[0]       # store boxes in frame_size coords
            for b, i, s in zip(boxes, ids, scores):
                if i > 0:
                    rows.append([k, i, b[0] * sx, b[1] * sy, b[2] * sx, b[3] * sy, s])
        tracks = np.array(rows, np.float32).reshape(-1, 7)
        vel, moving = track_velocities(tracks, t["window"], t["smooth"], t["min_speed"])
        return {"tracks": tracks, "velocity": vel, "moving": moving,
                "frame_names": np.array([p.name for p in frame_paths])}


# ====================================================================== 2. each camera's normal direction
def angle_to_bin(ang, n_bins):
    w = 2 * np.pi / n_bins
    return (np.floor((ang + w / 2) / w).astype(np.int64)) % n_bins


def grid_features(flow, grid=(8, 8), n_bins=8, min_magnitude=1.0, min_moving_fraction=0.02):
    """Dense flow -> per cell: mean motion of the moving pixels, and its main direction."""
    H, W = flow.shape[:2]
    R, C = grid
    mag, ang = cv2.cartToPolar(flow[..., 0], flow[..., 1])
    cell = np.minimum((np.arange(H) * R) // H, R - 1)[:, None] * C + np.minimum((np.arange(W) * C) // W, C - 1)[None]
    m = (mag > min_magnitude).ravel()
    cm, bins, w = cell.ravel()[m], angle_to_bin(ang, n_bins).ravel()[m], mag.ravel()[m]
    hof = np.bincount(cm * n_bins + bins, weights=w, minlength=R * C * n_bins).astype(np.float64).reshape(R, C, n_bins)
    n_mov = np.bincount(cm, minlength=R * C)
    moving = (n_mov / np.maximum(np.bincount(cell.ravel(), minlength=R * C), 1)).reshape(R, C)
    mean = (np.stack([np.bincount(cm, weights=flow[..., j].ravel()[m], minlength=R * C) for j in range(2)], -1)
            / np.maximum(n_mov, 1)[:, None]).reshape(R, C, 2)
    dominant = hof.argmax(-1)
    dominant[moving < min_moving_fraction] = -1
    mean[moving < min_moving_fraction] = 0
    return mean.astype(np.float32), dominant.astype(np.int8)


def flow_video(vid, frame_dir, out, cfg):
    cv2.setNumThreads(1)
    o, fb = cfg["optical_flow"], cfg["optical_flow"]["farneback"]
    frames, means, doms = list_frames(frame_dir), [], []
    prev = cv2.cvtColor(read_frame(frames[0], cfg["frame_size"]), cv2.COLOR_BGR2GRAY)
    for p in frames[1:]:
        gray = cv2.cvtColor(read_frame(p, cfg["frame_size"]), cv2.COLOR_BGR2GRAY)
        flow = cv2.calcOpticalFlowFarneback(prev, gray, None, fb["pyr_scale"], fb["levels"], fb["winsize"],
                                            fb["iterations"], fb["poly_n"], fb["poly_sigma"], 0)
        mean, dom = grid_features(flow, tuple(o["grid"]), o["n_bins"], o["min_magnitude"], o["min_moving_fraction"])
        means.append(mean); doms.append(dom)
        prev = gray
    out.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(out, mean=np.stack(means).astype(np.float16), dominant=np.stack(doms))
    return vid


def normal_map(flow_files, min_samples):
    """Average unit direction per cell -> normal (R,C,2), consistency (R,C): ~1 = everyone goes
    the same way there, ~0 = mixed or two-way traffic (then the rule doesn't use that cell)."""
    acc = cnt = None
    for p in flow_files:
        d = np.load(p)
        mean, valid = d["mean"].astype(np.float32), d["dominant"] >= 0
        speed = np.linalg.norm(mean, axis=-1, keepdims=True)
        unit = np.divide(mean, speed, out=np.zeros_like(mean), where=speed > 0)
        s, n = (unit * valid[..., None]).sum(0), valid.sum(0).astype(np.float64)
        acc, cnt = (s, n) if acc is None else (acc + s, cnt + n)
    avg = acc / np.maximum(cnt, 1)[..., None]
    cons = np.linalg.norm(avg, axis=-1)
    normal = np.divide(avg, cons[..., None], out=np.zeros_like(avg), where=cons[..., None] > 0)
    cons[cnt < min_samples] = 0
    return normal.astype(np.float32), cons.astype(np.float32)


def scene_of(dataset, vid):                     # ShanghaiTech: camera 01..13; manual: each video
    return vid.split("_")[0] if dataset == "shanghaitech" else vid


# ====================================================================== 3. the rules
def _sustain(flag, idx, min_run):
    """Keep runs of >= min_run consecutive flagged rows of one track (idx sorted by time)."""
    out, run = np.zeros(len(idx), bool), 0
    for k, i in enumerate(idx):
        run = run + 1 if flag[i] else 0
        if run >= min_run:
            out[k - run + 1:k + 1] = True
    return out


def counter_flow(tracks, vel, moving, normal, cons, size, fps, c):
    """COUNTER_FLOW: direction > angle_deg from where the k nearest moving people go (no usable
    crowd nearby: from the camera's normal flow, where that flow is one-way).
    TOO_FAST: >= fast_bh_per_s body heights per second and >= fast_ratio x the neighbours.
    Both must last min_seconds. Body heights make it work at any distance from the camera."""
    n = len(tracks)
    against, fast = np.zeros(n, bool), np.zeros(n, bool)
    if n == 0:
        return against, fast
    W, H = size
    R, C = cons.shape
    cx, cy = (tracks[:, 2] + tracks[:, 4]) / 2, (tracks[:, 3] + tracks[:, 5]) / 2
    bh = tracks[:, 5] - tracks[:, 3]
    speed = np.linalg.norm(vel, axis=1)
    unit = vel / np.maximum(speed, 1e-6)[:, None]
    crowd_u, crowd_c = np.zeros((n, 2), np.float32), np.zeros(n, np.float32)
    crowd_s, n_nb = np.full(n, np.nan, np.float32), np.zeros(n, np.int32)
    frames = tracks[:, 0].astype(int)
    order = np.argsort(frames, kind="stable")
    for rows in np.split(order, np.flatnonzero(np.diff(frames[order])) + 1):     # people of one frame
        if len(rows) < 2:
            continue
        pts = np.stack([cx[rows], cy[rows]], 1)
        dist = np.linalg.norm(pts[:, None] - pts[None], axis=-1)
        for a, r in enumerate(rows):
            ok = moving[rows] & (dist[a] <= c["crowd_radius_boxes"] * bh[r]) & (np.arange(len(rows)) != a)
            nb = rows[ok][np.argsort(dist[a][ok])][: c["crowd_k"]]
            if len(nb):
                m = unit[nb].mean(0)
                crowd_c[r] = np.linalg.norm(m)
                crowd_u[r] = m / max(crowd_c[r], 1e-6)
                crowd_s[r], n_nb[r] = np.median(speed[nb] / np.maximum(bh[nb], 1)), len(nb)
    cos_lim = np.cos(np.deg2rad(c["angle_deg"]))
    col, row = np.clip((cx * C / W).astype(int), 0, C - 1), np.clip((cy * R / H).astype(int), 0, R - 1)
    has_crowd = (n_nb >= c["min_crowd"]) & (crowd_c >= c["crowd_consistency"])
    vs_crowd = has_crowd & ((unit * crowd_u).sum(1) <= cos_lim)
    vs_scene = ~has_crowd & (cons[row, col] >= c["min_flow_consistency"]) & ((unit * normal[row, col]).sum(1) <= cos_lim)
    a_raw = moving & (vs_crowd | vs_scene)
    bhs, crowd_bhs = speed / np.maximum(bh, 1) * fps, crowd_s * fps
    f_raw = moving & (bhs >= c["fast_bh_per_s"]) & (np.isnan(crowd_bhs) | (bhs >= c["fast_ratio"] * np.nan_to_num(crowd_bhs)))
    run = max(1, int(round(c["min_seconds"] * fps)))
    for _, idx in per_person(tracks):
        against[idx[_sustain(a_raw, idx, run)]] = True
        fast[idx[_sustain(f_raw, idx, run)]] = True
    return against, fast


def straightness(pts, step):
    """(start -> end distance) / path length of a trajectory sampled every `step` points:
    ~1 = walks straight somewhere, ~0 = goes back and forth. Sampling (about 2 per second) keeps
    box jitter from inflating the path length."""
    p = pts[::max(int(step), 1)]
    if len(p) < 3:
        return 1.0, 0.0
    path = float(np.linalg.norm(np.diff(p, axis=0), axis=1).sum())
    return (float(np.linalg.norm(p[-1] - p[0])) / path if path > 0 else 1.0), path


def in_polygons(pts, polygons):
    """(n,) True where a point (640x360 frame coordinates) is inside any of the polygons."""
    out = np.zeros(len(pts), bool)
    for poly in polygons or []:
        cnt = np.asarray(poly, np.float32).reshape(-1, 1, 2)
        out |= np.array([cv2.pointPolygonTest(cnt, (float(x), float(y)), False) >= 0 for x, y in pts])
    return out


def loitering(tracks, fps, c, camera=None):
    """LOITERING at frame t, looking at the last `seconds` (person visible >= min_coverage of it):
      standing:  every (smoothed) box centre stays within radius_boxes body heights of their mean;
      pacing:    stays within wander_radius_boxes, walks >= min_path_boxes, but gets nowhere:
                 straightness = start-end distance / path length <= max_straightness
                 (going back and forth; dwell time + directionality as in Nunez et al., WACVW 2024);
      zone:      (if this camera has `zones`) inside a watched zone >= min_coverage of the window.
    Never inside the camera's `exclude` zones (benches, a bus stop: waiting there is normal).
    Body heights make it work at any distance from the camera."""
    out = np.zeros(len(tracks), bool)
    if len(tracks) == 0:
        return out
    cx, cy = (tracks[:, 2] + tracks[:, 4]) / 2, (tracks[:, 3] + tracks[:, 5]) / 2
    win, step = c["seconds"] * fps, max(int(round(fps / 2)), 1)
    zones, exclude = (c.get("zones") or {}).get(camera), (c.get("exclude") or {}).get(camera)
    in_zone = in_polygons(np.stack([cx, cy], 1), zones) if zones else None
    for _, idx in per_person(tracks):
        f, pts = tracks[idx, 0], np.stack([cx[idx], cy[idx]], 1)
        if len(pts) > 2:                                          # moving average: box jitter out
            k = min(5, len(pts))
            pad = np.pad(pts, ((k // 2, k - 1 - k // 2), (0, 0)), mode="edge")
            pts = np.stack([np.convolve(pad[:, j], np.ones(k) / k, mode="valid") for j in range(2)], 1)
        bh = float(np.median(tracks[idx, 5] - tracks[idx, 3]))
        start = 0
        for k in range(len(idx)):
            if f[k] - f[0] < win:
                continue
            while f[k] - f[start] > win:
                start += 1
            w = pts[start:k + 1]
            if len(w) < c["min_coverage"] * win:
                continue
            spread = np.linalg.norm(w - w.mean(0), axis=1).max()
            hit = spread <= c["radius_boxes"] * bh                                        # standing
            if not hit and spread <= c.get("wander_radius_boxes", 0) * bh:                # pacing
                s, path = straightness(w, step)
                hit = path >= c["min_path_boxes"] * bh and s <= c["max_straightness"]
            if not hit and in_zone is not None:                                           # watched zone
                hit = in_zone[idx[start:k + 1]].sum() >= c["min_coverage"] * win
            if hit and exclude and in_polygons(w.mean(0, keepdims=True), exclude)[0]:
                hit = False
            out[idx[k]] = hit
    return out


def detect_events(cfg, tracks, vel, moving, normal, cons, fps, camera=None):
    """flags (n,) per tracking row: 1 LOITERING | 2 COUNTER_FLOW | 4 TOO_FAST.
    camera: its id (e.g. "01") selects the loitering zones of that camera, if any."""
    flags = np.zeros(len(tracks), np.uint8)
    if len(tracks):
        against, fast = counter_flow(tracks, vel, moving, normal, cons, tuple(cfg["frame_size"]), fps, cfg["counter_flow"])
        flags[against] |= COUNTER
        flags[fast] |= FAST
        flags[loitering(tracks, fps, cfg["loitering"], camera)] |= LOITER
    return flags


def summarize(tracks, flags, fps):
    """Per-row flags -> one event per person and type, with start / end times."""
    events, gap = [], int(fps * 0.5)
    for tid, idx in per_person(tracks):
        for bit, (name, reason) in EVENTS.items():
            fr = tracks[idx[(flags[idx] & bit) > 0], 0].astype(int)
            if not len(fr):
                continue
            start = prev = fr[0]
            for x in list(fr[1:]) + [None]:
                if x is None or x - prev > gap:
                    events.append({"track_id": int(tid), "event": name, "reason": reason, "start_frame": int(start),
                                   "end_frame": int(prev), "start_s": round(start / fps, 2), "end_s": round(prev / fps, 2)})
                    start = x
                if x is not None:
                    prev = x
    return sorted(events, key=lambda e: e["start_frame"])


# ====================================================================== the three steps for a dataset
def cache(cfg, kind, dataset, settings):
    """Per-video results are kept between runs (a stopped run continues), but thrown away when
    the settings they were made with change."""
    folder, settings = features_path(cfg, kind, dataset, "x").parent, json.loads(json.dumps(settings))
    sig = folder / "settings.json"
    if sig.exists() and json.loads(sig.read_text()) != settings:
        print(f"{kind} settings changed: recomputing {folder}")
        shutil.rmtree(folder)
    folder.mkdir(parents=True, exist_ok=True)
    sig.write_text(json.dumps(settings))


def track_all(cfg, dataset, vids):
    settings = {"tracking": cfg["tracking"], "frame_size": cfg["frame_size"]}
    if (cfg.get("reid") or {}).get("enabled"):                  # ReID off: old tracks stay valid
        settings["reid"] = cfg["reid"]
    cache(cfg, "tracking", dataset, settings)
    todo = [(v, d) for v, d in vids if not features_path(cfg, "tracking", dataset, v).exists()]
    tracker, t0 = PeopleTracker(cfg) if todo else None, time.time()
    for k, (v, d) in enumerate(todo, 1):
        r = tracker.video(list_frames(d))
        features_path(cfg, "tracking", dataset, v).parent.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(features_path(cfg, "tracking", dataset, v), **r)
        print(f"track [{k}/{len(todo)}] {v}: {len(np.unique(r['tracks'][:, 1]))} people ({time.time() - t0:.0f}s)")


def flow_all(cfg, dataset, vids):
    cache(cfg, "optical_flow", dataset, {"optical_flow": cfg["optical_flow"], "frame_size": cfg["frame_size"]})
    todo = [(v, d) for v, d in vids if not features_path(cfg, "optical_flow", dataset, v).exists()]
    # "spawn" = fresh worker processes: forking a process that already used CUDA (tracking) can hang
    with ProcessPoolExecutor(max_workers=cfg["run"]["workers"], mp_context=multiprocessing.get_context("spawn")) as pool:
        jobs = [pool.submit(flow_video, v, d, features_path(cfg, "optical_flow", dataset, v), cfg) for v, d in todo]
        for k, j in enumerate(as_completed(jobs), 1):
            print(f"flow [{k}/{len(todo)}] {j.result()}")
    scenes = defaultdict(list)
    for v, _ in vids:
        scenes[scene_of(dataset, v)].append(features_path(cfg, "optical_flow", dataset, v))
    for sc, files in scenes.items():
        normal, cons = normal_map(files, cfg["optical_flow"]["min_cell_samples"])
        features_path(cfg, "normal_maps", dataset, sc).parent.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(features_path(cfg, "normal_maps", dataset, sc), normal=normal, consistency=cons)


def detect_all(cfg, dataset, vids):
    out = Path(cfg["paths"]["outputs"]) / "behavior" / dataset
    (out / "events").mkdir(parents=True, exist_ok=True)
    R, C = cfg["optical_flow"]["grid"]
    counts, ys, ff = {n: 0 for n, _ in EVENTS.values()}, [], []
    for vid, _ in vids:
        tr = np.load(features_path(cfg, "tracking", dataset, vid))
        mp = features_path(cfg, "normal_maps", dataset, scene_of(dataset, vid))
        normal, cons = ((np.load(mp)["normal"], np.load(mp)["consistency"]) if mp.exists()
                        else (np.zeros((R, C, 2), np.float32), np.zeros((R, C), np.float32)))
        fps = video_fps(cfg, dataset, vid)
        flags = detect_events(cfg, tr["tracks"], tr["velocity"], tr["moving"], normal, cons, fps, scene_of(dataset, vid))
        frame_flags = np.zeros(len(tr["frame_names"]), np.uint8)
        np.bitwise_or.at(frame_flags, tr["tracks"][:, 0].astype(int), flags)
        events = summarize(tr["tracks"], flags, fps)
        np.savez_compressed(out / "events" / f"{vid}.npz", flags=flags, frame_flags=frame_flags)
        (out / "events" / f"{vid}.json").write_text(json.dumps({"video": vid, "fps": fps, "events": events}, indent=2))
        for e in events:
            counts[e["event"]] += 1
        if dataset == "shanghaitech":
            from src.dataset import video_labels
            ys.append(video_labels(cfg, vid, len(frame_flags)))
            ff.append(frame_flags > 0)
    metrics = {"videos": len(vids), "events": counts}
    if ys:
        from src.evaluate import binary_metrics
        metrics["frame_level"] = binary_metrics(np.concatenate(ys), np.concatenate(ff))
    (out / "metrics.json").write_text(json.dumps(metrics, indent=2))
    print(json.dumps(metrics, indent=2))


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--dataset", required=True, choices=["shanghaitech", "manual"])
    ap.add_argument("--limit", type=int, help="only N videos (quick test)")
    a = ap.parse_args()
    cfg = load_config("configs/behavior.yaml")
    vids = list_videos(frames_dir(cfg, a.dataset))
    test, normal = vids, vids                                  # manual: the same videos for both
    if a.dataset == "shanghaitech":
        from src.dataset import load_split
        split = load_split(cfg)
        test, normal = [x for x in vids if x[0] in split["test"]], [x for x in vids if x[0] in split["train"]]
    test, normal = test[: a.limit], normal[: a.limit]
    track_all(cfg, a.dataset, test)
    flow_all(cfg, a.dataset, normal)
    detect_all(cfg, a.dataset, test)


if __name__ == "__main__":
    main()
