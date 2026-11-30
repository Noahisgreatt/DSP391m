"""How well does our tracker keep each person's ID? Measured on MOT17, the standard benchmark for
tracking people, for the tracker with boxes only (v4.x) and with ReID (multi-camera roadmap stage 2).

    python -m src.track_eval prepare   unpack MOT17 (7 training sequences) and cut each in two halves
    python -m src.track_eval detect    our Keypoint R-CNN people + OSNet vectors on every frame (cached)
    python -m src.track_eval run       choose ReID settings on the "tune" halves, report the "val" halves
    python -m src.track_eval           all three
Settings: configs/mot17.yaml (+ the tracker / detector of configs/behavior.yaml).
Out: outputs/tracking/mot17/metrics.json (the table in docs/tracking.md), tuning.csv (every setting
     tried), trackers/val/<variant>/data/<sequence>.txt (the tracks, MOT format). DVC: track_mot17.

Metrics (computed by TrackEval, the benchmark's official code, fetched by third_party/fetch.py):
  IDF1   share of the people's boxes that carry their correct ID (1 = never mixed up)
  HOTA   balance of finding people (DetA) and keeping their IDs (AssA)
  MOTA   1 - (missed + false + ID switches) / people's boxes; mostly a detection score
  IDSW   number of times a person's ID changes (fewer = better)
"""
from __future__ import annotations

import argparse
import builtins
import csv
import itertools
import json
import shutil
import sys
import time
import zipfile
from configparser import ConfigParser
from pathlib import Path

import cv2
import numpy as np
import torch

from src.behavior import IoUTracker, PeopleTracker, cache
from src.utils import ROOT, features_path, load_config

TRACKEVAL = ROOT / "third_party" / "TrackEval"
METRICS = ("HOTA", "DetA", "AssA", "IDF1", "MOTA", "IDSW", "IDs", "GT_IDs")


# ---------------------------------------------------------------- 1. data
def seq_length(seq_dir: Path) -> int:
    ini = ConfigParser()
    ini.read(seq_dir / "seqinfo.ini")
    return int(ini["Sequence"]["seqLength"])


def halves(n: int) -> dict:
    """Frames (1-based, inclusive) of each half: tune = first half, val = the rest."""
    return {"tune": (1, n // 2), "val": (n // 2 + 1, n)}


def half_length(n: int, half: str) -> int:
    a, b = halves(n)[half]
    return b - a + 1


def prepare(cfg):
    m = cfg["mot17"]
    root, zpath = ROOT / m["root"], ROOT / m["zip"]
    for seq in m["sequences"]:
        src = root / "train" / f"{seq}-FRCNN"
        if not (src / "gt" / "gt.txt").exists():
            if not zpath.exists():
                raise SystemExit(f"{zpath} missing: download https://motchallenge.net/data/MOT17.zip there")
            with zipfile.ZipFile(zpath) as z:
                names = [n for n in z.namelist() if f"/train/{seq}-FRCNN/" in n]
                print(f"unpacking {seq} ({len(names)} files)")
                for n in names:
                    rel = Path(n.split(f"/train/{seq}-FRCNN/", 1)[1])
                    if n.endswith("/") or rel.parts[0] == "det":
                        continue
                    (src / rel).parent.mkdir(parents=True, exist_ok=True)
                    (src / rel).write_bytes(z.read(n))
        n = seq_length(src)
        gt = np.loadtxt(src / "gt" / "gt.txt", delimiter=",")
        for half, (a, b) in halves(n).items():          # the labels of each half, frames counted from 1
            g = gt[(gt[:, 0] >= a) & (gt[:, 0] <= b)].copy()
            g[:, 0] -= a - 1
            out = root / "halves" / half / seq / "gt"
            out.mkdir(parents=True, exist_ok=True)
            np.savetxt(out / "gt.txt", g, delimiter=",", fmt="%d,%d,%.2f,%.2f,%.2f,%.2f,%d,%d,%.6f")
        print(f"{seq}: {n} frames, {len(np.unique(gt[:, 1]))} labelled ids")


# ---------------------------------------------------------------- 2. people + appearance, once
def detect(cfg):
    from src.models.reid import WEIGHTS, ReID
    m, t = cfg["mot17"], cfg["tracking"]
    cache(cfg, "mot17", "detections", {"detector_conf": t["detector_conf"], "detector_size": t["detector_size"],
                                        "reid": WEIGHTS})
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    people, reid = None, None
    for seq in m["sequences"]:
        out = features_path(cfg, "mot17", "detections", seq)
        if out.exists():
            continue
        if people is None:
            people, reid = PeopleTracker(cfg, device), ReID(device)
        imgs = sorted((ROOT / m["root"] / "train" / f"{seq}-FRCNN" / "img1").glob("*.jpg"))
        frame, boxes, scores, feats, t_det, t_reid = [], [], [], [], 0.0, 0.0
        for k, p in enumerate(imgs, 1):
            img = cv2.imread(str(p))
            sync = torch.cuda.synchronize if device.type == "cuda" else (lambda: None)
            t0 = time.perf_counter()
            d = people.net([people.to_rgb(img, device)])[0]
            b, s = d["boxes"].cpu().numpy(), d["scores"].cpu().numpy()
            t1 = time.perf_counter()
            f = reid(img, b)
            sync()
            t_det, t_reid = t_det + t1 - t0, t_reid + time.perf_counter() - t1
            frame.append(np.full(len(b), k)), boxes.append(b), scores.append(s), feats.append(f.astype(np.float16))
        np.savez_compressed(out, frame=np.concatenate(frame), boxes=np.concatenate(boxes),
                            scores=np.concatenate(scores), feats=np.concatenate(feats), n_frames=len(imgs),
                            image_size=img.shape[:2], detector_s=t_det, reid_s=t_reid)
        print(f"{seq}: {len(imgs)} frames, {sum(map(len, boxes)) / len(imgs):.1f} people/frame, "
              f"detector {1000 * t_det / len(imgs):.0f} ms + ReID {1000 * t_reid / len(imgs):.1f} ms per frame")


# ---------------------------------------------------------------- 3. track + score
def make(cfg, variant) -> IoUTracker:
    t = cfg["tracking"]
    r = variant.get("reid")
    reid = None if r is None else (cfg["reid"] if r == "default" else r)
    return IoUTracker(t["match_iou"], variant.get("max_lost", t["max_lost"]), reid=reid)


def track(cfg, variant, det, first, last) -> np.ndarray:
    """MOT rows (frame, id, x, y, w, h, score) for frames first..last, counted from 1 again."""
    tr, rows, use = make(cfg, variant), [], variant.get("reid") is not None
    for k in range(first, last + 1):
        i = det["frame"] == k
        b, s = det["boxes"][i], det["scores"][i]
        ids = tr.update(b, s, det["feats"][i].astype(np.float32) if use else None)
        for box, tid, sc in zip(b, ids, s):
            if tid > 0:
                rows.append([k - first + 1, tid, box[0], box[1], box[2] - box[0], box[3] - box[1], sc])
    return np.array(rows).reshape(-1, 7)


def trackeval(cfg, half, names) -> dict:
    """{tracker name: {metric: value}} on all sequences of a half, by the official TrackEval code."""
    if not (TRACKEVAL / "trackeval").exists():
        raise SystemExit("TrackEval missing: python third_party/fetch.py")
    for a in ("int", "float", "bool"):          # TrackEval still uses np.int ..., removed in numpy 1.24
        if not hasattr(np, a):
            setattr(np, a, getattr(builtins, a))
    sys.path.insert(0, str(TRACKEVAL))
    import trackeval as te
    m, out = cfg["mot17"], ROOT / cfg["out"]
    lengths = {s: half_length(seq_length(ROOT / m["root"] / "train" / f"{s}-FRCNN"), half) for s in m["sequences"]}
    ev = te.Evaluator({"USE_PARALLEL": True, "NUM_PARALLEL_CORES": 8, "PRINT_RESULTS": False, "PRINT_CONFIG": False,
                       "TIME_PROGRESS": False, "OUTPUT_SUMMARY": False, "OUTPUT_DETAILED": False, "PLOT_CURVES": False})
    ds = te.datasets.MotChallenge2DBox({"GT_FOLDER": str(ROOT / m["root"] / "halves" / half),
                                        "TRACKERS_FOLDER": str(out / "trackers" / half), "TRACKERS_TO_EVAL": names,
                                        "SKIP_SPLIT_FOL": True, "SEQ_INFO": lengths, "PRINT_CONFIG": False})
    mets = [te.metrics.HOTA(), te.metrics.CLEAR({"PRINT_CONFIG": False}), te.metrics.Identity({"PRINT_CONFIG": False})]
    # (TrackEval adds its Count metric itself)
    res, _ = ev.evaluate([ds], mets)
    table = {}
    for n in names:
        r = res["MotChallenge2DBox"][n]["COMBINED_SEQ"]["pedestrian"]
        table[n] = {"HOTA": 100 * float(np.mean(r["HOTA"]["HOTA"])), "DetA": 100 * float(np.mean(r["HOTA"]["DetA"])),
                    "AssA": 100 * float(np.mean(r["HOTA"]["AssA"])), "IDF1": 100 * float(r["Identity"]["IDF1"]),
                    "MOTA": 100 * float(r["CLEAR"]["MOTA"]), "IDSW": int(r["CLEAR"]["IDSW"]),
                    "IDs": int(r["Count"]["IDs"]), "GT_IDs": int(r["Count"]["GT_IDs"])}
    return table


def write_tracks(cfg, half, name, variant, dets):
    folder = ROOT / cfg["out"] / "trackers" / half / name / "data"
    folder.mkdir(parents=True, exist_ok=True)
    for seq, det in dets.items():
        a, b = halves(int(det["n_frames"]))[half]
        rows = track(cfg, variant, det, a, b)
        with open(folder / f"{seq}.txt", "w") as f:
            for r in rows:
                f.write(f"{int(r[0])},{int(r[1])},{r[2]:.2f},{r[3]:.2f},{r[4]:.2f},{r[5]:.2f},{r[6]:.4f},-1,-1,-1\n")


def run(cfg):
    m, out = cfg["mot17"], ROOT / cfg["out"]
    dets = {s: dict(np.load(features_path(cfg, "mot17", "detections", s))) for s in m["sequences"]}
    shutil.rmtree(out / "trackers", ignore_errors=True)
    # 1 choose ReID settings on the tune halves
    base = {k: v for k, v in cfg["reid"].items() if k != "enabled"}
    grid = [dict(base, **dict(zip(cfg["tune"], vals))) for vals in itertools.product(*cfg["tune"].values())]
    names = [f"reid_{i:02d}" for i in range(len(grid))]
    for n, g in zip(names, grid):
        write_tracks(cfg, "tune", n, {"reid": g}, dets)
    for n, v in cfg["variants"].items():
        write_tracks(cfg, "tune", n, v, dets)
    tune = trackeval(cfg, "tune", names + list(cfg["variants"]))
    shutil.rmtree(out / "trackers" / "tune")                 # 100s of track files, scores kept below
    with open(out / "tuning.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow([*cfg["tune"], *METRICS])
        for n, g in zip(names, grid):
            w.writerow([g[k] for k in cfg["tune"]] + [round(tune[n][k], 2) for k in METRICS])
    # chosen = best IDF1 among the settings with no more ID switches than boxes only (a better
    # IDF1 bought with more ID switches would move IDs between people); best_idf1 = no condition
    key = lambda i: (round(tune[names[i]]["IDF1"], 2), tune[names[i]]["HOTA"])
    ok = [i for i in range(len(grid)) if tune[names[i]]["IDSW"] <= tune["boxes_only"]["IDSW"]] or range(len(grid))
    chosen, best_idf1 = grid[max(ok, key=key)], grid[max(range(len(grid)), key=key)]
    pick = lambda g: {k: g[k] for k in cfg["tune"]}
    print("chosen on the tune halves:", pick(chosen), "| best IDF1 alone:", pick(best_idf1))
    if any(cfg["reid"][k] != chosen[k] for k in cfg["tune"]):
        print("NOTE: configs/behavior.yaml reid: differs from the chosen settings above")
    # 2 report on the val halves (never used to choose)
    variants = dict(cfg["variants"], reid_chosen={"reid": chosen}, reid_best_idf1={"reid": best_idf1})
    for n, v in variants.items():
        write_tracks(cfg, "val", n, v, dets)
    val = trackeval(cfg, "val", list(variants))
    frames = sum(int(d["n_frames"]) for d in dets.values())
    speed = {"detector_ms_per_frame": 1000 * sum(float(d["detector_s"]) for d in dets.values()) / frames,
             "reid_ms_per_frame": 1000 * sum(float(d["reid_s"]) for d in dets.values()) / frames,
             "people_per_frame": sum(len(d["frame"]) for d in dets.values()) / frames,
             "device": torch.cuda.get_device_name() if torch.cuda.is_available() else "cpu"}
    metrics = {"val": val, "tune": {n: tune[n] for n in cfg["variants"]}, "reid_chosen": pick(chosen), "reid_best_idf1": pick(best_idf1), "speed": speed,
               "sequences": m["sequences"], "frames": {h: sum(half_length(int(d["n_frames"]), h) for d in dets.values()) for h in m["halves"]}}
    (out / "metrics.json").write_text(json.dumps(metrics, indent=2))
    print(f"\n{'val half':<16}" + "".join(f"{k:>8}" for k in METRICS))
    for n, r in val.items():
        print(f"{n:<16}" + "".join(f"{r[k]:>8.1f}" if isinstance(r[k], float) else f"{r[k]:>8}" for k in METRICS))


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("step", nargs="?", choices=["prepare", "detect", "run", "all"], default="all")
    a = ap.parse_args()
    cfg = load_config("configs/behavior.yaml", "configs/mot17.yaml")
    (ROOT / cfg["out"]).mkdir(parents=True, exist_ok=True)
    for name, step in (("prepare", prepare), ("detect", detect), ("run", run)):
        if a.step in (name, "all"):
            step(cfg)


if __name__ == "__main__":
    main()
