# Tracking: keeping each person's ID (boxes only vs + ReID)

The behavior rules judge each *person* over time (LOITERING needs 10 s of the same ID), and the
multi-camera plan joins people across cameras by their ID. So the tracker must keep one ID per
person, also when the person is hidden for a moment. This page measures how well it does that, with
and without appearance (ReID). Stage 2 of the multi-camera roadmap.

```bash
python third_party/fetch.py              # TrackEval (the benchmark's official metric code) + torchreid (tests only)
python -m src.models.reid download       # OSNet weights (or: dvc pull weights/osnet_x1_0_msmt17_combineall.pth.dvc)
# MOT17.zip (5.9 GB) from https://motchallenge.net/data/MOT17.zip into data/external/_download/
dvc repro -s track_mot17                 # = python -m src.track_eval (detection 15 min, then ~5 min)
```

## What changed in the tracker
`IoUTracker` (`src/behavior.py`) matches detections to tracks by box overlap (IoU), confident
detections first (ByteTrack). With `reid.enabled: true` (`configs/behavior.yaml`) it also uses how
the person **looks** (the BoT-SORT idea):

1. **OSNet x1.0** (`src/models/reid.py`, Zhou et al., ICCV 2019; our own PyTorch code, 2,169,508
   parameters, torchreid's weights trained on all of MSMT17) turns each person crop (256x128) into 512
   numbers of length 1. Same person -> cosine similarity near 1. `tests/test_reid.py`: identical output
   to torchreid's `osnet.py` with the same weights.
2. **Match score** = IoU + `weight` x similarity (confident detections only; weak ones are often half
   hidden, so their crop is poor, and are matched by IoU only, as before).
3. **Veto**: a detection that looks too different (similarity < `min_similarity`) never continues a track.
4. **Re-find**: a track that has been lost (for up to `max_lost` frames) takes back a detection with *no*
   box overlap if it looks very similar (>= `refind_similarity`) and is within `refind_boxes` body heights.
5. Each track's look is a running average of its crops (`ema` 0.9), so one bad crop changes it little.

With ReID off the tracker gives exactly the v4.x tracks (`tests/test_behavior.py`), so the published
results and the ShanghaiTech tracking cache stay valid. **ReID is off by default for now** (see the end).

## Protocol
- **Data:** the 7 MOT17 training sequences (5,316 frames, 1920x1080 except MOT17-05 at 640x480; the test
  sequences have no public labels). Our own detector (Keypoint R-CNN, `detector_size` 800,
  `detector_conf` 0.5, the behavior settings), not MOT17's public detections.
- **Halves:** each sequence is cut in two, as in ByteTrack. The **tune** half (first) is used to choose
  the ReID settings; the result is reported on the **val** half (second), which was never used to
  choose anything. Nothing is trained.
- **Choice rule:** among 144 settings (`configs/mot17.yaml`, `tune:`), the best IDF1 that has **no more
  ID switches** than boxes only on the tune half. A higher IDF1 bought with more switches would
  move IDs between people, which is worse for the behavior rules than a new ID.
- **Metrics** (TrackEval, `third_party/TrackEval`): HOTA (balance of finding people, DetA, and keeping
  their IDs, AssA), IDF1 (share of boxes with the person's right ID), MOTA (mostly detection), IDSW
  (times a person's ID changes), IDs (number of IDs we gave out; there are 339 real people).

## Results (val halves, 2,659 frames, 339 people)

| Tracker | HOTA | DetA | AssA | IDF1 | MOTA | IDSW | IDs given |
|---|---|---|---|---|---|---|---|
| Boxes only (v4.x) | 45.0 | 42.4 | 48.6 | 51.8 | 35.8 | **764** | 1546 |
| Boxes only, lost tracks kept 60 frames | 44.7 | 42.4 | 48.0 | 51.6 | 35.5 | 786 | 1425 |
| **+ ReID** (chosen: weight 3, veto 0.4, re-find 0.7, 60 frames) | **47.3** | 42.2 | **53.8** | **55.6** | 35.7 | 792 | **1061** |
| + ReID, best IDF1 on tune (weight 8, veto 0.4, re-find 0.65, 30 frames) | 47.8 | 42.4 | 54.7 | 56.8 | 35.8 | 882 | 1095 |

Source: `outputs/tracking/mot17/metrics.json`; every setting tried: `outputs/tracking/mot17/tuning.csv`.

- **ReID helps keeping IDs:** IDF1 +3.8, AssA +5.2, HOTA +2.3, and 31% fewer IDs given out (a person
  hidden behind someone gets their old ID back instead of a new one). This is what LOITERING needs:
  before, a new ID restarted the person's 10 s clock.
- **Keeping lost tracks longer without ReID does not help** (row 2): the gain comes from appearance, not
  from waiting longer.
- **ID switches did not go down** (764 -> 792, +4%). The settings were chosen so they would not rise on
  the tune half, and on the val half they rise slightly. Fewer fragments but a few more wrong
  re-finds. Above `weight` 3 IDF1 rises further while switches climb (`tuning.csv`); the last row shows
  that trade-off.
- **Detection limits everything:** DetA is 42 for all rows (Keypoint R-CNN at 800 px misses small, far
  people in 1080p). ByteTrack reports IDF1 79.3 / MOTA 76.6 on a similar half split with a YOLOX
  detector trained on MOT17; most of that gap is the detector (ours is COCO-trained, untouched).
- **What we found on the way:** forbidding a pair with a score of -infinity made the Hungarian
  algorithm prefer *more* weak matches over fewer strong ones (HOTA 43.8 with every ReID part switched
  off, vs 45.0 for boxes only). A forbidden pair now scores 0, like "leave both unmatched".

## Cost
On the RTX 4050 laptop: detector 126 ms per 1080p frame, OSNet 20 ms per frame (19.8 people per frame,
crops cut on the CPU). ReID adds about 16% to the tracking time. Live use needs the faster detector
first (CLAUDE.md, "real camera").

## Next
- Turn ReID on for the ShanghaiTech behavior results (re-tracks the 107 test videos, ~1.5 h; then a new
  version) and check the LOITERING events on video.
- Multi-camera stage 4 reuses the same 512-number vectors to match tracklets across cameras.
- Fewer wrong re-finds: also require the direction of travel to agree, or keep a track's last few looks
  instead of one average (StrongSORT).
