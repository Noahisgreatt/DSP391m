# DSP391m: notes for Claude Code

Video anomaly detection for fixed CCTV: which frames are abnormal (models 1-6) and who is
abnormal and why (behavior rules: LOITERING, COUNTER_FLOW, TOO_FAST). Coursework (FPT, DSP391m),
report in English. The student is a beginner: explain in Vietnamese, step by step, simply.

## Goal: works on a REAL camera
The system must run live on a real camera (webcam / RTSP IP camera / phone stream) at a usable
frame rate (>= 15-25 fps on the RTX 4050 laptop), not only on uploaded files. Speed is decided by
the whole pipeline, mostly people detection + tracking (Keypoint R-CNN is the slow part; model 2
alone runs 84 fps). Prefer: a lighter / faster person detector, detection on every n-th frame,
fp16, ONNX / TensorRT, streaming input (src/inference.py reads files today), bounded memory.

## Rules of the course (do not break)
- The anomaly models we REPORT and compare (models 1-6 and new ones) have MORE THAN 25M parameters (> 25,000,000: models must not be too small)
  (course requirement, checked in tests/test_models.py). For live use we may also ship faster
  deployment variants of them (fp16, ONNX / TensorRT, pruned / distilled copies) and small
  helpers (person detector, ReID, tracker) below 25M: say so in docs/models.md and always report
  the > 25M model's accuracy next to the fast variant's accuracy and fps.
- No model wrappers: no `YOLO()`, `timm.create_model`, `clip.load`, torchreid models, detectron2...
  Networks are our own PyTorch code (src/models/); only pretrained *weights* are downloaded.
  `tests/test_no_wrappers.py` enforces it; add new networks there and a parity test in tests/.
- Third-party code is downloaded by `third_party/fetch.py`, never committed (licences).
- English in code, docs and commits.

## Where things are
- README.md (overview, results), docs/models.md (every model and change), docs/tracking.md
  (tracker + ReID on MOT17), docs/mlops.md,
  docs/versioning.md, reports/README.md. Multi-camera roadmap: the Claude project doc
  `claude/multicam_plan.md` (also given to the student as a markdown file).
- src/dataset (data), src/models/__init__.py (MODELS: the one list of models), src/models/{astt,
  astt_fast,mulde,nets,reid}.py, src/train.py, src/evaluate.py, src/behavior.py (tracking + rules), src/track_eval.py (MOT17),
  src/inference.py (one video end to end), src/verify.py, src/release.py (versions), api/, app/.
- configs/*.yaml hold every setting; dvc.yaml is the pipeline; run_all.sh runs it all.

## Commands
- Tests + lint (must pass before every commit): `python -m pytest -q tests` and `ruff check .`
- One stage: `dvc repro -s <stage>` (e.g. `behavior@shanghaitech`); status: `dvc status`.
- New version after a result changes: `python -m src.release --note "..."`, then
  `git push --follow-tags` (CI/CD runs on GitHub Actions).
- Web page + API: `bash serve.sh` (localhost:7860), public link: `bash serve.sh --share`.

## Careful with DVC
- Changing a file listed as a dependency in dvc.yaml (src/models/nets.py, src/train.py,
  src/evaluate.py, src/behavior.py, configs...) makes DVC want to re-run hours of training /
  evaluation. Put new helpers in new files where it makes sense; if only files moved and no
  result changed, run the sync loop in docs/versioning.md ("After files were renamed").
- Never `dvc commit` a training stage while it is still training.

## State (2026-11-30)
- Results v4.2 (models 1-4) and v4.4 (new loitering rule). Model 1 is set to 4 epochs but
  trained 2 so far (`dvc repro -s -f train@astt_baseline` continues it). Model 5 (`astt_lite`)
  not trained yet (Kaggle: `kaggle.sh astt_lite`); model 6 = model 5 + smoothing.
- data/raw/manual (phone videos) is missing from the DVC cache and remote.
- Hugging Face Docker Spaces need PRO now; public access is `serve.sh --share`.
- Not yet live: src/inference.py and the API take a video file; a camera stream input
  (cv2.VideoCapture on an RTSP URL / webcam index, rolling window of frames, results per second)
  is still to be built, then measured: fps end to end on the laptop.
- Multi-camera stage 2 (ReID) done: OSNet x1.0 in src/models/reid.py (weights
  weights/osnet_x1_0_msmt17_combineall.pth, also in DVC), appearance in IoUTracker (`reid:` in
  configs/behavior.yaml, enabled: false so v4.x tracks stay valid). MOT17 val halves (dvc stage
  track_mot17): IDF1 51.8 -> 55.6, HOTA 45.0 -> 47.3, IDs given 1546 -> 1061, IDSW 764 -> 792.
  MOT17 is in data/external/ (gitignored, not in DVC: re-download from motchallenge.net).
- Next: turn ReID on for behavior@shanghaitech (re-tracks 107 videos, ~1.5 h) and check LOITERING;
  then multi-camera stage 3 (own multi-camera recordings) or the real-camera stream input.
