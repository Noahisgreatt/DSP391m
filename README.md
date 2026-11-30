# DSP391m: Video anomaly detection (loitering and counter-flow)

Find abnormal behaviour in surveillance video: people **loitering**, people moving **against the
crowd** (counter-flow) or **much faster** than it, and anything else the models learn is unusual.
Data: ShanghaiTech Campus (official split: 330 normal training videos, 107 test videos with frame
labels) + our own phone videos. Four models are trained and compared on the same test set.

## Use it: upload a video, see who is abnormal

```bash
docker compose up --build -d          # (GPU: add  -f docker-compose.yml -f docker-compose.gpu.yml)
```
No Docker? `bash serve.sh` does the same (page + API on port 7860, no Grafana); `bash serve.sh --share`
adds one public https link for both, while the laptop runs it (free Cloudflare tunnel).
Open **http://localhost:7860**, upload a video, choose a model, press **Analyze**. You get the video
back with a box and a direction arrow on every person, red / yellow boxes on the people who move
against the crowd, run or loiter, the anomaly score over time, and tables of who did what and when.
The page uses the FastAPI service (http://localhost:8000/docs), which anyone can also call directly;
Grafana (http://localhost:3000) monitors both. The trained models must be in `outputs/` first
(`bash run_all.sh` or `dvc pull`). Details: [docs/mlops.md](docs/mlops.md).

### The app in one command (model 2 inside, nothing else needed)
```bash
docker run --gpus all -p 7860:7860 ghcr.io/noahisgreatt/dsp391m-app     # no NVIDIA GPU: leave out --gpus all
```
Web page: http://localhost:7860 · API: http://localhost:7860/docs. The image (`docker/Dockerfile.app`)
holds the page, the API and model 2; `bash docker/publish.sh v5.0` builds and publishes a new one.

### Online for everyone (Hugging Face Space, free CPU)
`python docker/deploy_space.py <hf-user>/dsp391m --with-model` once; after that CI/CD deploys every new
version by itself. Setup (token, GitHub secret): [docs/mlops.md](docs/mlops.md#online-for-everyone-hugging-face-space-free-cpu-deployed-by-cicd).

### Using the API from code
```bash
curl -F file=@clip.mp4 http://localhost:7860/analyze > result.json          # people, events, scores
curl -o result.mp4 http://localhost:7860$(python -c "import json;print(json.load(open('result.json'))['result_video'])")
```
```python
import requests
r = requests.post("http://localhost:7860/analyze", files={"file": open("clip.mp4", "rb")}).json()
for e in r["events"]:                       # who did what, when
    print(f"person #{e['track_id']}: {e['event']} {e['start_s']}-{e['end_s']} s ({e['reason']})")
print(r["people"][:3])                       # every person: seen from / to, main direction
print(r["abnormal_ratio"])                   # share of frames the model finds abnormal
```
All fields: http://localhost:7860/docs (same with `bash serve.sh`; with docker compose the API is on port 8000).

## Results (107 test videos)

| # | Model | Parameters | AUC micro | AUC per-video | AUC macro | EER | Frames/s |
|---|---|---|---|---|---|---|---|
| 1 | ASTT, the thesis model (4 epochs; results so far: after epoch 2) | 150.6M | 47.0% | 63.9% | 67.7% | 40.2% | 35.5 |
| 2 | ASTT improved (ours, 4 epochs) | 100.4M | 57.6% | 72.6% | **81.0%** | 33.0% | **84.2** |
| 3 | MULDE, CVPR 2024 | 70.7M | **66.7%** | **76.2%** | 75.1% | **29.9%** | 15.3 |
| 4 | MULDE improved (ours) | 58.1M | 66.3% | 71.4% | 73.5% | 33.5% | 7.9 |
| - | behavior rules (no training) | 0 | 59.9% | - | - | 40.1% | - |

Speed: RTX 4050 Laptop (`python -m src.evaluate --benchmark`). What the numbers mean and why:
[docs/models.md](docs/models.md#results-v42-107-shanghaitech-test-videos-40791-frames-17326-abnormal).

People tracking (MOT17, val halves): with ReID (OSNet appearance) the tracker keeps IDs better,
IDF1 51.8 -> 55.6 and HOTA 45.0 -> 47.3, but ID switches go from 764 to 792 (ReID is still off for the results above):
[docs/tracking.md](docs/tracking.md).

## Run everything with one command

```bash
git clone https://github.com/Noahisgreatt/DSP391m.git
cd DSP391m
bash run_all.sh --smoke     # first: quick check that every step works (tiny training runs)
bash run_all.sh             # then: the real thing, all 6 models from start to finish
```

**Stopped halfway** (power cut, closed laptop, an error you fixed)? Run the same command again:
finished steps are skipped and training continues from its last checkpoint (saved every 20 min).
To keep it running after you close the terminal:
`nohup bash run_all.sh > run_all.log 2>&1 &` and watch it with `tail -f run_all.log`.

### Splitting the work over several computers
Each computer runs only its models, then sends its results (including the extracted attributes,
so nothing is computed twice) to the main computer:
```bash
bash run_all.sh mulde_improved                          # e.g. a friend: model 4 only
tar czf model4_results.tgz outputs/training/mulde_improved outputs/evaluation/mulde_improved data/features/hiera_b16
```
On the main computer (where the versions are made and pushed):
```bash
tar xzf model4_results.tgz && bash run_all.sh mulde_improved   # minutes: reuses the results, makes a version
```
Models: `astt_baseline` (1), `astt_improved` (2, or on Kaggle: [docs/kaggle.md](docs/kaggle.md)), `mulde` (3), `mulde_improved` (4),
`astt_lite` (5, Kaggle works too), `astt_lite_smooth` (6: needs model 5's weights, then only a test run).

### What you need
| | |
|---|---|
| Computer | Linux, or Windows with WSL2 Ubuntu |
| GPU | NVIDIA, 6 GB or more (developed on an RTX 4050 Laptop) |
| Disk | about 100 GB free (data 21 GB zipped + 21 GB unpacked, weights 2 GB, features, models) |
| Python | conda (the script makes an env `dsp391m`), or Python >= 3.10 (it makes `.venv`) |
| Data | access to our DVC remote (ask the project owner), **or** a free Kaggle API token in `~/.kaggle/kaggle.json` (kaggle.com -> Settings -> API -> Create New Token) |

### What `run_all.sh` does
| Step | What | Time (rough, RTX 4050) |
|---|---|---|
| 1 | Python environment (conda env `dsp391m` or `.venv`) | minutes |
| 2 | Packages from `requirements.txt` (+ `gcc`, which PyTorch's GPU kernels need) | minutes |
| 3 | Original code of the papers into `third_party/`, checked byte-for-byte | 1 min |
| 4 | Pretrained weights into `weights/` (2 GB) | minutes |
| 5 | Data: download, unpack, official split (437 videos -> 330 train / 107 test) | ~1 h the first time |
| 6 | Behavior rules, then train + evaluate the models, saving a version after each (`--smoke`: tiny runs) | model 1: 4 epochs x 15-25 h; model 2: ~1 day (or Kaggle); 3, 4: ~4 h each + 1-3 h test |
| 7 | Print the comparison table, the speed benchmark and the list of versions | - |

### Results
| File | Content |
|---|---|
| `outputs/comparison/comparison.md` | **the main table**: AUC (micro / per-video / macro), EER, parameters of every model (use the benchmark for speed) |
| `outputs/comparison/roc.png` | ROC curves of all models |
| `outputs/comparison/benchmark.md` | parameters, ms per frame (per step), frames/s, GPU memory |
| `outputs/evaluation/<model>/metrics.json` | the numbers of one model |
| `outputs/training/<model>/` | trained model (`model.pth`), training log, settings used (`run.json`) |

## The models

| # | Model | What it is | Parameters |
|---|---|---|---|
| 1 | `astt_baseline` | The thesis model (Tran Minh Tung, ASTT), **unchanged**, trained from scratch | 150.6M |
| 2 | `astt_improved` | Our upgrade of model 1 (pretrained ViT = transfer learning, spatial tokens, residual prediction) | 100.4M |
| 3 | `mulde` | MULDE (Micorek et al., CVPR 2024): Hiera-B video features + a density network | 70.7M |
| 4 | `mulde_improved` | Our MULDE: two clip lengths, one model per camera, lighter density network | 58.1M |
| 5 | `astt_lite` | Model 2 with only the first 7 of the ViT's 12 blocks (35% smaller) | 64.9M |
| 6 | `astt_lite_smooth` | Model 5's network + Gaussian smoothing of the score over time (no training) | 64.9M |
| - | behavior rules | Tracking + rules: LOITERING / COUNTER_FLOW / TOO_FAST per person | 0 |

**No model comes from a library call.** Every network (ViT, Hiera video transformer, Keypoint
R-CNN) is PyTorch code in this project; only the pretrained *weights* are
downloaded. `tests/test_nets.py` shows each gives the same output as the reference implementation;
`tests/test_no_wrappers.py` builds every model with timm, ultralytics, CLIP, detectron2 and hiera
blocked. Details and the reason for every change: [docs/models.md](docs/models.md).

## Folder map

```
README.md  requirements.txt (+ requirements-api.txt, requirements-ui.txt)
data/                 data versioned with DVC (only pointers + data cards in git): data/README.md
notebooks/            01_eda.ipynb (the data)   02_error_analysis.ipynb (where the models fail)
src/                  ALL code of the pipeline, one file per step
  dataset/        1   prepare.py: get, unpack, split   loaders.py: feed the models
  models/         2   __init__.py: the list of models   astt.py (1, 2, 5, 6)   mulde.py (3, 4)   nets.py (networks)
                      reid.py (OSNet: what a person looks like, for the tracker)
  train.py        3   train any model (the config decides which)
  evaluate.py     4   AUC / EER of one model, comparison table, size + speed benchmark
  behavior.py     5   people tracking, loitering, counter-flow
  track_eval.py       how well the tracker keeps IDs (MOT17, boxes only vs + ReID)
  inference.py    6   one video in -> annotated video + JSON out (used by the API)
  verify.py           recompute every metric independently     release.py   versions + metadata
  utils.py            settings, paths, reading frames
configs/              ALL settings: data, behavior, api + one file per model
app/gradio_app.py     the web page (Gradio), a client of the API
api/main.py           FastAPI service + Prometheus metrics
docker/               Dockerfile.api, Dockerfile.ui (docker-compose.yml at the root), Dockerfile.app (all-in-one,
                      model 2), publish.sh (-> GitHub Packages), deploy_space.py + huggingface/ (-> Hugging Face)
.github/workflows/    CI/CD: lint, tests, Docker images checked on every push; deploy to Hugging Face on every version
reports/              results, figures (reports/figures/), how to check them: reports/README.md
docs/                 technical notes: models, tracking, MLOps, versions, Kaggle
monitoring/           Prometheus + Grafana          tests/   pytest
releases/             the version cards (v2.0, v4.0 ...)
third_party/          the thesis code, TrackEval, torchreid (tests only): downloaded at a fixed version, never edited
run_all.sh  serve.sh  kaggle.sh   one command for everything / the web page / training on Kaggle
dvc.yaml  dvc.lock    the pipeline and the exact version of every file (dvc dag draws it)
outputs/ (DVC)        training/<model>/  evaluation/<model>/  behavior/  comparison/
```

## One step at a time (what run_all.sh calls)
```bash
python -m src.train    --config configs/astt_baseline.yaml --smoke   # 2-minute test of one model
python -m src.train    --config configs/astt_baseline.yaml   # train one model (resumes if stopped)
python -m src.evaluate --config configs/astt_baseline.yaml   # AUC / EER on the 107 test videos
python -m src.evaluate --compare                             # table of all evaluated models
python -m src.evaluate --benchmark                           # size and speed of every model
python -m src.verify                                         # recompute every AUC / EER independently (check the numbers)
python -m src.behavior --dataset shanghaitech                # loitering / counter-flow rules
python -m src.inference --video clip.mp4 --model mulde_improved   # one video -> outputs/inference/clip/
python -m src.release --note "what changed"                  # save a new version (v1.0, v1.1, v2.0 ...)
jupyter nbconvert --to notebook --execute --inplace notebooks/*.ipynb   # EDA + error analysis -> reports/figures/
python -m pytest -q tests                                    # everything still works?
```
Same with DVC (records what was run): `dvc repro train@astt_baseline`, `dvc repro evaluate@mulde`,
`dvc repro compare`.

## Versions (v1.0, v1.1, v2.0 ...)
Every change gets a version with a metadata card (data md5, code, every setting, each model's
weights md5 and test metrics). The number is chosen automatically: a **new model** -> v2.0, v3.0;
**anything else changed** (data, code, a setting, retrained weights) -> v2.1, v2.2.
```bash
python -m src.release --note "learning rate 2e-4"   # make the next version (git commit + tag)
python -m src.release --list                       # all versions (also in releases/README.md)
python -m src.release --diff v1.0 v2.1             # what changed, in words
git checkout v1.0 && dvc pull                      # exactly that version back
```
`run_all.sh` saves one after each model. Our versions so far: v2.0 (models 1 + 3), v4.0 (+ models 2, 4),
v4.1 (model 2 evaluated), v4.2 (model 1 evaluated: all four results). Details:
[docs/versioning.md](docs/versioning.md).

## MLOps
DVC (data, models, pipeline, versions v1-v4 with metadata cards: [docs/versioning.md](docs/versioning.md)),
FastAPI (`uvicorn api.main:app` -> http://localhost:8000/docs), web page (Gradio, :7860), Docker +
Prometheus + Grafana (`docker compose up --build -d` -> Grafana http://localhost:3000). Details: [docs/mlops.md](docs/mlops.md).

## Where is ...? (for questions in the defence)
| Question | Answer |
|---|---|
| How do I run everything? | `bash run_all.sh` |
| How does a user try it? | `docker compose up --build -d`, then http://localhost:7860 |
| What does the API return? What errors? | `/docs` on the API (schemas: `api/schemas.py`); every error is `{"error": code, "detail": text}` with status 400 / 404 / 413 / 415 / 422 / 500 |
| Where is the thesis model? Is it really unchanged? | `src/models/astt.py` (ASTTThesis) on top of `third_party/ASTT`; `python third_party/fetch.py --check` proves the repo files are unedited; `tests/test_models.py` checks 150,579,876 parameters |
| Did you use a model API / wrapper? | No: `src/models/nets.py`; proof in `tests/test_nets.py` and `tests/test_no_wrappers.py` |
| What did you improve? | `configs/astt_improved.yaml`, `configs/mulde_improved.yaml`: every change marked `[CHANGE]`; reasons in docs/models.md |
| How are loitering / counter-flow decided? | `src/behavior.py` (functions `loitering`, `counter_flow`); thresholds in `configs/behavior.yaml` |
| Does the tracker keep a person's ID? | `python -m src.track_eval` (DVC stage `track_mot17`): HOTA / IDF1 / ID switches on MOT17 with TrackEval, boxes only vs + ReID: docs/tracking.md |
| How is accuracy measured? | `src/evaluate.py` (one metric code for all models); `python -m src.verify` recomputes it independently from the saved per-frame scores and the dataset's own labels |
| Which videos are train / test? | `data/metadata/split.json`, made by `src/dataset/` |
| What changed between two versions? | `python -m src.release --diff v1.0 v2.0` (or `dvc metrics diff v1.0 v2.0`) |
| How do I get exactly version 1 back? | `git checkout v1.0 && dvc pull` |
