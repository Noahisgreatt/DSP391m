"""The rules on hand-made tracks: a crowd walking right, one person walking left, one running,
one standing still for 12 s. And the tracker keeps ids across frames."""
import numpy as np

from src.behavior import COUNTER, FAST, LOITER, IoUTracker, detect_events, track_velocities
from src.utils import load_config


def make_tracks(fps=25, seconds=12):
    rows = []
    for t in range(fps * seconds):
        for k in range(5):                                   # crowd: ids 1-5 walk right
            x = 50 + k * 30 + 1.0 * t
            rows.append([t, k + 1, x, 100, x + 20, 160, .9])
        x = 500 - 1.0 * t                                    # id 6 walks LEFT through them
        rows.append([t, 6, x, 110, x + 20, 170, .9])
        x = 60 + 5.0 * t                                     # id 7 runs right
        rows.append([t, 7, x, 120, x + 20, 180, .9])
        rows.append([t, 8, 300, 250, 320, 310, .9])          # id 8 stands still
    return np.array(rows, np.float32)


def test_rules():
    cfg = load_config("configs/behavior.yaml")
    tr = make_tracks()
    vel, moving = track_velocities(tr, 8, 5, 0.4)
    R, C = cfg["optical_flow"]["grid"]
    flags = detect_events(cfg, tr, vel, moving, np.zeros((R, C, 2), np.float32), np.zeros((R, C), np.float32), 25.0)
    who = lambda bit: set(tr[(flags & bit) > 0, 1].astype(int))
    assert 6 in who(COUNTER) and 7 in who(FAST) and 8 in who(LOITER)
    assert not ({1, 2, 3, 4, 5} & (who(COUNTER) | who(FAST)))


def test_tracker_keeps_ids():
    tr, seen = IoUTracker(), []
    for t in range(10):
        boxes = np.array([[10 + 3 * t, 10, 40 + 3 * t, 80], [200 - 2 * t, 50, 230 - 2 * t, 120]], np.float32)
        seen.append(tuple(tr.update(boxes, np.array([.9, .9]))))
    assert len(set(seen)) == 1 and -1 not in seen[0]


def test_cache_kept_until_settings_change(tmp_path):
    from src.behavior import cache
    cfg = {"paths": {"features": str(tmp_path)}}
    d = tmp_path / "tracking" / "x"
    d.mkdir(parents=True)
    (d / "v1.npz").write_text("done")                      # made by an older run (no settings file yet)
    cache(cfg, "tracking", "x", {"a": 1})
    assert (d / "v1.npz").exists()                           # kept, settings adopted
    cache(cfg, "tracking", "x", {"a": 1})
    assert (d / "v1.npz").exists()                           # same settings: kept
    cache(cfg, "tracking", "x", {"a": 2})
    assert not (d / "v1.npz").exists()                       # settings changed: recomputed


def loiter_ids(rows, cfg, camera=None, fps=25):
    from src.behavior import loitering
    tr = np.array(rows, np.float32)
    return set(tr[loitering(tr, fps, cfg["loitering"], camera), 1].astype(int))


def people(fps=25, seconds=14):
    """Body height 60 px. 1 stands still; 2 paces back and forth over 3 body heights (the old rule
    missed it); 3 walks straight across; 4 walks out, stops and wanders far (5 body heights)."""
    rows = []
    for t in range(fps * seconds):
        rows.append([t, 1, 300, 250, 320, 310, .9])
        x = 100 + 90 * np.sin(2 * np.pi * t / (4 * fps))                 # +-1.5 body heights, 4 s period
        rows.append([t, 2, x, 100, x + 20, 160, .9])
        x = 20 + 1.5 * t                                                   # 0.6 body heights / s
        rows.append([t, 3, x, 180, x + 20, 240, .9])
        x = 400 + 300 * np.sin(2 * np.pi * t / (14 * fps))                # 5 body heights out and back
        rows.append([t, 4, x, 20, x + 20, 80, .9])
    return rows


def test_loitering_standing_and_pacing():
    cfg = load_config("configs/behavior.yaml")
    assert loiter_ids(people(), cfg) == {1, 2}                             # not 3 (straight), not 4 (too far)
    cfg["loitering"]["wander_radius_boxes"] = 0                            # old rule: standing only
    assert loiter_ids(people(), cfg) == {1}


def test_loitering_zones():
    cfg = load_config("configs/behavior.yaml")
    zone = [[[380, 0], [720, 0], [720, 120], [380, 120]]]                 # where person 4 wanders
    cfg["loitering"]["zones"] = {"07": zone}
    assert 4 in loiter_ids(people(), cfg, camera="07") and 4 not in loiter_ids(people(), cfg, camera="01")
    cfg["loitering"]["exclude"] = {"07": [[[280, 230], [340, 230], [340, 330], [280, 330]]]}   # a bench
    assert 1 not in loiter_ids(people(), cfg, camera="07")


def test_straightness():
    from src.behavior import straightness
    line = np.stack([np.arange(50.0), np.zeros(50)], 1)
    back_forth = np.stack([np.r_[np.arange(25.0), np.arange(25.0)[::-1]], np.zeros(50)], 1)
    assert straightness(line, 5)[0] > 0.99 and straightness(back_forth, 5)[0] < 0.1
