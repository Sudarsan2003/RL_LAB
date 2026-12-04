"""Feature extraction on synthetic signals with known answers, and the real feature table."""
import numpy as np
import pandas as pd
import pytest

from rehab_rl import FEATURES_CSV
from rehab_rl.features import FEATURES, FS, J, ldlj, recording_features, to_percentiles


def synthetic_arm_lift(tmp_path, amps, period=3.0, noise=0.0, seed=0):
    """Es1-like recording: both wrists rise and fall `len(amps)` times."""
    rng = np.random.default_rng(seed)
    n = int(len(amps) * period * FS) + int(2 * FS)
    t = np.arange(n) / FS
    lift = np.zeros(n)
    for k, a in enumerate(amps):
        s = 1.0 + k * period
        m = (t >= s) & (t < s + period)
        lift[m] = a * np.sin(np.pi * (t[m] - s) / period) ** 2
    lift += rng.normal(0, noise, n)
    pos = np.zeros((n, 25, 3))
    pos[:, J["SpineShoulder"], 1] = 0.5
    for w in ("WristLeft", "WristRight"):
        pos[:, J[w], 1] = -0.2 + lift
    f = tmp_path / "rec.npz"
    np.savez(f, time_s=t, positions=pos, positions_norm=pos)
    return f


def test_ldlj_prefers_smooth_movement():
    t = np.linspace(0, 1, int(FS))
    smooth = 10 * t ** 3 - 15 * t ** 4 + 6 * t ** 5           # minimum-jerk profile
    jerky = smooth + 0.02 * np.sin(2 * np.pi * 8 * t)
    assert ldlj(smooth) > ldlj(jerky)


def test_repetitions_rom_and_consistency(tmp_path):
    f = synthetic_arm_lift(tmp_path, [0.8] * 5)
    r = recording_features("Es1", f)
    assert r["n_reps"] == 5
    assert r["rom"] == pytest.approx(0.8, rel=0.1)
    # Not exactly 1: the first and last repetitions are bounded by the recording edges, so they
    # include some resting time and their durations differ slightly from the middle ones.
    assert r["consistency"] > 0.9
    assert r["symmetry"] == pytest.approx(1.0, abs=1e-6)


def test_inconsistent_repetitions_score_lower(tmp_path):
    same = recording_features("Es1", synthetic_arm_lift(tmp_path, [0.8] * 5))
    varied = recording_features("Es1", synthetic_arm_lift(tmp_path, [0.8, 0.4, 0.9, 0.45, 0.85]))
    assert varied["consistency"] < same["consistency"]


def test_fatigue_index_detects_declining_amplitude(tmp_path):
    decline = recording_features("Es1", synthetic_arm_lift(tmp_path, [0.9, 0.8, 0.7, 0.6, 0.5]))
    steady = recording_features("Es1", synthetic_arm_lift(tmp_path, [0.7] * 5))
    assert decline["amp_decline"] > 0.05
    assert abs(steady["amp_decline"]) < 0.01


def test_percentiles_use_train_split_only():
    df = pd.DataFrame({"exercise": ["Es1"] * 6, "split": ["train"] * 4 + ["test"] * 2,
                       "TS_norm": [0.2, 0.4, 0.6, 0.8, 0.5, 0.5], **{f: [1, 2, 3, 4, 2.5, 99] for f in FEATURES}})
    a, _ = to_percentiles(df)
    df2 = df.copy()
    for f in FEATURES:
        df2.loc[5, f] = -99                           # changing a TEST value...
    b, _ = to_percentiles(df2)
    pd.testing.assert_series_equal(a.loc[:4, "rom_pct"], b.loc[:4, "rom_pct"])  # ...never moves anything else
    assert a.rom_pct.between(0, 1).all()


def test_real_feature_table_is_complete_and_leak_free():
    df = pd.read_csv(FEATURES_CSV)
    assert len(df) == 380 and df.subject.nunique() == 77
    assert df[[f + "_pct" for f in FEATURES]].notna().all().all()
    per_subject = df.groupby("subject").split.nunique()
    assert (per_subject == 1).all()                   # no subject in two splits
