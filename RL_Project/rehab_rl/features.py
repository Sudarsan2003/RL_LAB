"""Movement-feature extraction from cleaned KIMORE skeletons.

For every usable subject x exercise recording, an exercise-specific 1-D movement
signal is built from the joint positions (e.g. wrist elevation for arm lifting,
trunk tilt angle for lateral tilt). Repetitions are segmented from that signal and
five features are computed:

    rom          range of motion of the primary signal (p95 - p5)
    speed        mean absolute velocity of the primary signal, per second
    smoothness   mean log dimensionless jerk (LDLJ) per repetition (higher = smoother)
    consistency  1 - mean coefficient of variation of repetition amplitude and duration
    symmetry     min/max ratio of left vs right (or positive vs negative) excursion

Raw features carry exercise-specific units, so each is also converted to a
percentile within its exercise using the TRAIN split only (``*_pct`` columns).
Those percentiles are what the RL environment uses.

Run:  .venv/bin/python -m rehab_rl.features
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from scipy.signal import find_peaks, savgol_filter
from scipy.stats import spearmanr

from . import FEATURES_CSV, PROCESSED

J = {name: i for i, name in enumerate([
    "SpineBase", "SpineMid", "Neck", "Head",
    "ShoulderLeft", "ElbowLeft", "WristLeft", "HandLeft",
    "ShoulderRight", "ElbowRight", "WristRight", "HandRight",
    "HipLeft", "KneeLeft", "AnkleLeft", "FootLeft",
    "HipRight", "KneeRight", "AnkleRight", "FootRight",
    "SpineShoulder", "TipLeft", "ThumbLeft", "TipRight", "ThumbRight",
])}
FS = 30.0  # resampling rate, Hz
FEATURES = ["rom", "speed", "smoothness", "consistency", "symmetry"]
EXERCISE_NAMES = {
    "Es1": "Arm lifting",
    "Es2": "Lateral trunk tilt",
    "Es3": "Trunk rotation",
    "Es4": "Pelvis rotation",
    "Es5": "Squatting",
}


def _resample(t: np.ndarray, x: np.ndarray) -> np.ndarray:
    """Linear resampling of (frames, ...) onto a uniform FS grid (frames may have gaps)."""
    grid = np.arange(t[0], t[-1], 1.0 / FS)
    flat = x.reshape(len(t), -1)
    out = np.stack([np.interp(grid, t, flat[:, k]) for k in range(flat.shape[1])], axis=1)
    return out.reshape((len(grid),) + x.shape[1:])


def _angle(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    return np.degrees(np.arctan2(a, b))


def primary_signals(ex: str, p: np.ndarray, pn: np.ndarray):
    """Return (signal, left_excursion, right_excursion) for an exercise.

    p  : raw positions (metres), pn : SpineBase-centred, torso-scaled positions.
    left/right excursions are used for the symmetry feature.
    """
    if ex == "Es1":  # arm lifting: wrist height above shoulder line
        ref = pn[:, J["SpineShoulder"], 1]
        left = pn[:, J["WristLeft"], 1] - ref
        right = pn[:, J["WristRight"], 1] - ref
        sig = 0.5 * (left + right)
        return sig, np.ptp(np.percentile(left, [5, 95])), np.ptp(np.percentile(right, [5, 95]))
    if ex in ("Es2", "Es3", "Es4"):
        if ex == "Es2":  # lateral tilt: frontal-plane trunk angle
            v = pn[:, J["SpineShoulder"]] - pn[:, J["SpineBase"]]
            sig = _angle(v[:, 0], v[:, 1])
        else:  # transverse-plane rotation of shoulder line (Es3) or hip line (Es4)
            a, b = ("ShoulderLeft", "ShoulderRight") if ex == "Es3" else ("HipLeft", "HipRight")
            v = pn[:, J[b]] - pn[:, J[a]]
            # Unwrap: the shoulder/hip line points along -x in camera coordinates,
            # so the raw angle sits near +/-180 degrees and would otherwise wrap.
            sig = np.degrees(np.unwrap(np.arctan2(v[:, 2], v[:, 0])))
        centred = sig - np.median(sig)
        return sig, abs(np.percentile(centred, 5)), abs(np.percentile(centred, 95))
    if ex == "Es5":  # squat: pelvis height above ankles (raw metres)
        ankles = 0.5 * (p[:, J["AnkleLeft"], 1] + p[:, J["AnkleRight"], 1])
        sig = p[:, J["SpineBase"], 1] - ankles

        def knee_angle(h, k, a):
            u, w = p[:, J[h]] - p[:, J[k]], p[:, J[a]] - p[:, J[k]]
            cos = (u * w).sum(1) / (np.linalg.norm(u, axis=1) * np.linalg.norm(w, axis=1) + 1e-9)
            return np.degrees(np.arccos(np.clip(cos, -1, 1)))

        kl = knee_angle("HipLeft", "KneeLeft", "AnkleLeft")
        kr = knee_angle("HipRight", "KneeRight", "AnkleRight")
        return sig, np.ptp(np.percentile(kl, [5, 95])), np.ptp(np.percentile(kr, [5, 95]))
    raise ValueError(ex)


def ldlj(segment: np.ndarray) -> float:
    """Log dimensionless jerk of a 1-D position segment (Balasubramanian et al.)."""
    dt = 1.0 / FS
    v = np.gradient(segment, dt)
    j = np.gradient(np.gradient(v, dt), dt)
    dur = len(segment) * dt
    vpeak = np.max(np.abs(v)) + 1e-9
    dlj = (dur ** 3 / vpeak ** 2) * np.sum(j ** 2) * dt
    return -np.log(dlj + 1e-12)


def recording_features(ex: str, npz_path) -> dict:
    d = np.load(npz_path, allow_pickle=True)
    t = d["time_s"]
    p = _resample(t, d["positions"])
    pn = _resample(t, d["positions_norm"])
    raw, left, right = primary_signals(ex, p, pn)
    win = min(15, len(raw) // 2 * 2 - 1)
    sig = savgol_filter(raw, win, 3) if win >= 5 else raw

    lo, hi = np.percentile(sig, [5, 95])
    rom = hi - lo
    vel = np.gradient(sig, 1.0 / FS)
    speed = float(np.mean(np.abs(vel)))

    # Repetitions: excursions away from the resting baseline. Peaks are taken on the
    # side of the signal furthest from its median, so the method works for signals
    # whose active phase is either up (arm lift) or down (squat).
    centred = sig - np.median(sig)
    side = 1.0 if abs(np.percentile(centred, 95)) >= abs(np.percentile(centred, 5)) else -1.0
    s = side * centred
    peaks, _ = find_peaks(s, prominence=0.35 * max(rom, 1e-9), distance=int(0.8 * FS))
    troughs, _ = find_peaks(-s, prominence=0.2 * max(rom, 1e-9), distance=int(0.5 * FS))
    bounds = np.r_[0, troughs, len(s) - 1]
    reps = []
    for pk in peaks:
        a = bounds[bounds < pk].max()
        b = bounds[bounds > pk].min()
        if b - a >= 0.5 * FS:
            seg = sig[a:b + 1]
            reps.append((np.ptp(seg), (b - a) / FS, ldlj(seg), np.max(np.abs(vel[a:b + 1]))))
    amp_decline = speed_decline = np.nan
    if len(reps) >= 3:
        # Within-recording fatigue proxy: how fast repetition amplitude and peak speed
        # fall across successive repetitions (fraction of the mean lost per repetition).
        amp_, _, _, pv = map(np.array, zip(*reps))
        k = np.arange(len(reps))
        amp_decline = -np.polyfit(k, amp_ / amp_.mean(), 1)[0]
        speed_decline = -np.polyfit(k, pv / pv.mean(), 1)[0]
    if len(reps) >= 2:
        amp, dur, jerk, _ = map(np.array, zip(*reps))
        cv = 0.5 * (amp.std() / (amp.mean() + 1e-9) + dur.std() / (dur.mean() + 1e-9))
        consistency = 1.0 - cv
        smoothness = float(np.mean(jerk))
    else:  # too few clear repetitions: treat whole recording as one movement
        consistency = np.nan
        smoothness = ldlj(sig)

    symmetry = min(left, right) / (max(left, right) + 1e-9)
    return dict(rom=rom, speed=speed, smoothness=smoothness, consistency=consistency,
                symmetry=symmetry, n_reps=len(reps), duration_s=len(sig) / FS,
                amp_decline=amp_decline, speed_decline=speed_decline,
                fatigue_index=np.nanmean([amp_decline, speed_decline]) if len(reps) >= 3 else np.nan)


def to_percentiles(df: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Per-exercise percentile of each feature against the TRAIN split (no leakage).

    Percentiles are *oriented*: if a raw feature is negatively rank-correlated with
    the clinical score (TS_norm) on the TRAIN split for that exercise (rho < -0.1), the
    percentile is flipped, so that a higher ``*_pct`` always means "more like
    higher-scoring subjects". The orientation table is returned for reporting.
    """
    df = df.copy()
    orient = []
    for f in FEATURES:
        df[f + "_pct"] = np.nan
        for ex, g in df.groupby("exercise"):
            tr = g[(g.split == "train") & g[f].notna()]
            rho = spearmanr(tr[f], tr.TS_norm).statistic
            flip = bool(rho < -0.1)  # only flip clear, non-trivial negative associations
            orient.append(dict(exercise=ex, feature=f, train_spearman=rho, flipped=flip))
            ref = np.sort(tr[f].to_numpy())
            vals = g[f].to_numpy()
            pct = np.searchsorted(ref, vals, side="right") / max(len(ref), 1)
            if flip:
                pct = 1.0 - pct
            pct = np.where(np.isnan(vals), np.nan, pct)
            df.loc[g.index, f + "_pct"] = pct
        # Missing values (e.g. consistency with < 2 repetitions) get the worst
        # value: failing to produce repeatable repetitions is itself low consistency.
        df[f + "_pct"] = df[f + "_pct"].fillna(0.0).clip(0, 1)
    return df, pd.DataFrame(orient)


def extract_all() -> pd.DataFrame:
    man = pd.read_csv(PROCESSED / "manifest.csv")
    man = man[man.usable == True].reset_index(drop=True)  # noqa: E712
    rows = []
    for _, r in man.iterrows():
        feats = recording_features(r.exercise, PROCESSED / r.skeleton_file)
        rows.append(dict(subject=r.subject, category=r.category, exercise=r.exercise,
                         split=r.split, TS_norm=r.TS_norm, body_jumps=r.body_jumps, **feats))
    df, orient = to_percentiles(pd.DataFrame(rows))
    df["healthy"] = df.category.isin(["Expert", "NotExpert"]).astype(int)
    orient.to_csv(PROCESSED / "feature_orientation.csv", index=False)
    return df


if __name__ == "__main__":
    out = extract_all()
    out.to_csv(FEATURES_CSV, index=False)
    print(f"wrote {FEATURES_CSV} ({len(out)} recordings)")
    print(out.groupby("exercise")[["n_reps", "rom", "speed", "smoothness", "consistency", "symmetry"]].median())
