"""Clean skeleton recordings, select one take per exercise, and write the final manifest and split."""
import numpy as np
import pandas as pd

from config import (BODY_JUMP_METRES, JOINTS, LONG_GAP_SECONDS, MANIFEST_DIR, MIN_STABLE_FRAMES, N_JOINTS,
                    OFF_BODY_METRES, PROCESSED_DIR, RAW_DIR, SKELETON_DIR, SPLIT_FRACTIONS, SPLIT_SEED,
                    TICKS_PER_SECOND, VALUES_PER_JOINT)

ROW_WIDTH = N_JOINTS * VALUES_PER_JOINT
SPINE_BASE, SPINE_SHOULDER = JOINTS.index("SpineBase"), JOINTS.index("SpineShoulder")


def read_lines(path, width):
    """Parse one CSV into a list with one (bodies, width) array per non-blank line.

    Blank lines mean nothing was tracked. A line holding several rows is one frame in which the
    sensor tracked several bodies: its timestamps are identical and the skeletons are metres apart.
    """
    lines, blank = [], 0
    with open(path, errors="replace") as handle:
        for line in handle:
            tokens = [t for t in line.strip().split(",") if t.strip()]
            if not tokens:
                blank += 1
                continue
            if len(tokens) % width:
                raise ValueError(f"{path}: line has {len(tokens)} values, expected multiples of {width}")
            lines.append(np.asarray(tokens, dtype=float).reshape(-1, width))
    return lines, blank


def follow_subject(lines):
    """Pick one body per frame by staying nearest to the SpineBase chosen in the previous frame."""
    picks, reference = [], lines[0][0, :3]
    for bodies in lines:
        pick = int(np.argmin(np.linalg.norm(bodies[:, :3] - reference, axis=1)))
        picks.append(pick)
        reference = bodies[pick, :3]
    return np.array(picks)


def segments(points):
    """Split frames into runs with no SpineBase jump, as (start, stop) pairs."""
    jumps = np.flatnonzero(np.linalg.norm(np.diff(points, axis=0), axis=1) > BODY_JUMP_METRES) + 1
    edges = np.r_[0, jumps, len(points)]
    return list(zip(edges[:-1], edges[1:]))


def main_body_mask(positions):
    """Keep frames near the longest stable run, then trim short unstable runs at both ends.

    Only floor-plane distance (x, z) is used, so squats and other vertical movement are never removed.
    """
    base = positions[:, SPINE_BASE]
    start, stop = max(segments(base), key=lambda s: s[1] - s[0])
    centre = np.median(base[start:stop][:, [0, 2]], axis=0)
    near = np.flatnonzero(np.linalg.norm(base[:, [0, 2]] - centre, axis=1) <= OFF_BODY_METRES)
    stable = [s for s in segments(base[near]) if s[1] - s[0] >= MIN_STABLE_FRAMES]
    mask = np.zeros(len(positions), dtype=bool)
    mask[near[stable[0][0]:stable[-1][1]] if stable else near] = True
    return mask


def normalise(positions, tracking):
    """Centre on SpineBase and scale by the median SpineBase-SpineShoulder distance (torso length)."""
    centred = positions - positions[:, [SPINE_BASE], :]
    good = (tracking[:, SPINE_BASE] == 2) & (tracking[:, SPINE_SHOULDER] == 2)
    lengths = np.linalg.norm(centred[:, SPINE_SHOULDER], axis=1)
    torso = np.median(lengths[good] if good.any() else lengths)
    return centred / torso, float(torso)


def load_take(row):
    """Return cleaned arrays and quality stats, or (None, reason) if the take cannot be used."""
    if not row.position_file:
        return None, "no_position_file"
    if not row.timestamp_file:
        return None, "no_timestamp_file"
    pos_lines, blank = read_lines(RAW_DIR / row.position_file, ROW_WIDTH)
    tick_lines, _ = read_lines(RAW_DIR / row.timestamp_file, 1)
    if [len(b) for b in pos_lines] != [len(t) for t in tick_lines]:
        return None, f"position_timestamp_mismatch_{len(pos_lines)}_{len(tick_lines)}"
    if len(pos_lines) < 2:
        return None, "too_few_frames"

    ticks = np.array([t[0, 0] for t in tick_lines])
    picks = follow_subject(pos_lines)
    block = np.stack([bodies[pick] for bodies, pick in zip(pos_lines, picks)]).reshape(-1, N_JOINTS, VALUES_PER_JOINT)
    positions, tracking = block[:, :, :3], block[:, :, 3].astype(np.uint8)
    valid = np.isfinite(positions).all(axis=(1, 2)) & (np.abs(positions).sum(axis=(1, 2)) > 0)
    keep = valid & np.r_[True, np.diff(ticks) > 0]
    n_invalid = int((~keep).sum())
    keep[np.flatnonzero(keep)[~main_body_mask(positions[keep])]] = False
    positions, tracking, ticks_kept = positions[keep], tracking[keep], ticks[keep]
    if len(ticks_kept) < 2:
        return None, "too_few_frames"

    time_s = (ticks_kept - ticks_kept[0]) / TICKS_PER_SECOND
    gaps = np.diff(time_s)
    steps = np.linalg.norm(np.diff(positions[:, SPINE_BASE], axis=0), axis=1)
    stats = {
        "lines_blank": blank, "frames_multi_body": sum(len(b) > 1 for b in pos_lines),
        "frames_invalid_dropped": n_invalid, "frames_off_body_dropped": int((~keep).sum()) - n_invalid,
        "body_jumps": int((steps > BODY_JUMP_METRES).sum()),
        "frames": len(time_s), "duration_s": round(float(time_s[-1]), 3),
        "median_frame_s": round(float(np.median(gaps)), 4), "max_gap_s": round(float(gaps.max()), 3),
        "long_gaps": int((gaps > LONG_GAP_SECONDS).sum()),
        "pct_blank": round(100 * blank / (blank + len(pos_lines)), 1),
        "pct_joints_tracked": round(100 * float((tracking == 2).mean()), 1),
    }
    return {"positions": positions, "tracking": tracking, "time_s": time_s, "keep": keep, "picks": picks,
            "bodies": [len(b) for b in pos_lines]}, stats


def load_orientation(row, result):
    if not row.orientation_file:
        return None, "no_orientation_file"
    lines, _ = read_lines(RAW_DIR / row.orientation_file, ROW_WIDTH)
    if [len(b) for b in lines] != result["bodies"]:
        return None, "orientation_frames_do_not_match_position"
    ori = np.stack([bodies[pick] for bodies, pick in zip(lines, result["picks"])])
    return ori[result["keep"]].reshape(-1, N_JOINTS, VALUES_PER_JOINT), ""


def make_split(subjects):
    """Stratified subject-level split, so no subject appears in two sets."""
    rng = np.random.default_rng(SPLIT_SEED)
    rows = []
    for category, group in subjects.groupby("category"):
        names = group.subject.sort_values().to_numpy()
        rng.shuffle(names)
        n_test = max(1, round(len(names) * SPLIT_FRACTIONS["test"]))
        n_val = max(1, round(len(names) * SPLIT_FRACTIONS["val"]))
        labels = ["test"] * n_test + ["val"] * n_val + ["train"] * (len(names) - n_test - n_val)
        rows += [{"subject": s, "category": category, "split": l} for s, l in zip(names, labels)]
    return pd.DataFrame(rows).sort_values(["category", "subject"])


def main():
    SKELETON_DIR.mkdir(parents=True, exist_ok=True)
    index = pd.read_csv(MANIFEST_DIR / "takes_index.csv", keep_default_na=False)
    scores = pd.read_csv(MANIFEST_DIR / "clinical_scores.csv")

    # Every take is measured, then the one with most tracked joint-frames is selected per exercise.
    measured, loaded = [], {}
    for row in index.itertuples(index=False):
        result, info = load_take(row)
        record = {**row._asdict()}
        if result is None:
            record.update(take_status=info, frames=0, tracked_joint_frames=0)
        else:
            record.update(take_status="ok", tracked_joint_frames=int((result["tracking"] == 2).sum()), **info)
            loaded[(row.subject, row.exercise, row.take)] = result
        measured.append(record)
    takes = pd.DataFrame(measured)
    ok = takes[takes.take_status == "ok"].sort_values(["tracked_joint_frames", "take"], ascending=False)
    chosen = set(ok.groupby(["subject", "exercise"]).head(1).index)
    takes["selected"] = takes.index.isin(chosen)
    takes.to_csv(MANIFEST_DIR / "all_takes.csv", index=False)

    # One manifest row per subject x exercise, including exclusions and their reasons.
    selected = takes[takes.selected].set_index(["subject", "exercise"])
    scored = scores.set_index(["subject", "exercise"])
    rows = []
    for (subject, exercise), label in scored.iterrows():
        record = {"subject": subject, "category": label.category, "exercise": exercise,
                  "TS": label.TS, "PO": label.PO, "CF": label.CF, "TS_norm": label.TS_norm}
        has_score = pd.notna(label.TS)
        if (subject, exercise) in selected.index:
            take = selected.loc[(subject, exercise)]
            result = loaded[(subject, exercise, take["take"])]
            orientations, note = load_orientation(take, result)
            normed, torso = normalise(result["positions"], result["tracking"])
            out = SKELETON_DIR / label.category / subject / f"{exercise}.npz"
            out.parent.mkdir(parents=True, exist_ok=True)
            arrays = dict(positions=result["positions"].astype(np.float32),
                          positions_norm=normed.astype(np.float32), tracking=result["tracking"],
                          time_s=result["time_s"], torso_m=torso, joints=np.array(JOINTS))
            if orientations is not None:
                arrays["orientations"] = orientations.astype(np.float32)
            np.savez_compressed(out, **arrays)
            record.update(
                take=take["take"], n_takes=int(((takes.subject == subject) & (takes.exercise == exercise)).sum()),
                skeleton_file=out.relative_to(PROCESSED_DIR).as_posix(), orientation_note=note,
                depth_file=take.depth_file, rgb_file=take.rgb_file,
                **{k: take[k] for k in ("frames", "duration_s", "median_frame_s", "max_gap_s", "long_gaps",
                                        "pct_blank", "pct_joints_tracked", "frames_multi_body",
                                        "frames_invalid_dropped", "frames_off_body_dropped", "body_jumps")})
            reasons = [] if has_score else ["no_clinical_score"]
        else:
            reasons = ["no_position_data"] + ([] if has_score else ["no_clinical_score"])
        record["usable"] = not reasons
        record["exclusion_reason"] = ";".join(reasons)
        rows.append(record)
    manifest = pd.DataFrame(rows).sort_values(["category", "subject", "exercise"])

    usable_subjects = manifest[manifest.usable][["subject", "category"]].drop_duplicates()
    split = make_split(usable_subjects)
    manifest = manifest.merge(split[["subject", "split"]], on="subject", how="left")
    manifest.to_csv(PROCESSED_DIR / "manifest.csv", index=False)
    split.to_csv(PROCESSED_DIR / "subject_split.csv", index=False)
    print(f"Manifest: {int(manifest.usable.sum())} usable of {len(manifest)}; "
          f"{usable_subjects.shape[0]} subjects; {takes.selected.sum()} skeleton files written")


if __name__ == "__main__":
    main()
