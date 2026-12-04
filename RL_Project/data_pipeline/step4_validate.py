"""Check the processed dataset against its stated properties and write a short report."""
import numpy as np
import pandas as pd

from config import EXERCISES, MANIFEST_DIR, N_JOINTS, PROCESSED_DIR, SCORE_MAX


def main():
    manifest = pd.read_csv(PROCESSED_DIR / "manifest.csv", keep_default_na=True)
    split = pd.read_csv(PROCESSED_DIR / "subject_split.csv")
    usable = manifest[manifest.usable]
    failures = []

    def check(name, passed, detail=""):
        print(f"{'PASS' if passed else 'FAIL'}  {name}{f' ({detail})' if detail else ''}")
        if not passed:
            failures.append(name)

    check("78 subjects", manifest.subject.nunique() == 78, str(manifest.subject.nunique()))
    counts = manifest.drop_duplicates("subject").category.value_counts().to_dict()
    check("group sizes", counts == {"NotExpert": 27, "Expert": 17, "Parkinson": 16, "Stroke": 10, "BackPain": 8},
          str(counts))
    check("one row per subject and exercise", not manifest.duplicated(["subject", "exercise"]).any()
          and len(manifest) == 78 * len(EXERCISES))
    check("only Es1-Es5", set(manifest.exercise) == set(EXERCISES))
    for key, top in SCORE_MAX.items():
        check(f"{key} within 0-{top}", usable[key].between(0, top).all())
    check("subjects in one split only", not split.subject.duplicated().any())
    check("every usable row has a split", usable.split.notna().all())

    bad, nonfinite, non_monotonic, size_mismatch = [], 0, 0, 0
    for row in usable.itertuples():
        with np.load(PROCESSED_DIR / row.skeleton_file) as data:
            pos, norm, track, time_s = data["positions"], data["positions_norm"], data["tracking"], data["time_s"]
            if pos.shape != (row.frames, N_JOINTS, 3) or track.shape != (row.frames, N_JOINTS) or len(time_s) != row.frames:
                size_mismatch += 1
                bad.append(row.skeleton_file)
            nonfinite += int(not (np.isfinite(pos).all() and np.isfinite(norm).all()))
            non_monotonic += int((np.diff(time_s) <= 0).any())
    check("array shapes match manifest", size_mismatch == 0, ", ".join(bad[:5]))
    check("no NaN or infinite values", nonfinite == 0)
    check("timestamps strictly increase", non_monotonic == 0)

    excluded = manifest[~manifest.usable][["subject", "exercise", "exclusion_reason"]]
    issues = pd.read_csv(MANIFEST_DIR / "label_issues.csv")
    flagged = usable[usable.long_gaps > 0]
    lines = [
        "# KIMORE cleaning report", "",
        f"- Usable subject-exercise pairs: **{len(usable)} of {len(manifest)}**, from {usable.subject.nunique()} subjects",
        f"- Frames with a second tracked body resolved: {int(usable.frames_multi_body.sum())} in {int((usable.frames_multi_body > 0).sum())} recordings",
        f"- Off-body and unstable frames dropped: {int(usable.frames_off_body_dropped.sum())} in {int((usable.frames_off_body_dropped > 0).sum())} recordings",
        f"- Recordings still containing tracking jumps: {int((usable.body_jumps > 0).sum())}",
        f"- Exercises with more than one distinct take: {int((usable.n_takes > 1).sum())}",
        f"- Usable recordings with depth video: {int(usable.depth_file.notna().sum())}; with RGB video: {int(usable.rgb_file.notna().sum())}",
        f"- Median blank lines per recording: {usable.pct_blank.median():.1f}%; median joints fully tracked: {usable.pct_joints_tracked.median():.1f}%",
        f"- Split: {split.split.value_counts().to_dict()}", "",
        "## Excluded", "", "\n".join(
            f"- {r.subject} {r.exercise}: {r.exclusion_reason}" for r in excluded.itertuples()), "",
        "## Recordings with gaps over 0.5 s", "", "\n".join(
            f"- {r.subject} {r.exercise}: {r.long_gaps} gap(s), longest {r.max_gap_s} s" for r in flagged.itertuples()) or "None", "",
        "## Label issues handled", "", "\n".join(f"- {r.subject}: {r.issue}" for r in issues.itertuples()) or "None",
    ]
    (PROCESSED_DIR / "cleaning_report.md").write_text("\n".join(lines) + "\n")
    print("\n".join(lines[2:8]))
    if failures:
        raise SystemExit(f"Validation failed: {failures}")


if __name__ == "__main__":
    main()
