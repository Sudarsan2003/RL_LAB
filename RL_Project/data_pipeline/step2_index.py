"""Index the raw files and consolidate clinical scores and demographics by subject."""
import hashlib
import re
import warnings

import pandas as pd

from config import CATEGORIES, EXERCISES, MANIFEST_DIR, RAW_DIR, SCORE_MAX

warnings.filterwarnings("ignore", category=UserWarning, module="openpyxl")
FILE_RE = re.compile(r"^(JointPosition|JointOrientation|TimeStamp|depth|rgb)(\d{6}_\d{6})(\(\d+\))?\.\w+$")
MODALITIES = {"JointPosition": "position", "JointOrientation": "orientation",
              "TimeStamp": "timestamp", "depth": "depth", "rgb": "rgb"}


def md5(path):
    digest = hashlib.md5()
    with open(path, "rb") as handle:
        while chunk := handle.read(1 << 20):
            digest.update(chunk)
    return digest.hexdigest()


def subject_dirs():
    for rel, category in CATEGORIES.items():
        for subject_dir in sorted((RAW_DIR / rel).glob("*_ID*")):
            yield category, subject_dir


def relative(path):
    return path.relative_to(RAW_DIR).as_posix()


def index_exercise(category, subject, exercise, ex_dir, duplicates):
    """Return one row per distinct take. Identical '(1)' copies are logged and dropped."""
    takes = {}
    for path in sorted((ex_dir / "Raw").glob("*")):
        match = FILE_RE.match(path.name)
        if not match:
            continue
        kind, stamp, copy = match.groups()
        modality = MODALITIES[kind]
        take = takes.setdefault(stamp, {})
        if modality in take or copy:
            keeper = take.get(modality)
            if keeper is None:
                take[modality] = path
                continue
            if keeper.suffix == ".csv" and md5(keeper) != md5(path):
                raise ValueError(f"Copies differ: {keeper} vs {path}")
            first, second = sorted([keeper, path], key=lambda p: "(" in p.name)
            take[modality] = first
            duplicates.append({"kept": relative(first), "dropped": relative(second)})
        else:
            take[modality] = path
    # A sidecar saved under a different stamp is paired only when there is no ambiguity.
    for modality in ("orientation", "timestamp"):
        loose = [s for s, t in takes.items() if set(t) == {modality}]
        needy = [s for s, t in takes.items() if "position" in t and modality not in t]
        if len(loose) == 1 and len(needy) == 1:
            takes[needy[0]][modality] = takes.pop(loose[0])[modality]

    rows = []
    for stamp, take in sorted(takes.items()):
        rows.append({
            "category": category, "subject": subject, "exercise": exercise, "take": stamp,
            **{f"{m}_file": relative(take[m]) if m in take else "" for m in MODALITIES.values()},
        })
    return rows


def read_label_copies(subject_dir, prefix):
    """Read only this subject's own files; other subjects' strays and '(1)' copies are ignored."""
    subject = subject_dir.name
    return [(path, pd.read_excel(path))
            for path in sorted(subject_dir.glob(f"Es*/Label/{prefix}_{subject}.xlsx"))]


def build_scores(category, subject_dir, issues):
    subject = subject_dir.name
    copies = read_label_copies(subject_dir, "ClinicalAssessment")
    if not copies:
        issues.append({"subject": subject, "issue": "no ClinicalAssessment file"})
        return []
    frames = [frame.drop(columns=frame.columns[0]) for _, frame in copies]
    if any(not frames[0].equals(other) for other in frames[1:]):
        issues.append({"subject": subject, "issue": "ClinicalAssessment copies disagree; used first"})
    for path, frame in copies:
        inner = str(frame.iloc[0, 0]).strip()
        if inner != subject:
            issues.append({"subject": subject, "issue": f"{relative(path)} says ID {inner}; used folder ID"})
    row = frames[0].iloc[0]
    rows = []
    for i, exercise in enumerate(EXERCISES, start=1):
        score = {key: pd.to_numeric(row.get(f"clinical {key} Ex#{i}"), errors="coerce") for key in SCORE_MAX}
        rows.append({"category": category, "subject": subject, "exercise": exercise, **score,
                     "TS_norm": score["TS"] / SCORE_MAX["TS"]})
    return rows


def build_demographics(category, subject_dir, issues):
    subject = subject_dir.name
    copies = read_label_copies(subject_dir, "SuppInfo")
    if not copies:
        issues.append({"subject": subject, "issue": "no SuppInfo file"})
        return {"category": category, "subject": subject, "age": None, "gender": None}
    values = []
    for path, frame in copies:
        frame = frame.rename(columns=lambda c: str(c).strip())
        record = frame.iloc[0]
        values.append((record.get("Age"), record.get("Gender")))
        group = str(record.get("Group")).strip()
        if group != subject.split("_")[0]:
            issues.append({"subject": subject, "issue": f"{relative(path)} has group {group}; used folder"})
    if len(set(values)) > 1:
        issues.append({"subject": subject, "issue": f"SuppInfo copies disagree: {sorted(set(map(str, values)))}"})
    return {"category": category, "subject": subject, "age": values[0][0], "gender": values[0][1]}


def main():
    MANIFEST_DIR.mkdir(parents=True, exist_ok=True)
    takes, duplicates, scores, demographics, issues, ignored = [], [], [], [], [], []
    for category, subject_dir in subject_dirs():
        subject = subject_dir.name
        for ex_dir in sorted(p for p in subject_dir.iterdir() if p.is_dir()):
            if ex_dir.name not in EXERCISES:
                ignored.append({"path": relative(ex_dir), "reason": "not one of the five exercises"})
                continue
            takes += index_exercise(category, subject, ex_dir.name, ex_dir, duplicates)
            for stray in ex_dir.iterdir():
                if stray.is_file() and stray.name != ".DS_Store":
                    ignored.append({"path": relative(stray), "reason": "not dataset content"})
        scores += build_scores(category, subject_dir, issues)
        demographics.append(build_demographics(category, subject_dir, issues))

    outputs = {"takes_index": takes, "duplicates_dropped": duplicates, "clinical_scores": scores,
               "demographics": demographics, "label_issues": issues, "ignored_paths": ignored}
    for name, rows in outputs.items():
        pd.DataFrame(rows).to_csv(MANIFEST_DIR / f"{name}.csv", index=False)
        print(f"{name}: {len(rows)} rows")


if __name__ == "__main__":
    main()
