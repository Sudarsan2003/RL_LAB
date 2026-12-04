"""Extract the KIMORE zip parts into one merged folder: data/raw/KIMORE/{CG,GPP}."""
import zipfile
from pathlib import Path

from config import RAW_DIR, ZIP_DIR

SKIP_NAMES = {".DS_Store"}


def extract_part(zip_path, target):
    written = skipped = 0
    root = target.resolve()
    with zipfile.ZipFile(zip_path) as archive:
        for info in archive.infolist():
            parts = Path(info.filename).parts
            if "__MACOSX" in parts or parts[-1] in SKIP_NAMES:
                continue
            out = (target / info.filename).resolve()
            if not out.is_relative_to(root):
                raise ValueError(f"Unsafe path in {zip_path.name}: {info.filename}")
            if info.is_dir():
                out.mkdir(parents=True, exist_ok=True)  # keeps empty Raw folders visible
                continue
            if out.exists():
                if out.stat().st_size != info.file_size:
                    raise ValueError(f"Size conflict for {info.filename}; delete it and rerun")
                skipped += 1
                continue
            out.parent.mkdir(parents=True, exist_ok=True)
            with archive.open(info) as src, open(out, "wb") as dst:
                while chunk := src.read(1 << 20):
                    dst.write(chunk)
            written += 1
    return written, skipped


def main():
    zips = sorted(ZIP_DIR.glob("*.zip"))
    if not zips:
        raise FileNotFoundError(f"No zip files in {ZIP_DIR}")
    RAW_DIR.mkdir(parents=True, exist_ok=True)
    for zip_path in zips:
        written, skipped = extract_part(zip_path, RAW_DIR)
        print(f"{zip_path.name}: wrote {written}, already present {skipped}")
    total = sum(1 for p in RAW_DIR.rglob("*") if p.is_file())
    print(f"Raw dataset: {total} files in {RAW_DIR}")


if __name__ == "__main__":
    main()
