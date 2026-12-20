"""Create Credit_Card_Fraud_Detection_Submission.zip with everything needed to review and run the project."""
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parent
OUT = ROOT / "Credit_Card_Fraud_Detection_Submission.zip"
INCLUDE = ["README.md", "requirements.txt", "make_zip.py", "data", "notebooks", "src", "app", "outputs", "report", "tests"]
SKIP = {"__pycache__", ".pytest_cache", ".ipynb_checkpoints"}


def main():
    files = []
    for item in INCLUDE:
        p = ROOT / item
        files += [p] if p.is_file() else [f for f in p.rglob("*") if f.is_file() and not SKIP & set(f.parts) and f.suffix != ".log"]
    with zipfile.ZipFile(OUT, "w", zipfile.ZIP_DEFLATED, compresslevel=6) as z:
        for f in sorted(files):
            z.write(f, Path("Credit_Card_Fraud_Detection") / f.relative_to(ROOT))
    print(f"{OUT.name}: {len(files)} files, {OUT.stat().st_size / 1e6:.1f} MB")


if __name__ == "__main__":
    main()
