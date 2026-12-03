"""Split raw Mendeley data (Positive/Negative) into train/val/test (70/15/15), stratified."""
import random, shutil, sys
from pathlib import Path
RAW, OUT = Path("dataset/raw"), Path("dataset/split")
MAP = {"Positive": "crack", "Negative": "no_crack"}
random.seed(42)
if not all((RAW / k).is_dir() for k in MAP):
    sys.exit(f"Missing {RAW}/Positive or {RAW}/Negative. See dataset/README.md")
if OUT.exists(): shutil.rmtree(OUT)
for src, label in MAP.items():
    files = sorted(p for p in (RAW / src).iterdir() if p.suffix.lower() in {".jpg", ".jpeg", ".png"})
    random.shuffle(files)
    n = len(files); a, b = int(.7 * n), int(.85 * n)
    for name, chunk in (("train", files[:a]), ("val", files[a:b]), ("test", files[b:])):
        d = OUT / name / label; d.mkdir(parents=True, exist_ok=True)
        for f in chunk: shutil.copy2(f, d / f.name)
        print(f"{name}/{label}: {len(chunk)}")
