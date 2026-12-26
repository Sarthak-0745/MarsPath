"""Split the 50 corrected maps into train / val / test, spread evenly over difficulty.
Run from the repo root:  python aftermath/make_split.py
"""
import json, random
from pathlib import Path
import numpy as np

root = Path(__file__).resolve().parents[1]
files = sorted((root/"data/processed_v2").glob("*.npz"))   # region00 = flattest ... region49 = roughest
assert len(files) == 50, f"expected 50 maps, found {len(files)}"

rng = random.Random(42)
split = {"train": [], "val": [], "test": []}
for i in range(0, 50, 5):                                   # from every 5 neighbours in difficulty:
    group = [f.stem for f in files[i:i+5]]
    rng.shuffle(group)
    split["train"] += group[:3]; split["val"] += group[3:4]; split["test"] += group[4:]

(Path(__file__).with_name("split.json")).write_text(json.dumps({k: sorted(v) for k, v in split.items()}, indent=1))
for name, maps in split.items():
    bad = [100*np.mean(np.load(root/f"data/processed_v2/{m}.npz")["grid"] >= 2) for m in maps]
    print(f"{name:5s} {len(maps):2d} maps, unsafe cells: mean {np.mean(bad):.1f}%, max {max(bad):.1f}%")
