"""Fetch the three potato classes of PlantVillage, hash images, group near-duplicates and make leakage-aware splits."""
import subprocess
from pathlib import Path

import numpy as np
import pandas as pd
from PIL import Image

ROOT = Path(__file__).resolve().parents[2]
RAW = ROOT / "data" / "raw" / "PlantVillage-Dataset"
REPO = "https://github.com/spMohanty/PlantVillage-Dataset"
COMMIT = "7f7ecc7e1eaca78107e3affe7cb5abd9427e139a"
FOLDERS = {
    "Early_Blight": "Potato___Early_blight",
    "Late_Blight": "Potato___Late_blight",
    "Healthy": "Potato___healthy",
}
CLASSES = list(FOLDERS)


def fetch() -> Path:
    """Sparse-clone only the three potato folders (about 40 MB) at a pinned commit."""
    if (RAW / "raw" / "color").exists():
        return RAW
    RAW.parent.mkdir(parents=True, exist_ok=True)
    subprocess.run(["git", "clone", "-q", "--filter=blob:none", "--sparse", "--no-checkout", REPO, str(RAW)], check=True)
    subprocess.run(["git", "-C", str(RAW), "sparse-checkout", "set"] + [f"raw/color/{f}" for f in FOLDERS.values()], check=True)
    subprocess.run(["git", "-C", str(RAW), "checkout", "-q", COMMIT], check=True)
    return RAW


def index(root: Path | None = None) -> pd.DataFrame:
    root = root or fetch()
    rows = []
    for label, folder in FOLDERS.items():
        for p in sorted((root / "raw" / "color" / folder).glob("*")):
            if p.suffix.lower() in {".jpg", ".jpeg", ".png"}:
                rows.append({"path": str(p.relative_to(ROOT)) if p.is_relative_to(ROOT) else str(p), "label": label, "y": CLASSES.index(label)})
    return pd.DataFrame(rows)


def dhash(path, size: int = 8) -> int:
    """64-bit difference hash of a greyscale thumbnail."""
    im = Image.open(path).convert("L").resize((size + 1, size), Image.Resampling.LANCZOS)
    a = np.asarray(im, dtype=np.int16)
    bits = (a[:, 1:] > a[:, :-1]).flatten()
    return int(np.packbits(bits).view(">u8")[0])


def near_duplicate_groups(hashes: np.ndarray, max_dist: int = 4) -> tuple[np.ndarray, int]:
    """Union-find over pairs whose Hamming distance <= max_dist. Returns group ids and the number of linked pairs."""
    h = hashes.astype(np.uint64)
    n = len(h)
    parent = np.arange(n)

    def find(i):
        while parent[i] != i:
            parent[i] = parent[parent[i]]
            i = parent[i]
        return i
    pairs = 0
    for i in range(n - 1):
        d = np.bitwise_count(h[i] ^ h[i + 1:])
        for j in np.nonzero(d <= max_dist)[0] + i + 1:
            a, b = find(i), find(j)
            if a != b:
                parent[a] = b
            pairs += 1
    return np.array([find(i) for i in range(n)]), pairs


def group_split(df: pd.DataFrame, groups: np.ndarray, fracs=(0.7, 0.15, 0.15), seed: int = 42) -> np.ndarray:
    """Stratified split at group level: every near-duplicate group lands in exactly one split."""
    rng = np.random.default_rng(seed)
    split = np.empty(len(df), dtype=object)
    g = pd.DataFrame({"g": groups, "y": df["y"].values})
    for y, sub in g.groupby("y"):
        gids = sub["g"].unique()
        rng.shuffle(gids)
        sizes = sub.groupby("g").size().loc[gids].values
        cum = np.cumsum(sizes) / sizes.sum()
        lab = np.where(cum <= fracs[0], "train", np.where(cum <= fracs[0] + fracs[1], "val", "test"))
        m = dict(zip(gids, lab))
        idx = sub.index.values
        split[idx] = [m[x] for x in sub["g"].values]
    return split
