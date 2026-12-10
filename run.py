"""One-command pipeline: fetch PlantVillage potato classes -> near-duplicate audit -> stratified group split
-> fine-tune YOLO11n-cls (5 epochs, 224 px) -> held-out test metrics -> Grad-CAM gallery -> web/data.js."""
import json
import shutil
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT / "src"))

import matplotlib  # noqa: E402
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import torch  # noqa: E402
from PIL import Image  # noqa: E402
from sklearn.metrics import classification_report, confusion_matrix, f1_score  # noqa: E402

from potatocv import data, gradcam, nkstyle  # noqa: E402

OUT, FIG, WEB, WORK = ROOT / "outputs", ROOT / "outputs" / "figures", ROOT / "web", ROOT / "work"
EPOCHS, IMGSZ, SEED = 5, 224, 42


def main():
    t0 = time.time()
    from ultralytics import YOLO
    for d in (OUT, FIG, WEB / "samples", WEB / "cams"):
        d.mkdir(parents=True, exist_ok=True)
    df = data.index()
    hashes = np.array([data.dhash(ROOT / p) for p in df.path], dtype=np.uint64)
    groups, pairs = data.near_duplicate_groups(hashes)
    df["split"] = data.group_split(df, groups, seed=SEED)
    audit = {"images": int(len(df)), "near_duplicate_pairs": int(pairs), "groups": int(len(set(groups))),
             "cross_split_groups": int(pd.Series(df["split"].values).groupby(groups).nunique().gt(1).sum())}
    counts = df.groupby(["split", "label"]).size().unstack(fill_value=0)
    print(audit); print(counts)
    # YOLO classification folder layout: work/dataset/{train,val,test}/<class>/
    ds = WORK / "dataset"
    if ds.exists():
        shutil.rmtree(ds)
    for r in df.itertuples():
        dst = ds / r.split / r.label
        dst.mkdir(parents=True, exist_ok=True)
        shutil.copy(ROOT / r.path, dst / Path(r.path).name)
    model = YOLO("yolo11n-cls.pt")
    model.train(data=str(ds), epochs=EPOCHS, imgsz=IMGSZ, seed=SEED, deterministic=True, device="cpu", workers=4,
                project=str(WORK / "runs"), name="train", exist_ok=True, plots=True, verbose=False)
    run = WORK / "runs" / "train"
    hist = pd.read_csv(run / "results.csv")
    hist.columns = [c.strip() for c in hist.columns]
    best = YOLO(str(run / "weights" / "best.pt"))
    names = [best.names[i] for i in range(len(best.names))]
    te = df[df.split == "test"].reset_index(drop=True)
    probs = []
    tt = time.perf_counter()
    for p in te.path:
        r = best.predict(str(ROOT / p), imgsz=IMGSZ, device="cpu", verbose=False)[0]
        probs.append(r.probs.data.numpy())
    ms = (time.perf_counter() - tt) / len(te) * 1000
    probs = np.array(probs)
    y = np.array([names.index(l) for l in te.label]); pred = probs.argmax(1)
    rep = classification_report(y, pred, labels=range(len(names)), target_names=names, output_dict=True, zero_division=0)
    cm = confusion_matrix(y, pred, labels=range(len(names)))
    metrics = {"test_images": int(len(y)), "test_top1": float((pred == y).mean()), "test_macro_f1": float(f1_score(y, pred, average="macro")),
               "val_top1_final_epoch": float(hist["metrics/accuracy_top1"].iloc[-1]), "cpu_ms_per_image": round(ms, 1),
               "per_class": {c: {k: float(rep[c][k]) for k in ("precision", "recall", "f1-score", "support")} for c in names},
               "confusion_matrix": cm.tolist(), "misclassified": int((pred != y).sum())}
    print(json.dumps({k: v for k, v in metrics.items() if k not in ("per_class", "confusion_matrix")}, indent=1))
    nkstyle.apply()
    fig, ax = plt.subplots(1, 2, figsize=(9, 3.4))
    ax[0].plot(hist["epoch"], hist["train/loss"], marker="o", color=nkstyle.ROYAL, label="train loss")
    ax[0].plot(hist["epoch"], hist["val/loss"], marker="o", color=nkstyle.AMBER, label="val loss"); ax[0].legend(frameon=False); ax[0].set_xlabel("epoch"); ax[0].set_title("Loss")
    ax[1].plot(hist["epoch"], 100 * hist["metrics/accuracy_top1"], marker="o", color=nkstyle.ROYAL); ax[1].set_xlabel("epoch"); ax[1].set_ylabel("val top-1 (%)"); ax[1].set_title("Validation top-1 accuracy")
    nkstyle.save(fig, FIG / "training_curves.png")
    fig, ax = plt.subplots(figsize=(4.8, 4.0))
    ax.imshow(cm, cmap=nkstyle.cmap_seq()); ax.grid(False)
    ax.set_xticks(range(len(names)), [n.replace("_", " ") for n in names]); ax.set_yticks(range(len(names)), [n.replace("_", " ") for n in names])
    for i in range(len(names)):
        for j in range(len(names)):
            ax.text(j, i, cm[i, j], ha="center", va="center", color="white" if cm[i, j] > cm.max() / 2 else nkstyle.NAVY)
    ax.set_xlabel("Predicted"); ax.set_ylabel("True"); ax.set_title(f"Held-out test confusion matrix (n={len(y)})")
    nkstyle.save(fig, FIG / "confusion_matrix.png")
    # Grad-CAM gallery: 5 correct per class + every misclassified test image (up to 6)
    cam = gradcam.YoloClsGradCAM(best.model, IMGSZ)
    rng = np.random.default_rng(SEED)
    chosen = []
    for c in range(len(names)):
        idx = np.where((y == c) & (pred == c))[0]
        chosen += list(rng.choice(idx, min(5, len(idx)), replace=False))
    chosen += list(np.where(pred != y)[0][:6])
    gallery = []
    for k, i in enumerate(chosen):
        src = Image.open(ROOT / te.path[i]).convert("RGB").resize((IMGSZ, IMGSZ))
        heat = cam(src, int(pred[i]))
        over = 0.55 * np.asarray(src) / 255.0 + 0.45 * plt.get_cmap("inferno")(heat)[..., :3]
        fn = f"s{k:02d}.jpg"
        src.save(WEB / "samples" / fn, quality=88)
        Image.fromarray(np.uint8(255 * over)).save(WEB / "cams" / fn, quality=88)
        gallery.append({"file": fn, "true": names[y[i]], "pred": names[pred[i]], "confidence": float(probs[i].max()),
                        "probs": [round(float(v), 4) for v in probs[i]], "correct": bool(pred[i] == y[i])})
    for f in ("results.png", "confusion_matrix_normalized.png", "train_batch0.jpg"):
        if (run / f).exists():
            shutil.copy(run / f, FIG / f"yolo_{f}")
    res = {"dataset": "PlantVillage potato subset (3 classes); CC0 1.0 via Mendeley Data doi:10.17632/tywbtsjrjv.1; images from the PlantVillage-Dataset GitHub mirror at commit " + data.COMMIT[:7],
           "classes": names, "audit": audit, "split_counts": {s: {k: int(v) for k, v in counts.loc[s].items()} for s in counts.index},
           "training": {"model": "YOLO11n-cls (ImageNet-pretrained)", "epochs": EPOCHS, "imgsz": IMGSZ, "history": json.loads(hist.to_json(orient="records"))},
           "metrics": metrics, "gallery": gallery, "runtime_seconds": round(time.time() - t0, 1)}
    (OUT / "results.json").write_text(json.dumps(res, indent=2))
    (WEB / "data.js").write_text("const RESULTS = " + json.dumps(res) + ";\n")
    print("runtime", res["runtime_seconds"], "s")


if __name__ == "__main__":
    main()
