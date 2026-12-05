"""Rebuild the OK/NOK classifier from the course image set and train it (bottle_cls_v2).

The old weights (bottle_cls_v1) were never committed (issue #9), so this script recreates the
classifier from the image set the course handed out:

    <images>/ai_applications_set_1/ok/*.jpg     bottle crops, named <session>_id_<bottle>_<camera>_<n>.jpg
    <images>/ai_applications_set_1/nok/*.jpg    same, plus full plant photos named 2025MMDD_HHMMSS.jpg

Rules:
- Crops from 13_32 are left out completely: 13_32 is the test video.
- All crops of one bottle (all cameras) go to the same split, so validation never sees a bottle it
  trained on. Plant photos taken within 30 s of each other count as one group.
- Plant photos are cropped to the biggest bottle the station detector finds, like build_cls_dataset.py.
- NOK images are copied 3x in train (there are ~4x fewer of them), like v1.

    python train_cls_set1.py --images ~/Downloads/images/classification
"""
import argparse
import json
import random
import re
import shutil
from datetime import datetime
from pathlib import Path

import cv2
import torch
from ultralytics import YOLO

folder = Path(__file__).resolve().parent
SIZE = 320
NOK_COPIES = 3


def group_of(name):
    """Bottle key for a crop, timestamp for a plant photo, else the file name."""
    # two crop namings: 14_55_id_35_front_2.jpg and 14_55_front_id_35_3276.jpg
    session = re.match(r"(\d{1,2}_\d{2})_", name)
    bottle = re.search(r"_id_([^_.]+)", name)
    if session and bottle:
        return ("bottle", f"{session.group(1)}_{bottle.group(1)}", session.group(1))
    m = re.match(r"(20\d{6}_\d{6})", name)
    if m:
        return ("plant", m.group(1), None)
    return ("other", Path(name).stem, session.group(1) if session else None)


def save(image, split, label, name, out):
    target = out / split / label
    target.mkdir(parents=True, exist_ok=True)
    h, w = image.shape[:2]
    scale = SIZE / max(h, w)
    image = cv2.resize(image, (max(1, int(w * scale)), max(1, int(h * scale))))
    copies = NOK_COPIES if (split == "train" and label == "nok") else 1
    for k in range(copies):
        cv2.imwrite(str(target / (name if k == 0 else name.replace(".jpg", f"_copy{k}.jpg"))), image)


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--images", required=True, help="folder that holds ai_applications_set_1/")
    p.add_argument("--exclude-sessions", default="13_32", help="comma-separated sessions never used (test)")
    p.add_argument("--name", default="bottle_cls_v2")
    p.add_argument("--epochs", type=int, default=30)
    p.add_argument("--val-share", type=float, default=0.2)
    p.add_argument("--detector", default=str(folder / "runs/detect/station_v1/weights/best.pt"))
    args = p.parse_args()

    random.seed(42)
    source = Path(args.images).expanduser() / "ai_applications_set_1"
    exclude = set(args.exclude_sessions.split(","))
    out = folder / "cls_dataset_v2"
    if out.exists():
        shutil.rmtree(out)

    items, skipped = [], 0
    for label in ("ok", "nok"):
        for path in sorted((source / label).iterdir()):
            if path.suffix.lower() not in (".jpg", ".jpeg", ".png") or path.name.startswith("."):
                continue
            kind, key, session = group_of(path.name)
            if session in exclude:
                skipped += 1
                continue
            items.append((path, label, kind, key))
    print(f"Images used: {len(items)}   left out ({', '.join(sorted(exclude))}): {skipped}")

    # plant photos: one group per burst (< 30 s apart)
    plant = sorted((it for it in items if it[2] == "plant"), key=lambda it: it[3])
    last, gid = None, 0
    burst = {}
    for it in plant:
        t = datetime.strptime(it[3], "%Y%m%d_%H%M%S")
        if last is None or (t - last).total_seconds() > 30:
            gid += 1
        burst[it[0]] = f"plant_{gid}"
        last = t
    group = {it[0]: burst.get(it[0], it[3]) for it in items}

    groups = sorted(set(group.values()))
    random.shuffle(groups)
    # pick validation groups per class so both classes are in val
    val = set()
    for label in ("ok", "nok"):
        label_groups = [g for g in groups if any(group[it[0]] == g and it[1] == label for it in items)]
        val.update(label_groups[:max(1, int(len(label_groups) * args.val_share))])

    detector = None
    counts = {}
    for path, label, kind, key in items:
        split = "val" if group[path] in val else "train"
        image = cv2.imread(str(path))
        if image is None:
            continue
        if kind == "plant":
            detector = detector or YOLO(args.detector)
            r = detector.predict(image, conf=0.3, verbose=False)[0]
            if len(r.boxes) == 0:
                continue
            areas = (r.boxes.xyxy[:, 2] - r.boxes.xyxy[:, 0]) * (r.boxes.xyxy[:, 3] - r.boxes.xyxy[:, 1])
            x1, y1, x2, y2 = (int(v) for v in r.boxes.xyxy[int(areas.argmax())].tolist())
            image = image[max(0, y1):y2, max(0, x1):x2]
        save(image, split, label, path.stem + ".jpg", out)
        counts[(split, label)] = counts.get((split, label), 0) + 1
    for split in ("train", "val"):
        print(f"{split:5s}: ok {counts.get((split, 'ok'), 0):4d}   nok {counts.get((split, 'nok'), 0):4d}"
              + ("   (nok copied 3x on disk)" if split == "train" else ""))

    device = "mps" if torch.backends.mps.is_available() else "cpu"
    model = YOLO(str(folder / "yolo11n-cls.pt"))
    model.train(data=str(out), epochs=args.epochs, imgsz=224, batch=32, device=device, workers=0, seed=42,
                project=str(folder / "runs" / "classify"), name=args.name, exist_ok=True)

    best = YOLO(str(folder / "runs" / "classify" / args.name / "weights" / "best.pt"))
    nok_index = [k for k, v in best.names.items() if v == "nok"][0]
    tp = fn = fp = tn = 0
    for label in ("ok", "nok"):
        files = sorted((out / "val" / label).glob("*.jpg"))
        for start in range(0, len(files), 64):
            for r in best.predict([str(f) for f in files[start:start + 64]], imgsz=224, verbose=False):
                said_nok = float(r.probs.data[nok_index]) >= 0.5
                if label == "nok":
                    tp, fn = tp + said_nok, fn + (not said_nok)
                else:
                    fp, tn = fp + said_nok, tn + (not said_nok)
    report = {"val_images": tp + fn + fp + tn, "nok_caught": f"{tp}/{tp + fn}", "ok_pushed": f"{fp}/{fp + tn}",
              "nok_recall": round(tp / (tp + fn), 3) if tp + fn else None,
              "nok_precision": round(tp / (tp + fp), 3) if tp + fp else None,
              "excluded_sessions": sorted(exclude), "images_left_out": skipped}
    (folder / "runs" / "classify" / args.name / "val_report.json").write_text(json.dumps(report, indent=2))
    print(f"\nValidation (threshold 0.5): NOK caught {tp}/{tp + fn}, good bottles pushed {fp}/{fp + tn}")
    print(f"Weights: runs/classify/{args.name}/weights/best.pt")


if __name__ == "__main__":
    main()
