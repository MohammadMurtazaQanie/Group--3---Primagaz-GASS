import argparse
import csv
import json
import shutil
from pathlib import Path

import cv2
import numpy as np
import torch
from ultralytics import YOLO

CAMERAS = ["front", "back_left", "back_right"]


def track_camera(model_path, video, conf, device, stride=1, ocr_dir=None, cam=""):
    model = YOLO(str(model_path))
    tracks, crops, best_distance = {}, {}, {}
    for step, result in enumerate(model.track(str(video), tracker="bytetrack.yaml", vid_stride=stride,
                                              conf=conf, device=device, stream=True, verbose=False)):
        frame = step * stride   
        if result.boxes.id is None:
            continue
        image = result.orig_img
        middle = image.shape[1] / 2
        for box, c, tid in zip(result.boxes.xyxy.tolist(), result.boxes.conf.tolist(),
                               result.boxes.id.tolist()):
            tid = int(tid)
            tracks.setdefault(tid, []).append((frame, *box, c))
            distance = abs((box[0] + box[2]) / 2 - middle)
            if distance < best_distance.get(tid, float("inf")):
                best_distance[tid] = distance
                x1, y1, x2, y2 = (int(v) for v in box)
                crops[tid] = image[max(0, y1):y2, max(0, x1):x2].copy()
            if ocr_dir is not None and distance < 0.3 * image.shape[1]:
                x1, y1, x2, y2 = (int(v) for v in box)
                cv2.imwrite(str(ocr_dir / f"{cam}_{tid}_{frame:06d}.jpg"), image[max(0, y1):y2, max(0, x1):x2])
    return tracks, crops


def best_offset(reference, frames, search, step, tolerance):
    if not len(reference) or not len(frames):
        return 0
    candidates = list(range(-search, search + 1, max(step, 1)))
    matches = [int((np.abs(reference[None, :] - (frames[:, None] - o)).min(axis=1) <= tolerance).sum())
               for o in candidates]
    best = max(matches)
    runs, current = [], []
    for o, m in zip(candidates, matches):
        if m == best:
            current.append(o)
        elif current:
            runs.append(current)
            current = []
    if current:
        runs.append(current)
    return int(round(np.mean(max(runs, key=len))))


def passing_frame(rows, width):
    middle = width / 2
    best = min(rows, key=lambda r: abs((r[1] + r[3]) / 2 - middle))
    return best[0]


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--front", required=True)
    p.add_argument("--back_left", required=True)
    p.add_argument("--back_right", required=True)
    p.add_argument("--model", default="runs/detect/station_v1/weights/best.pt")
    p.add_argument("--out", default="runs/sync/demo")
    p.add_argument("--conf", type=float, default=0.25)
    p.add_argument("--min-frames", type=int, default=15, help="ignore tracks shorter than this")
    p.add_argument("--min-width", type=float, default=0.2, help="ignore tracks narrower than this share of the image")
    p.add_argument("--window", type=float, default=1.5, help="seconds: passings closer than this are the same bottle")
    p.add_argument("--no-video", action="store_true", help="skip the demo video (faster)")
    p.add_argument("--stride", type=int, default=1,
                   help="only look at every Nth frame (3 = about 3x faster; bottles stay in view ~150 frames)")
    p.add_argument("--classifier", default=None,
                   help="OK/NOK classifier weights (e.g. runs/classify/bottle_cls_v1/weights/best.pt)")
    p.add_argument("--ocr-crops", action="store_true",
                   help="also save a crop of every looked-at frame near the image middle (for OCR) in ocr_crops/")
    p.add_argument("--nok-threshold", type=float, default=0.5,
                   help="a bottle is NOK if any camera view scores at least this NOK probability")
    args = p.parse_args()

    device = "mps" if torch.backends.mps.is_available() else "cpu"
    videos = {"front": args.front, "back_left": args.back_left, "back_right": args.back_right}
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    for old in ["crops", "ocr_crops", "ocr_raw"]:
        shutil.rmtree(out / old, ignore_errors=True)
    for old in out.glob("ocr_texts_*.json"):
        old.unlink()

    cap = cv2.VideoCapture(videos["front"])
    fps = cap.get(cv2.CAP_PROP_FPS)
    width = cap.get(cv2.CAP_PROP_FRAME_WIDTH)
    cap.release()


    ocr_raw = None
    if args.ocr_crops:
        ocr_raw = out / "ocr_raw"
        ocr_raw.mkdir(exist_ok=True)

    passings = {}   
    all_tracks = {}
    all_crops = {}
    for cam in CAMERAS:
        print(f"Tracking {cam} ...", flush=True)
        tracks, crops = track_camera(args.model, videos[cam], args.conf, device, args.stride, ocr_raw, cam)
        all_tracks[cam] = tracks
        all_crops[cam] = crops
        kept = []
        for tid, rows in tracks.items():
            widest = max(r[3] - r[1] for r in rows)
            if len(rows) >= args.min_frames / args.stride and widest >= args.min_width * width:
                kept.append((passing_frame(rows, width), tid))
        passings[cam] = sorted(kept)
        print(f"  {len(tracks)} raw tracks, {len(kept)} bottle passings", flush=True)


    reference = np.array([f for f, _ in passings["front"]])
    offsets = {"front": 0}
    for cam in ["back_left", "back_right"]:
        offsets[cam] = best_offset(reference, np.array([f for f, _ in passings[cam]]),
                                   int(5 * fps), args.stride, args.window * fps / 2)
    print("Camera offsets vs front (frames):", offsets)


    events = sorted((f - offsets[cam], cam, tid) for cam in CAMERAS for f, tid in passings[cam])
    window = args.window * fps
    global_of = {}           
    bottles = []
    for t, cam, tid in events:
        if not bottles or t - bottles[-1]["time"] > window:
            bottles.append({"id": len(bottles) + 1, "time": t, "cams": {}})
        bottle = bottles[-1]
        bottle["cams"].setdefault(cam, tid)
        global_of[(cam, tid)] = bottle["id"]

    with open(out / "bottles.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["global_id", "time_s", "seen_by", "front_track", "back_left_track", "back_right_track"])
        for b in bottles:
            w.writerow([b["id"], round(b["time"] / fps, 2), len(b["cams"])] +
                       [b["cams"].get(c, "") for c in CAMERAS])
    crop_dir = out / "crops"
    crop_dir.mkdir(exist_ok=True)
    for b in bottles:
        for cam, tid in b["cams"].items():
            crop = all_crops[cam].get(tid)
            if crop is not None and crop.size:
                cv2.imwrite(str(crop_dir / f"bottle{b['id']:04d}_{cam}.jpg"), crop)

    if args.ocr_crops:
        ocr_dir = out / "ocr_crops"
        ocr_dir.mkdir(exist_ok=True)
        for b in bottles:
            for cam, tid in b["cams"].items():
                for f in ocr_raw.glob(f"{cam}_{tid}_*.jpg"):
                    f.rename(ocr_dir / f"bottle{b['id']:04d}_{cam}_{f.stem.split('_')[-1]}.jpg")
        shutil.rmtree(ocr_raw)
        print(f"OCR crops: {len(list(ocr_dir.glob('*.jpg')))} in {ocr_dir}")

    if args.classifier:
        classifier = YOLO(args.classifier)
        nok_index = [k for k, v in classifier.names.items() if v == "nok"][0]
        for b in bottles:
            scores = []
            for cam, tid in b["cams"].items():
                crop = all_crops[cam].get(tid)
                if crop is not None and crop.size:
                    r = classifier.predict(crop, imgsz=224, device=device, verbose=False)[0]
                    scores.append(float(r.probs.data[nok_index]))
            b["p_nok"] = max(scores) if scores else 0.0
            b["decision"] = "NOK" if b["p_nok"] >= args.nok_threshold else "OK"
        n_nok = sum(b["decision"] == "NOK" for b in bottles)
        print(f"Classifier: {n_nok} of {len(bottles)} bottles NOK (threshold {args.nok_threshold})")
        with open(out / "bottles.csv", "w", newline="") as f:
            w = csv.writer(f)
            w.writerow(["global_id", "time_s", "seen_by", "front_track", "back_left_track", "back_right_track",
                        "p_nok", "decision"])
            for b in bottles:
                w.writerow([b["id"], round(b["time"] / fps, 2), len(b["cams"])] +
                           [b["cams"].get(c, "") for c in CAMERAS] + [round(b["p_nok"], 3), b["decision"]])
    decision_of = {b["id"]: b.get("decision") for b in bottles}

    seen3 = sum(len(b["cams"]) == 3 for b in bottles)
    print(f"Bottles: {len(bottles)} (seen by all 3 cameras: {seen3})")
    print(f"Table: {out / 'bottles.csv'}")

    # Save every kept box with its global id, so make_demo.py can render a result movie later
    # without tracking again.
    with open(out / "tracks.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["camera", "frame", "global_id", "x1", "y1", "x2", "y2", "conf"])
        for cam in CAMERAS:
            for tid, rows in all_tracks[cam].items():
                gid = global_of.get((cam, tid))
                if gid is None:
                    continue
                for frame, x1, y1, x2, y2, c in rows:
                    w.writerow([cam, frame, gid, round(x1, 1), round(y1, 1), round(x2, 1), round(y2, 1),
                                round(c, 3)])
    (out / "run_info.json").write_text(json.dumps({
        "videos": {cam: str(Path(v).resolve()) for cam, v in videos.items()},
        "fps": fps, "stride": args.stride, "conf": args.conf, "model": str(args.model),
        "offsets_frames": offsets}, indent=2))

    if args.no_video:
        return


    boxes = {cam: {} for cam in CAMERAS}   
    for cam in CAMERAS:
        for tid, rows in all_tracks[cam].items():
            gid = global_of.get((cam, tid))
            if gid is None:
                continue
            for frame, x1, y1, x2, y2, c in rows:
                boxes[cam].setdefault(frame, []).append(((x1, y1, x2, y2), gid))

    caps = {cam: cv2.VideoCapture(videos[cam]) for cam in CAMERAS}
    tile_w, tile_h = 640, 360
    writer = cv2.VideoWriter(str(out / "sync_demo.mp4"), cv2.VideoWriter_fourcc(*"mp4v"),
                             fps, (tile_w * 3, tile_h + 40))
    frame = 0
    while True:
        tiles = []
        for cam in CAMERAS:
            ok, img = caps[cam].read()
            if not ok:
                break
            h, w = img.shape[:2]
            sx, sy = tile_w / w, tile_h / h
            img = cv2.resize(img, (tile_w, tile_h))
            for (x1, y1, x2, y2), gid in boxes[cam].get(frame - frame % args.stride, []):
                p1, p2 = (int(x1 * sx), int(y1 * sy)), (int(x2 * sx), int(y2 * sy))
                decision = decision_of.get(gid)
                colour = (0, 0, 255) if decision == "NOK" else (0, 220, 0)
                label = f"ID {gid}" + (f" {decision}" if decision else "")
                cv2.rectangle(img, p1, p2, colour, 3)
                cv2.putText(img, label, (p1[0] + 5, max(30, p1[1] + 35)),
                            cv2.FONT_HERSHEY_SIMPLEX, 1.1, colour, 3)
            cv2.putText(img, cam, (10, tile_h - 12), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255, 255, 255), 2)
            tiles.append(img)
        if len(tiles) < 3:
            break
        banner = np.zeros((40, tile_w * 3, 3), np.uint8)
        passed = [b for b in bottles if b["time"] <= frame]
        nok_text = f"    NOK: {sum(b.get('decision') == 'NOK' for b in passed)}" if args.classifier else ""
        cv2.putText(banner, f"t = {frame / fps:6.1f} s    bottles passed: {len(passed)}{nok_text}", (10, 28),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255, 255, 255), 2)
        writer.write(np.vstack([banner, np.hstack(tiles)]))
        frame += 1
    writer.release()
    print(f"Demo video: {out / 'sync_demo.mp4'}")


if __name__ == "__main__":
    main()
