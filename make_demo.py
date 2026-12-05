"""Render a result movie of one session: the three synchronised cameras side by side, every bottle
boxed with its global ID and the AI decision (FILL + tare, or PUSH + reason), and a banner that
keeps score against the operator.

Needs a run folder produced by run_benchmark.py (or by track_sync.py, link_labels.py,
ocr_bottles.py and push_fill.py by hand): tracks.csv, run_info.json, push_fill.csv and
ocr_results_<engine>.csv. No model is run here, so rendering is quick and always gives the same movie.

Example:
    python make_demo.py --run runs/sync/13_32 --start 120 --duration 90
"""
import argparse
import json
from pathlib import Path

import cv2
import numpy as np
import pandas as pd

CAMERAS = ["front", "back_left", "back_right"]
GREEN, RED, ORANGE, WHITE, GREY = (0, 200, 0), (0, 0, 230), (0, 140, 255), (255, 255, 255), (150, 150, 150)
MAGENTA = (255, 0, 255)


def load_labels(run, engine):
    """Per global id: (text on the box, box colour) and the per-bottle rows for the banner."""
    decisions = pd.read_csv(run / "push_fill.csv")
    ocr_file = run / f"ocr_results_{engine}.csv"
    years = {}
    if ocr_file.exists():
        ocr = pd.read_csv(ocr_file)
        years = {int(g): y for g, y in zip(ocr.global_id, ocr.year_ocr) if pd.notna(y)}

    labels, rows = {}, []
    for _, d in decisions.dropna(subset=["global_id"]).iterrows():
        gid = int(d.global_id)
        year = f" {int(years[gid])}" if gid in years else ""
        if d.ai == "fill":
            text = f"#{gid} FILL tare {d.ai_tare:.1f}{year}"
            colour = GREEN
        else:
            text = f"#{gid} PUSH: {d.reason}"
            colour = RED
        agree = d.ai == d.operator
        if not agree:
            text += "  (op: " + d.operator + ")"
            colour = ORANGE if d.ai == "push" else MAGENTA
        labels[gid] = (text, colour)
        overfill = (d.ai == "fill" and pd.notna(d.ai_tare) and pd.notna(d.true_tare)
                    and d.ai_tare - d.true_tare >= 0.5)
        rows.append({"global_id": gid, "ai": d.ai, "operator": d.operator, "overfill": overfill})
    return labels, pd.DataFrame(rows)


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--run", required=True, help="run folder (tracks.csv, run_info.json, push_fill.csv)")
    p.add_argument("--engine", default="rapid", help="OCR engine suffix of ocr_results_<engine>.csv")
    p.add_argument("--start", type=float, default=0, help="seconds into the front video to start")
    p.add_argument("--duration", type=float, default=0, help="seconds to render (0 = until the end)")
    p.add_argument("--out", default=None, help="output file (default <run>/result_demo.mp4)")
    p.add_argument("--tile-width", type=int, default=640)
    args = p.parse_args()

    run = Path(args.run)
    info = json.loads((run / "run_info.json").read_text())
    fps, stride = info["fps"], info["stride"]
    labels, per_bottle = load_labels(run, args.engine)

    bottles = pd.read_csv(run / "bottles.csv")
    passing = dict(zip(bottles.global_id.astype(int), bottles.time_s * fps))  # front-frame of passing

    tracks = pd.read_csv(run / "tracks.csv")
    boxes = {cam: {} for cam in CAMERAS}
    for cam, frame, gid, x1, y1, x2, y2 in tracks[["camera", "frame", "global_id", "x1", "y1", "x2", "y2"]] \
            .itertuples(index=False):
        boxes[cam].setdefault(int(frame), []).append(((x1, y1, x2, y2), int(gid)))

    caps = {cam: cv2.VideoCapture(info["videos"][cam]) for cam in CAMERAS}
    for cam, cap in caps.items():
        if not cap.isOpened():
            raise SystemExit(f"Cannot open {info['videos'][cam]} ({cam}); move the videos back or edit run_info.json")
    first = int(args.start * fps)
    for cap in caps.values():
        cap.set(cv2.CAP_PROP_POS_FRAMES, first)
    last = first + int(args.duration * fps) if args.duration else None

    tile_w = args.tile_width
    h0 = caps["front"].get(cv2.CAP_PROP_FRAME_HEIGHT)
    w0 = caps["front"].get(cv2.CAP_PROP_FRAME_WIDTH)
    tile_h = int(round(tile_w * h0 / w0 / 2) * 2)
    banner_h = 70
    out_file = Path(args.out) if args.out else run / "result_demo.mp4"
    writer = cv2.VideoWriter(str(out_file), cv2.VideoWriter_fourcc(*"mp4v"), fps, (tile_w * 3, tile_h + banner_h))
    font = cv2.FONT_HERSHEY_SIMPLEX
    scale = tile_w / 640

    frame = first
    while last is None or frame < last:
        tiles = []
        for cam in CAMERAS:
            ok, img = caps[cam].read()
            if not ok:
                break
            h, w = img.shape[:2]
            sx, sy = tile_w / w, tile_h / h
            img = cv2.resize(img, (tile_w, tile_h))
            for (x1, y1, x2, y2), gid in boxes[cam].get(frame - frame % stride, []):
                text, colour = labels.get(gid, (f"#{gid} (not linked)", GREY))
                p1, p2 = (int(x1 * sx), int(y1 * sy)), (int(x2 * sx), int(y2 * sy))
                cv2.rectangle(img, p1, p2, colour, max(2, int(3 * scale)))
                size = 0.5 * scale
                (tw, th), _ = cv2.getTextSize(text, font, size, 1)
                ty = max(th + 6, p1[1] - 6)
                cv2.rectangle(img, (p1[0], ty - th - 6), (p1[0] + tw + 6, ty + 4), colour, -1)
                cv2.putText(img, text, (p1[0] + 3, ty), font, size, WHITE, 1, cv2.LINE_AA)
            cv2.putText(img, cam, (10, tile_h - 12), font, 0.7 * scale, WHITE, 2, cv2.LINE_AA)
            tiles.append(img)
        if len(tiles) < 3:
            break

        passed_ids = {g for g, f in passing.items() if f <= frame}
        done = per_bottle[per_bottle.global_id.isin(passed_ids)]
        ai_push = int((done.ai == "push").sum())
        op_push = int((done.operator == "push").sum())
        both = int(((done.ai == "push") & (done.operator == "push")).sum())
        overfills = int(done.overfill.sum())
        banner = np.zeros((banner_h, tile_w * 3, 3), np.uint8)
        line1 = (f"{run.name}   t = {frame / fps:6.1f} s   bottles passed: {len(passed_ids)}   "
                 f"filled: {len(done) - ai_push}   AI pushes: {ai_push}   operator pushes: {op_push} "
                 f"(AI caught {both})   dangerous overfills: {overfills}")
        cv2.putText(banner, line1, (10, 28), font, 0.65 * scale * 1.3, WHITE, 2, cv2.LINE_AA)
        cv2.putText(banner, "green = fill   red = push   orange = AI pushes, operator filled   "
                            "magenta = AI fills, operator pushed", (10, 58), font, 0.5 * scale * 1.3, GREY, 1,
                    cv2.LINE_AA)
        writer.write(np.vstack([banner, np.hstack(tiles)]))
        frame += 1
    writer.release()
    print(f"Demo video: {out_file} ({(frame - first) / fps:.0f} s)")


if __name__ == "__main__":
    main()
