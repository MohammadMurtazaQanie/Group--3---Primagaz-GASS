"""Run the full GASS pipeline on one recording session and report the three benchmark metrics.

    python run_benchmark.py --session 13_32

Expects the session folder next to this script (or give --data-dir):

    13_32/
        13_32_test_front_cropped.mp4       (any *front*.mp4)
        13_32_test_back_left_cropped.mp4   (any *back_left*.mp4)
        13_32_test_back_right_cropped.mp4  (any *back_right*.mp4)
        13_32_test_ground_truth_ai_applications.xlsx  (the only .xlsx, or give --excel)

Steps (each one is skipped when its output already exists, unless --force):
    1. track_sync.py   detect + track every camera, synchronise them -> bottles.csv, tracks.csv, crops
    2. link_labels.py  link tracked bottles to Excel rows (colour order)  -> linked_labels.csv
    3. ocr_bottles.py  RapidOCR on the crops, vote year and tare       -> ocr_results_rapid.csv
    4. push_fill.py    OK/NOK classifier + rules -> push/fill + metrics -> push_fill.csv, metrics.json
    5. make_demo.py    result movie (only with --demo)                 -> result_demo.mp4

The thresholds below are the ones from the 13_44 benchmark (WS8) and stay fixed on purpose:
13_32 is the test set, so nothing gets tuned on it.
"""
import argparse
import json
import subprocess
import sys
import time
from pathlib import Path

folder = Path(__file__).resolve().parent
DETECTOR = folder / "runs/detect/station_v1/weights/best.pt"
# bottle_cls_v1 if you have it, else the rebuilt bottle_cls_v2 (train_cls_set1.py)
CLASSIFIER = next((c for c in (folder / "runs/classify/bottle_cls_v1/weights/best.pt",
                               folder / "runs/classify/bottle_cls_v2/weights/best.pt") if c.exists()),
                  folder / "runs/classify/bottle_cls_v2/weights/best.pt")

# Fixed settings, same as the WS8 run on 13_44 (commit 37d8838)
STRIDE = 3          # look at every 3rd frame
CONF = 0.25         # detector confidence
OCR_EVERY = 2       # OCR every 2nd saved crop per camera
NOK_THRESHOLD = 0.5
EXPIRED_BEFORE = 2025
MIN_TARE_VOTES = 2


def find_one(directory, pattern, what):
    hits = sorted(p for p in directory.glob(pattern) if not p.name.startswith("._"))
    if len(hits) != 1:
        raise SystemExit(f"Expected exactly one {what} ({pattern}) in {directory}, found {len(hits)}: "
                         f"{[h.name for h in hits]}. Pass it explicitly.")
    return hits[0]


def step(name, cmd, done_file, force):
    if done_file.exists() and not force:
        print(f"[skip] {name}: {done_file} exists (use --force to redo)")
        return
    print(f"\n[run] {name}: {' '.join(str(c) for c in cmd)}", flush=True)
    start = time.time()
    subprocess.run([str(c) for c in cmd], check=True, cwd=folder)
    print(f"[done] {name} in {(time.time() - start) / 60:.1f} min", flush=True)


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--session", required=True, help="session name, e.g. 13_32")
    p.add_argument("--data-dir", default=None, help="folder with the videos and Excel (default ./<session>)")
    p.add_argument("--front"), p.add_argument("--back_left"), p.add_argument("--back_right")
    p.add_argument("--excel")
    p.add_argument("--out", default=None, help="run folder (default runs/sync/<session>)")
    p.add_argument("--detector", default=str(DETECTOR))
    p.add_argument("--classifier", default=str(CLASSIFIER))
    p.add_argument("--demo", action="store_true", help="also render the result movie")
    p.add_argument("--demo-start", type=float, default=0, help="seconds into the video for the movie")
    p.add_argument("--demo-duration", type=float, default=0, help="movie length in s (0 = whole session)")
    p.add_argument("--force", action="store_true", help="redo every step, even if its output exists")
    args = p.parse_args()

    data = Path(args.data_dir) if args.data_dir else folder / args.session
    if not data.is_dir():
        raise SystemExit(f"Session folder {data} not found. Download the session from AWS into it "
                         "(see README, 'Data').")
    front = Path(args.front) if args.front else find_one(data, "*front*.mp4", "front video")
    back_left = Path(args.back_left) if args.back_left else find_one(data, "*back_left*.mp4", "back-left video")
    back_right = Path(args.back_right) if args.back_right else find_one(data, "*back_right*.mp4", "back-right video")
    excel = Path(args.excel) if args.excel else find_one(data, "*.xlsx", "ground-truth Excel")
    for path in (front, back_left, back_right, excel, Path(args.detector), Path(args.classifier)):
        if not path.exists():
            raise SystemExit(f"Missing: {path} (see README, 'Models')")
    run = Path(args.out) if args.out else folder / "runs" / "sync" / args.session
    run.mkdir(parents=True, exist_ok=True)
    py = sys.executable

    step("1/4 track + sync", [py, "track_sync.py", "--front", front, "--back_left", back_left,
                              "--back_right", back_right, "--model", args.detector, "--out", run,
                              "--conf", CONF, "--stride", STRIDE, "--ocr-crops", "--no-video"],
         run / "tracks.csv", args.force)
    step("2/4 link to Excel", [py, "link_labels.py", "--run", run, "--excel", excel, "--colour-only"],
         run / "linked_labels.csv", args.force)
    step("3/4 OCR", [py, "ocr_bottles.py", "--run", run, "--engine", "rapid", "--every", OCR_EVERY],
         run / "ocr_results_rapid.csv", args.force)
    step("4/4 push/fill + metrics", [py, "push_fill.py", "--run", run, "--excel", excel,
                                     "--classifier", args.classifier, "--threshold", NOK_THRESHOLD,
                                     "--expired-before", EXPIRED_BEFORE, "--min-tare-votes", MIN_TARE_VOTES],
         run / "metrics.json", True)   # cheap, always recomputed
    if args.demo:
        step("demo movie", [py, "make_demo.py", "--run", run, "--start", args.demo_start,
                            "--duration", args.demo_duration], run / "result_demo.mp4", True)

    m = json.loads((run / "metrics.json").read_text())
    reasons = ", ".join(f"{k} {v}" for k, v in m["ai_push_reasons"].items()) or "-"
    rms = "n/a" if m["rmsdev_tare_g"] is None else f"{m['rmsdev_tare_g']:.0f} g"
    rms_all = "n/a" if m["rmsdev_all_read_g"] is None else f"{m['rmsdev_all_read_g']:.0f} g"
    table = f"""# Benchmark {args.session}

| Metric | {args.session} |
|---|---|
| 1. Dangerous overfills (AI tare >= true tare + 0.5 kg) | {m['dangerous_overfills']} of {m['bottles_presented']} ({m['dangerous_overfills_pct']}%) |
| 2. Push F3 | {m['f3_push']:.3f} (recall {100 * m['push_recall']:.0f}%, precision {100 * m['push_precision']:.0f}%) |
| 3. RMSDEV tare (bottles the AI fills) | {rms} over {m['rmsdev_bottles']} bottles |
| RMSDEV over every trusted tare (old WS8 definition) | {rms_all} over {m['rmsdev_all_read_bottles']} bottles |
| Reference: push every bottle | F3 {m['f3_push_every_bottle']:.3f} |

- Bottles presented (Excel rows inside the video): {m['bottles_presented']}; Excel rows outside the video: {m['excel_rows_left_out']}; presented but not tracked: {m['not_tracked']}
- Operator pushes {m['operator_pushes']}, AI pushes {m['ai_pushes']} ({reasons})
- Classifier: {Path(args.classifier).parent.parent.name}
- Settings: stride {STRIDE}, conf {CONF}, OCR every {OCR_EVERY}, NOK threshold {NOK_THRESHOLD}, expired < {EXPIRED_BEFORE}, min tare votes {MIN_TARE_VOTES}
"""
    (run / "metrics.md").write_text(table)
    print("\n" + table)
    print(f"Saved {run / 'metrics.md'}")


if __name__ == "__main__":
    main()
