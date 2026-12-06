# Primagaz GASS: AI push/fill decision for gas bottles

**Group 3, "Inspectra"** (Mohammad Murtaza Qanie, Florian Braùn), AI Applications, UCLL 2026-27.

At a Primagaz filling station, bottles pass three cameras on a conveyor. An operator decides for every
bottle whether it may be **filled** or must be **pushed** off the line: it is damaged, its
re-certification year has expired, or its tare (empty weight) can't be read. The filling machine needs the
tare to know how much gas to add, so a wrong tare means a wrong fill.

This repository replaces that decision with a vision pipeline and measures it against the operator,
using the three benchmark metrics from the course:

1. **Dangerous overfills**: bottles the AI fills while its tare is ≥ 0.5 kg above the true tare
   (% of all bottles presented). Lower is better, and this metric matters most.
2. **Push F3**: F-beta (β = 3) of the push decision against the operator. Push is the positive class.
3. **RMSDEV tare** (g): root-mean-square error of the AI tare on the bottles the AI fills.

## Results

| Session | Role | Dangerous overfills | Push F3 | RMSDEV tare | Report |
|---|---|---|---|---|---|
| 13_44 | development (seen) | 0 / 150 (0 %) | 0.446 (recall 7/7, precision 7/94) | 15 g ¹ | WS8 |
| 13_32, frozen code | **test (unseen)** | 8 / 112 (7.1 %) | 0.435 (recall 8/11, precision 8/85) | 3469 g | final report |
| 13_32, sync bug fixed ² | test | 0 / 120 (0 %) | 0.331 (recall 6/11, precision 6/82) | 1142 g ³ | final report |
| *push every bottle* | reference | 0 % | 0.33 (13_44), 0.50 (13_32) | n/a | |

¹ The WS8 RMSDEV was over every bottle with a trusted tare. After the WS9 feedback, `push_fill.py` now
computes it over the bottles the AI fills, and still prints the old number for comparison.

² The first 13_32 run used the frozen 13_44 code. Its camera sync broke (only 81 of 152 bottles were
seen by all three cameras), so we fixed the offset search in `track_sync.py`, cleared stale crops
between runs, linked to the Excel by colour order instead of by position and filtered 10.5/12.5 sticker
reads. Those fixes were made while looking at 13_32, so this row is optimistic; the frozen row is the
blind result. Both runs used classifier v1 and the same thresholds.

³ From bottle 73 on, the Excel link is one row off (issue #8): before that, 34 of 38 tares we read
match the Excel; after it 1 of 22 do, and 26 of 27 match the row before. Most of this RMSDEV is that
scoring error, not the OCR.

## How it works

```
3 videos ──► detect + track per camera ──► synchronise cameras ──► one global ID per bottle
             (YOLO11n station_v1,            (median offset of          │
              ByteTrack, every 3rd frame)     passing times)            ├─► OK/NOK classifier (YOLO11n-cls)
                                                                        ├─► OCR year + tare (RapidOCR,
                                                                        │   regex, vote over ~25 crops × 3 cams)
                                                                        ▼
                                  push if: visual NOK │ year < 2025 │ year unread │ tare read < 2×
                                  else fill with the OCR tare
```

| Step | Script | Output (in `runs/sync/<session>/`) |
|---|---|---|
| 1. Detect, track, sync | `track_sync.py` | `bottles.csv`, `tracks.csv`, `crops/`, `ocr_crops/` |
| 2. Link to the Excel ground truth | `link_labels.py --colour-only` | `linked_labels.csv` |
| 3. OCR year and tare | `ocr_bottles.py` | `ocr_results_rapid.csv` |
| 4. Push/fill + metrics | `push_fill.py` | `push_fill.csv`, `metrics.json` |
| 5. Result movie | `make_demo.py` | `result_demo.mp4` |
| All of the above | **`run_benchmark.py`** | + `metrics.md` |

Linking (step 2) is only needed for evaluation. It aligns the tracked bottles with the Excel rows on
their colour order (cyan/black), ignoring the Excel clock, which jumps in some sessions. A missed or
doubled bottle can still shift the rest by one row (issue #8), so check the tares of linked pairs.

## Reproduce the results

### 1. Environment

```bash
git clone https://github.com/MohammadMurtazaQanie/Group--3---Primagaz-GASS.git
cd Group--3---Primagaz-GASS
bash setup_mac.sh            # makes .venv and installs requirements.txt
source .venv/bin/activate
```

We developed on Apple-silicon Macs: the scripts use `mps` when it's available and the CPU otherwise.
A whole session (~3 × 9 min of video) takes about 15-25 min on an M1/M2.

### 2. Data (not in git: NDA)

Download a session from the course AWS bucket and put it in a folder named after the session:

```
13_32/
  13_32_front_cropped.mp4
  13_32_back_left_cropped.mp4
  13_32_back_right_cropped.mp4
  13_32_ground_truth_ai_app.xlsx
```

Other file names are fine if there is exactly one `*front*.mp4`, `*back_left*.mp4`, `*back_right*.mp4`
and `*.xlsx`. If there isn't, pass `--front/--back_left/--back_right/--excel`. Session folders are in
`.gitignore`.

### 3. Models

| Model | Path | In git? |
|---|---|---|
| Bottle detector | `runs/detect/station_v1/weights/best.pt` | yes |
| OK/NOK classifier | `runs/classify/bottle_cls_v2/weights/best.pt` | yes (rebuilt with `train_cls_set1.py`, see below). The 13_32 numbers above were made with v1, which only exists on one laptop |

The first classifier (`bottle_cls_v1`, WS5) was never committed and is lost (issue #9). `bottle_cls_v2`
is rebuilt from the course image set (`ai_applications_set_1`, ok/nok crops + plant photos):

```bash
python train_cls_set1.py --images /path/to/classification   # the folder holding ai_applications_set_1/
```

It leaves out every 13_32 crop (test set), keeps all crops of one bottle in the same split, and saves
`runs/classify/bottle_cls_v2/val_report.json`. `run_benchmark.py` uses v1 if it exists, else v2.

### 4. Run

```bash
python run_benchmark.py --session 13_32 --demo                  # metrics + full result movie
python run_benchmark.py --session 13_44                         # reproduces the WS8 numbers
python run_benchmark.py --session 13_32 --demo --demo-start 120 --demo-duration 90   # short clip
```

Steps whose output already exists are skipped, so a second run only recomputes the metrics (add
`--force` to redo everything). The run prints and saves `runs/sync/13_32/metrics.md`.

## Retraining the models

The models were trained on 14_55 and 14_43, which are not used in the benchmark.

- **Detector**: `extract_frames.py` takes frames from 14_55/14_43; we labelled them in CVAT (export in
  `task_*`), then `prepare_station_dataset.py` (14_55 = train/val, 14_43 = test) and `train_station.py`
  (fine-tunes the general detector `gas_bottles_e100`, 60 epochs).
- **OK/NOK classifier v2** (current): `train_cls_set1.py`, see "Models" above.
- **OK/NOK classifier v1** (WS5, weights lost): first run steps 1-2 on 14_55 and 14_43 (into `runs/sync/full_<session>`), then
  `build_cls_dataset.py` (crops labelled with the Excel `classification`, plus the plant NOK photos;
  14_43 is held out as the test set), `train_cls.py`, `eval_cls.py`.
- **General detector** (WS2, Wikimedia images): `prepare_dataset.py`, `train_bottles.py`, `eval_test.py`.
  Details in `dataset/README.md` and `results_notes.md`.

## Repository map

| Path | What |
|---|---|
| `setup_mac.sh` | one-time environment setup |
| `run_benchmark.py`, `track_sync.py`, `link_labels.py`, `ocr_bottles.py`, `push_fill.py`, `make_demo.py` | current pipeline |
| `extract_frames.py`, `prepare_station_dataset.py`, `train_station.py` | station detector |
| `train_cls_set1.py` | OK/NOK classifier v2 (current) |
| `build_cls_dataset.py`, `train_cls.py`, `eval_cls.py` | OK/NOK classifier v1 (WS5) |
| `prepare_dataset.py`, `train_bottles.py`, `eval_test.py`, `dataset/`, `bottle_images/` | WS2 general detector (Wikimedia Commons images, credits in `bottle_images/SOURCES.md`) |
| `track_bottles.py`, `track_multivideo.py`, `detect.py`, `track.py` | early experiments (WS2/WS4), no longer used |
| `results_notes.md`, `report_figures/` | WS2 experiment log |

## Known weak spots

All open problems are GitHub issues:
[open issues](https://github.com/MohammadMurtazaQanie/Group--3---Primagaz-GASS/issues?q=is%3Aissue+is%3Aopen) ·
[closed issues](https://github.com/MohammadMurtazaQanie/Group--3---Primagaz-GASS/issues?q=is%3Aissue+is%3Aclosed).
The biggest are:

- **Too many pushes.** The year is not read on ~30 % of bottles, and every unread year becomes a push.
  On 13_44, 60 of the 94 AI pushes were "year not read". The system is safe (0 overfills) but only a bit
  better than pushing every bottle.
- **Heavy bottles (14-17 kg)** have their tare read far less often than 10-11 kg bottles.
- **Net-weight stickers** ("10.5 kg", "12.5 kg") can still be read as a tare.
- **Evaluation linking depends on order.** A missed or doubled bottle shifts every later pair (the WS8
  "off-by-four" bug).

## Data and licences

The Primagaz videos, Excel files and plant photos are under NDA and are never committed. The stock
video used in WS2 (`gettyimages-*.mp4`, `bottle_video.mp4`) has no publishing licence and must not be
used in a public demo.
