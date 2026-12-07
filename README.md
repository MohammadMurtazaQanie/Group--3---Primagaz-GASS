# Primagaz GASS: AI push/fill decision for gas bottles

**Group 3, "Inspectra"** (Mohammad Murtaza Qanie, Florian Braùn), AI Applications, UCLL 2026-27.

At a Primagaz filling station, bottles pass three cameras on a conveyor. An operator decides for every
bottle whether it may be **filled** or must be **pushed** off the line: it is damaged, its
re-certification year has expired, or its tare (empty weight) can't be read. The filling machine needs the
tare to know how much gas to add, so a wrong tare means a wrong fill.

This repo tries to make that decision with cameras instead, and scores it against the operator with the
three benchmark metrics from the course:

1. **Dangerous overfills**: bottles the AI fills while its tare is ≥ 0.5 kg above the true tare
   (% of all bottles presented). This is the one that really matters: lower is better.
2. **Push F3**: F-beta (β = 3) of the push decision against the operator. Push is the positive class.
3. **RMSDEV tare** (g): root-mean-square error of the AI tare on the bottles the AI fills.

## Results

| Session | Role | Dangerous overfills | Push F3 | RMSDEV tare | Report |
|---|---|---|---|---|---|
| 13_44 | development (seen) | 0 / 150 (0 %) | 0.446 (recall 7/7, precision 7/94) | 15 g ¹ | WS8 |
| 13_32, frozen code | **test (unseen)** | 8 / 112 (7.1 %) | 0.435 (recall 8/11, precision 8/85) | 3469 g | final report |
| 13_32, bugs fixed ² | test | 0 / 120 (0 %) | 0.331 (recall 6/11, precision 6/82) | 1142 g ³ (38 filled bottles) | final report |
| *push every bottle* | reference | 0 % | 0.33 (13_44), 0.502 (13_32) | n/a | |

¹ The WS8 RMSDEV was over every bottle with a trusted tare. After the WS9 feedback, `push_fill.py` now
computes it over the bottles the AI fills, and still prints the old number for comparison.

² 13_32 is the test set and no setting or threshold was changed for it. The first 13_32 run (frozen
13_44 code) exposed three bugs, fixed before the final run in commit 0fd64c4 (issues #12, #13): the camera offset was one
bottle off (152 bottles instead of 117, only 81 seen by all three cameras), a re-run kept the crops of
the previous run, and linking by order shifted after one extra bottle. Because these bugs were found on
13_32, the second row is optimistic and the frozen row is the blind result. The sticker filter for
10.5 / 12.5 kg (issue #6) was checked on 13_44, 14_43 and 14_55 only. Both runs used classifier v1.

On 13_32 we track 117 of the 120 bottles (116 seen by all three cameras). 5 Excel rows have no tracked
bottle; they count as pushed. 5 of the 11 operator pushes have a readable, valid year and tare and look
fine, so our rules do not push them: that is why F3 is below the "push every bottle" reference.

³ From bottle 73 on, the Excel link is still one row off (issue #8): before that, 34 of 38 tares we
read match the Excel; after it 1 of 22 do, and 26 of 27 match the row before. Most of this RMSDEV is
that scoring error, not the OCR.

## How it works

```
3 videos ──► detect + track per camera ──► synchronise cameras ──► one global ID per bottle
             (YOLO11n station_v1,            (offset with the most      │
              ByteTrack, every 3rd frame)     matching passings)        ├─► OK/NOK classifier (YOLO11n-cls)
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

Linking (step 2) is only needed for evaluation. It aligns the sequence of bottle colours (black / cyan)
with the Excel rows, so a missed or extra bottle usually does not shift every later pair. It ignores the
Excel clock, which jumps in some sessions. Every Excel row counts as presented. A long run of
same-coloured bottles can still shift the rest by one row (issue #8), so check the tares of linked pairs.

## Reproduce the results

### 1. Environment

```bash
git clone https://github.com/MohammadMurtazaQanie/Group--3---Primagaz-GASS.git
cd Group--3---Primagaz-GASS
bash setup_mac.sh            # makes .venv and installs requirements.txt
source .venv/bin/activate
```

You need Python 3.10–3.12: `rapidocr_onnxruntime` has no build for 3.13 yet. `setup_mac.sh` looks for
one and installs 3.12 with Homebrew if it can't find it. On Linux or Windows, make a 3.12 venv yourself
and run `pip install -r requirements.txt`.

We worked on Apple-silicon Macs. The scripts use the GPU (`mps`) when there is one, otherwise the CPU.
One session (three videos of about 11 min) takes roughly 20 min on an M1/M2, plus 4 min for the movie.

### 2. Data (not in git: NDA)

Download a session from the course AWS bucket and put it in a folder named after the session, next to
the scripts. For the test video that looks like this:

```
13_32/
  13_32_test_front_cropped.mp4
  13_32_test_back_left_cropped.mp4
  13_32_test_back_right_cropped.mp4
  13_32_test_ground_truth_ai_applications.xlsx
```

Other file names are fine if there is exactly one `*front*.mp4`, `*back_left*.mp4`, `*back_right*.mp4`
and `*.xlsx`. If not, pass `--front/--back_left/--back_right/--excel`, or `--data-dir` if
the folder is somewhere else. Session folders are in `.gitignore`, so they can't end up on GitHub.

### 3. Models

| Model | Path | In git? |
|---|---|---|
| Bottle detector | `runs/detect/station_v1/weights/best.pt` | yes |
| OK/NOK classifier v1 (used for all results above) | `runs/classify/bottle_cls_v1/weights/best.pt` | yes |
| OK/NOK classifier v2 (rebuilt backup) | `runs/classify/bottle_cls_v2/weights/best.pt` | yes |

All numbers above were made with `bottle_cls_v1` (WS5). Its weights used to be git-ignored, so for a
while they only lived on one laptop (issue #9); they're in the repo now. Before we got them back we
rebuilt the classifier as `bottle_cls_v2` from the course image set (`ai_applications_set_1`, ok/nok
crops + plant photos), and kept it as a documented backup:

```bash
python train_cls_set1.py --images /path/to/classification   # the folder holding ai_applications_set_1/
```

It leaves out every 13_32 crop (test set), keeps all crops of one bottle in the same split, and writes
`runs/classify/bottle_cls_v2/val_report.json`. On its validation bottles it catches 23 of 33 NOK
crops and pushes none of the 180 good ones. `run_benchmark.py` uses v1 (so a fresh clone gives our
numbers) and only falls back to v2 if v1 is missing; `metrics.md` says which one it used.

### 4. Run

```bash
python run_benchmark.py --session 13_32 --demo                  # metrics + full result movie
python run_benchmark.py --session 13_44                         # re-runs the dev video
python run_benchmark.py --session 13_32 --demo --demo-start 120 --demo-duration 90   # short clip
```

Steps whose output already exists are skipped, so a second run only recomputes the metrics (add
`--force` to redo everything). The run prints and saves `runs/sync/13_32/metrics.md`.

13_44 won't give exactly the WS8 numbers anymore: the camera sync and the Excel linking changed since
then (see the footnotes above). The WS8 run is commit 37d8838 if you want to check it out.

## Retraining the models

None of the models ever saw 13_32. The detector and classifier v1 were trained on 14_55 and 14_43;
classifier v2 on the course image set (mostly 14_55, plus 14_43, 14_32, a few 13_44 crops and the
plant photos, with the 13_32 crops removed).

- **Detector**: `extract_frames.py` takes frames from 14_55/14_43; we labelled them in CVAT (export in
  `task_*`), then `prepare_station_dataset.py` (14_55 = train/val, 14_43 = test) and `train_station.py`
  (fine-tunes the general detector `gas_bottles_e100`, 60 epochs).
- **OK/NOK classifier v2** (current): `train_cls_set1.py`, see "Models" above.
- **OK/NOK classifier v1** (WS5): first run steps 1-2 on 14_55 and 14_43 (into `runs/sync/full_<session>`), then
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

- **Too many pushes** (#4, #7). Every unread year becomes a push. On 13_32 that's 51 of our 82
  pushes, and 21 more are a tare we don't trust. The system is safe (no dangerous fills after the sync
  fix) but on 13_32 it scores below simply pushing every bottle (F3 0.33 vs 0.50).
- **Heavy bottles (14-17 kg)** have their tare read far less often than 10-11 kg bottles (#5).
- **Net-weight stickers** ("10.5 kg", "12.5 kg") can still be read as a tare (#6). There's a filter now,
  but it's a rule of thumb.
- **Operator pushes we can't explain** (#14). On 13_32, 5 of the 11 operator pushes have a valid year and
  tare and look fine on video. Question for Primagaz.
- **Evaluation linking** (#8) uses the colour sequence now, but a long run of black bottles can still
  hide a one-bottle shift (end of 13_32).

## Data and licences

The Primagaz videos, Excel files, plant photos and any frames taken from them are under NDA and are
never committed. That includes the YOLO batch previews of the station detector
(`runs/detect/station_v1*/*batch*.jpg`), which show real station footage; they're in `.gitignore`. The stock
video used in WS2 (`gettyimages-*.mp4`, `bottle_video.mp4`) has no publishing licence and must not be
used in a public demo, so neither the video nor frames from it are in the repo.
