import argparse
from pathlib import Path

import pandas as pd


def number(value):
    text = str(value).replace("?", "").strip()
    try:
        x = float(text)
    except ValueError:
        return None
    return x if 5 < x < 30 else None


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--run", required=True, help="folder with crops/, linked_labels.csv and ocr_results_*.csv")
    parser.add_argument("--excel", required=True, help="ground-truth Excel of the same session")
    parser.add_argument("--classifier", default="runs/classify/bottle_cls_v1/weights/best.pt")
    parser.add_argument("--threshold", type=float, default=0.5)
    parser.add_argument("--engine", default="rapid")
    parser.add_argument("--expired-before", type=int, default=2025, help="a year below this means push")
    parser.add_argument("--min-tare-votes", type=int, default=2, help="a tare read fewer times than this is not trusted")
    args = parser.parse_args()

    from ultralytics import YOLO

    run = Path(args.run)
    ocr = pd.read_csv(run / f"ocr_results_{args.engine}.csv")
    classifier = YOLO(args.classifier)
    nok_index = [k for k, v in classifier.names.items() if v == "nok"][0]

    ai = {}
    for _, r in ocr.iterrows():
        scores = [float(classifier.predict(str(p), imgsz=224, verbose=False)[0].probs.data[nok_index])
                  for p in sorted((run / "crops").glob(f"bottle{int(r.global_id):04d}_*.jpg"))]
        tare = r.tare_ocr if pd.notna(r.tare_ocr) and r.tare_votes >= args.min_tare_votes else None
        if scores and max(scores) >= args.threshold:
            reason = "visual NOK"
        elif pd.isna(r.year_ocr):
            reason = "year not read"
        elif int(r.year_ocr) < args.expired_before:
            reason = "expired"
        elif tare is None:
            reason = "tare not read"
        else:
            reason = ""
        ai[int(r.excel_id)] = (int(r.global_id), "push" if reason else "fill", reason, tare)

    excel = pd.read_excel(args.excel).dropna(subset=["id"])
    seen = excel[excel.id.isin(list(ai))].Time
    seen = seen[seen.dt.year > 2000]
    valid = excel.Time.notna() & (excel.Time.dt.year > 2000)
    in_video = ~valid | excel.Time.between(seen.min() - pd.Timedelta(seconds=60), seen.max() + pd.Timedelta(seconds=60))
    if (~in_video).sum():
        print(f"Excel rows outside the video, left out: {(~in_video).sum()} (ids {excel[~in_video].id.astype(int).tolist()})")
    excel = excel[in_video]
    rows = []
    for _, e in excel.iterrows():
        gid, decision, reason, tare = ai.get(int(e.id), (None, "push", "not tracked", None))
        rows.append({"excel_id": int(e.id), "global_id": gid,
                     "operator": "push" if e.Primagaz_status == "NOK" else "fill",
                     "ai": decision, "reason": reason, "ai_tare": tare,
                     "true_tare": number(e.tarra) or number(e.Pr_Tare_KG)})
    out = pd.DataFrame(rows)
    out.to_csv(run / "push_fill.csv", index=False)

    op, me = out.operator == "push", out.ai == "push"
    tp, fp, fn = (op & me).sum(), (~op & me).sum(), (op & ~me).sum()
    recall = tp / (tp + fn) if tp + fn else 0
    precision = tp / (tp + fp) if tp + fp else 0
    f3 = 10 * precision * recall / (9 * precision + recall) if precision + recall else 0

    filled = out[~me & out.ai_tare.notna() & out.true_tare.notna()]
    dangerous = int(((filled.ai_tare - filled.true_tare) >= 0.5).sum())
    read = out[out.ai_tare.notna() & out.true_tare.notna()]
    rmse = (((read.ai_tare - read.true_tare) ** 2).mean()) ** 0.5 * 1000 if len(read) else float("nan")

    print(f"Bottles presented: {len(out)}   pushed by operator: {op.sum()}   pushed by AI: {me.sum()}")
    print("AI push reasons:", out[me].reason.value_counts().to_dict())
    print(f"Push recall {100 * recall:.0f}% ({tp}/{tp + fn})   precision {100 * precision:.0f}% ({tp}/{tp + fp})")
    print()
    print(f"1. Dangerously overfilled bottles: {dangerous} of {len(out)} = {100 * dangerous / len(out):.1f}%")
    print(f"2. Push F3: {f3:.3f}")
    print(f"3. RMSDEV tare: {rmse:.0f} g  (over {len(read)} bottles with a trusted tare)")
    print(f"Saved {run / 'push_fill.csv'}")


if __name__ == "__main__":
    main()
