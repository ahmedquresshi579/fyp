#!/usr/bin/env python3
"""
analyze_test.py - turns the logs from  `python3 main.py --test <light>`  into the tables for the report.

Usage:
    python3 analyze_test.py logs                 # every test_*.csv in the folder
    python3 analyze_test.py logs/test_dim_*.csv  # or chosen files
    python3 analyze_test.py logs --guard 0.8     # ignore the first 0.8 s after each cue

What is measured
- Positive class = PINCH (pen down).  The cue is the ground truth: what you were asked to do.
- The first GUARD seconds after every cue change are ignored (your own reaction time).
- Main result (end to end) = the final pen_down state of the app, all frames.
- Also reported: the raw pinch before the debounce, and pen_down only on frames where the hand was found.
Only the Python standard library is needed.
"""

import argparse
import csv
import glob
import os
import statistics
import sys


# ---------------------------------------------------------------- loading

def load(path):
    rows = []

    with open(path, newline="", encoding="utf-8") as file:
        for r in csv.DictReader(file):
            rows.append({
                "t": float(r["t"]),
                "light": r["light"],
                "cue": r["cue"],
                "age": float(r["cue_age"]),
                "hand": int(r["hand_found"]),
                "ratio": float(r["pinch_ratio"]) if r["pinch_ratio"] != "" else None,
                "pinching": int(r["pinching"]),
                "pen": int(r["pen_down"]),
                "cap_fps": float(r["capture_fps"]),
                "mp_ms": float(r["mediapipe_ms"]),
            })

    return rows


# ---------------------------------------------------------------- maths

def safe_div(a, b):
    return a / b if b else float("nan")


def percentile(values, p):
    if not values:
        return float("nan")

    ordered = sorted(values)
    k = (len(ordered) - 1) * p / 100.0
    low = int(k)
    high = min(low + 1, len(ordered) - 1)

    return ordered[low] + (ordered[high] - ordered[low]) * (k - low)


def scores(tp, fp, fn, tn):
    precision = safe_div(tp, tp + fp)
    recall = safe_div(tp, tp + fn)

    def fbeta(beta):
        b2 = beta * beta
        denominator = b2 * precision + recall

        if precision != precision or recall != recall or denominator == 0:
            return float("nan")

        return (1 + b2) * precision * recall / denominator

    return {
        "precision": precision,
        "recall": recall,
        "f1": fbeta(1),
        "f2": fbeta(2),
        "accuracy": safe_div(tp + tn, tp + fp + fn + tn),
        "specificity": safe_div(tn, tn + fp),
    }


def new_acc():
    return {
        "frames": 0, "seconds": 0.0, "hand": 0, "hand_frames": 0, "pre_frames": 0, "lost_events": 0,
        "e2e": [0, 0, 0, 0], "raw": [0, 0, 0, 0], "hand_only": [0, 0, 0, 0],
        "stable_seconds": 0.0, "breaks": 0, "stray": 0,
        "missed": 0, "segments": 0,
        "cap_fps": [], "mp_ms": [], "resp_pinch": [], "resp_open": [],
        "late": 0, "pinch_cues": 0, "ratio_pinch": [], "ratio_open": [],
        "files": 0,
    }


def add_confusion(counts, cue, predicted):
    """counts = [TP, FP, FN, TN]"""
    if cue == "pinch":
        counts[0 if predicted else 2] += 1
    else:
        counts[1 if predicted else 3] += 1


# ---------------------------------------------------------------- one file

def analyze_rows(rows, guard, acc):
    if len(rows) < 2:
        return

    acc["files"] += 1
    acc["frames"] += len(rows)
    acc["seconds"] += rows[-1]["t"] - rows[0]["t"]

    # The hand-found rate starts counting when the hand first appears (before that you were still
    # getting ready, so those frames say nothing about the tracking).
    first = next((i for i, r in enumerate(rows) if r["hand"]), None)

    if first is None:
        acc["pre_frames"] += len(rows)
    else:
        acc["pre_frames"] += first
        acc["hand_frames"] += len(rows) - first
        acc["hand"] += sum(r["hand"] for r in rows[first:])

    acc["cap_fps"] += [r["cap_fps"] for r in rows]
    acc["mp_ms"] += [r["mp_ms"] for r in rows if r["hand"]]

    # tracking drop-outs (hand found -> hand lost)
    for previous, current in zip(rows, rows[1:]):
        if previous["hand"] and not current["hand"]:
            acc["lost_events"] += 1

    # confusion matrices on the frames after the guard time
    for r in rows:
        if r["age"] < guard or r["cue"] not in ("pinch", "open"):
            continue

        if r["hand"] and r["ratio"] is not None:
            (acc["ratio_pinch"] if r["cue"] == "pinch" else acc["ratio_open"]).append(r["ratio"])

        add_confusion(acc["e2e"], r["cue"], r["pen"])
        add_confusion(acc["raw"], r["cue"], r["pinching"])

        if r["hand"]:
            add_confusion(acc["hand_only"], r["cue"], r["pen"])

    # group the frames into cue segments
    groups = []

    for r in rows:
        if not groups or groups[-1][0]["cue"] != r["cue"]:
            groups.append([])

        groups[-1].append(r)

    for group in groups:
        cue = group[0]["cue"]
        target = 1 if cue == "pinch" else 0

        if cue not in ("pinch", "open"):
            continue

        acc["segments"] += 1

        # response time: from the cue until the app reaches the wanted state (includes human reaction)
        reached = next((r for r in group if r["pen"] == target), None)

        if cue == "pinch":
            acc["pinch_cues"] += 1

            if reached is None or reached["age"] > guard:
                acc["late"] += 1                 # the pen came down later than the ignore window

        if reached is None:
            acc["missed"] += 1
        elif cue == "pinch":
            acc["resp_pinch"].append(reached["age"])
        else:
            acc["resp_open"].append(reached["age"])

        # stability inside the stable part of the segment
        stable = [r for r in group if r["age"] >= guard]

        if len(stable) >= 2:
            acc["stable_seconds"] += stable[-1]["t"] - stable[0]["t"]

            for previous, current in zip(stable, stable[1:]):
                if cue == "pinch" and previous["pen"] == 1 and current["pen"] == 0:
                    acc["breaks"] += 1          # a stroke would break
                if cue == "open" and previous["pen"] == 0 and current["pen"] == 1:
                    acc["stray"] += 1           # a stray stroke would start


# ---------------------------------------------------------------- printing

def fmt(value, digits=3):
    if value != value:                        # NaN
        return "n/a"

    return f"{value:.{digits}f}"


def matrix_text(counts):
    tp, fp, fn, tn = counts

    return (
        "                 detected DOWN   detected UP\\n"
        f"  cue PINCH      TP = {tp:<8}    FN = {fn}\\n"
        f"  cue OPEN       FP = {fp:<8}    TN = {tn}"
    ).replace("\\n", "\n")


def summarize(label, acc, guard):
    duration = acc["seconds"]
    minutes = duration / 60.0
    stable_minutes = acc["stable_seconds"] / 60.0

    e2e = scores(*acc["e2e"])
    raw = scores(*acc["raw"])
    hand_only = scores(*acc["hand_only"])

    return {
        "light": label,
        "files": acc["files"],
        "frames": acc["frames"],
        "seconds": duration,
        "hand_rate": safe_div(acc["hand"], acc["hand_frames"]),
        "pre_frames": acc["pre_frames"],
        "proc_fps": safe_div(acc["frames"], duration),
        "cap_fps": statistics.median(acc["cap_fps"]) if acc["cap_fps"] else float("nan"),
        "mp_median": statistics.median(acc["mp_ms"]) if acc["mp_ms"] else float("nan"),
        "mp_p95": percentile(acc["mp_ms"], 95),
        "lost_per_min": safe_div(acc["lost_events"], minutes),
        "e2e": e2e, "raw": raw, "hand_only": hand_only,
        "e2e_counts": acc["e2e"], "raw_counts": acc["raw"], "hand_only_counts": acc["hand_only"],
        "breaks_per_min": safe_div(acc["breaks"], stable_minutes),
        "stray_per_min": safe_div(acc["stray"], stable_minutes),
        "missed": acc["missed"], "segments": acc["segments"],
        "resp_pinch": statistics.median(acc["resp_pinch"]) if acc["resp_pinch"] else float("nan"),
        "resp_open": statistics.median(acc["resp_open"]) if acc["resp_open"] else float("nan"),
        "guard": guard,
        "late": acc["late"], "pinch_cues": acc["pinch_cues"],
        "ratio_pinch_med": statistics.median(acc["ratio_pinch"]) if acc["ratio_pinch"] else float("nan"),
        "ratio_pinch_p90": percentile(acc["ratio_pinch"], 90),
        "ratio_open_p10": percentile(acc["ratio_open"], 10),
    }


def print_report(summary):
    e = summary["e2e"]

    print("=" * 72)
    print(f"LIGHT: {summary['light']}    files: {summary['files']}    frames: {summary['frames']}    "
          f"time: {summary['seconds']:.0f} s    guard: {summary['guard']} s")
    print("-" * 72)
    print(f"Hand found in {fmt(summary['hand_rate'] * 100, 1)} % of the frames after it first appeared   "
          f"(tracking drop-outs: {fmt(summary['lost_per_min'], 1)} per minute; "
          f"{summary['pre_frames']} frames before the hand appeared were ignored)")
    print(f"Processed FPS: {fmt(summary['proc_fps'], 1)}   camera FPS (median): {fmt(summary['cap_fps'], 1)}   "
          f"MediaPipe per frame: median {fmt(summary['mp_median'], 1)} ms, 95th percentile {fmt(summary['mp_p95'], 1)} ms")
    print()
    print("PEN DOWN / UP (end to end, positive class = pinch)")
    print(matrix_text(summary["e2e_counts"]))
    print(f"  precision {fmt(e['precision'])}   recall {fmt(e['recall'])}   F1 {fmt(e['f1'])}   "
          f"F2 {fmt(e['f2'])}   accuracy {fmt(e['accuracy'])}   specificity {fmt(e['specificity'])}")
    r = summary["raw"]
    print(f"  without the debounce (raw pinch):      precision {fmt(r['precision'])}   recall {fmt(r['recall'])}   F1 {fmt(r['f1'])}")
    h = summary["hand_only"]
    print(f"  only frames with the hand found:       precision {fmt(h['precision'])}   recall {fmt(h['recall'])}   F1 {fmt(h['f1'])}")
    print()
    print(f"Stability: {fmt(summary['breaks_per_min'], 1)} stroke breaks per minute while pinching, "
          f"{fmt(summary['stray_per_min'], 1)} stray strokes per minute while open")
    print(f"Pinch ratio (thumb-index distance / hand size): while pinching median {fmt(summary['ratio_pinch_med'])}, "
          f"90th percentile {fmt(summary['ratio_pinch_p90'])}; open hand 10th percentile {fmt(summary['ratio_open_p10'])}")
    print(f"Late pen-down (slower than the {summary['guard']} s ignore window): {summary['late']} of {summary['pinch_cues']} pinch cues "
          f"(the pen start threshold is the pinch ratio the app needs to reach, 0.16 by default)")
    print(f"Cues never reached: {summary['missed']} of {summary['segments']}   "
          f"median time to react: pen down {fmt(summary['resp_pinch'], 2)} s, pen up {fmt(summary['resp_open'], 2)} s "
          f"(includes your own reaction time)")


def markdown_table(summaries):
    header = (
        "| Light | Frames | Hand found % | Proc. FPS | MediaPipe ms (median) | "
        "Precision | Recall | F1 | F2 | Accuracy | Stroke breaks/min | Stray strokes/min | "
        "Pinch ratio p90 | Late pen-downs |\n"
        "|---|---|---|---|---|---|---|---|---|---|---|---|---|---|\n"
    )

    lines = []

    for s in summaries:
        e = s["e2e"]

        lines.append(
            f"| {s['light']} | {s['frames']} | {fmt(s['hand_rate'] * 100, 1)} | {fmt(s['proc_fps'], 1)} | "
            f"{fmt(s['mp_median'], 1)} | {fmt(e['precision'])} | {fmt(e['recall'])} | {fmt(e['f1'])} | "
            f"{fmt(e['f2'])} | {fmt(e['accuracy'])} | {fmt(s['breaks_per_min'], 1)} | {fmt(s['stray_per_min'], 1)} | "
            f"{fmt(s['ratio_pinch_p90'])} | {s['late']}/{s['pinch_cues']} |"
        )

    return header + "\n".join(lines) + "\n"


# ---------------------------------------------------------------- main

def collect_files(targets):
    files = []

    for target in targets:
        if os.path.isdir(target):
            files += sorted(glob.glob(os.path.join(target, "test_*.csv")))
        else:
            files += sorted(glob.glob(target))

    return files


def main():
    parser = argparse.ArgumentParser(description="Analyze the pinch tests logged by main.py --test")
    parser.add_argument("targets", nargs="+", help="a logs folder, or CSV files")
    parser.add_argument("--guard", type=float, default=0.6,
                        help="seconds to ignore after each cue change (your reaction time), default 0.6")
    parser.add_argument("--out", default=None, help="folder for the summary files (default: the logs folder)")
    args = parser.parse_args()

    files = collect_files(args.targets)

    if not files:
        print("No test_*.csv files found.")
        sys.exit(1)

    by_light = {}

    for path in files:
        rows = load(path)

        if not rows:
            continue

        label = rows[0]["light"]
        analyze_rows(rows, args.guard, by_light.setdefault(label, new_acc()))

    summaries = [summarize(label, acc, args.guard) for label, acc in sorted(by_light.items())]

    for summary in summaries:
        print_report(summary)

    table = markdown_table(summaries)

    print("=" * 72)
    print("TABLE FOR THE REPORT (copy into Word / Markdown)\n")
    print(table)

    out_dir = args.out or (args.targets[0] if os.path.isdir(args.targets[0]) else os.path.dirname(files[0]) or ".")

    with open(os.path.join(out_dir, "results_summary.md"), "w", encoding="utf-8") as file:
        file.write(table)

    with open(os.path.join(out_dir, "results_summary.csv"), "w", newline="", encoding="utf-8") as file:
        writer = csv.writer(file)
        writer.writerow(["light", "frames", "hand_found_pct", "proc_fps", "camera_fps", "mediapipe_ms_median",
                         "mediapipe_ms_p95", "tp", "fp", "fn", "tn", "precision", "recall", "f1", "f2",
                         "accuracy", "specificity", "stroke_breaks_per_min", "stray_strokes_per_min",
                         "cues_missed", "cues_total", "guard_s", "pinch_ratio_median", "pinch_ratio_p90",
                         "open_ratio_p10", "late_pen_downs", "pinch_cues"])

        for s in summaries:
            tp, fp, fn, tn = s["e2e_counts"]
            e = s["e2e"]

            writer.writerow([
                s["light"], s["frames"], round(s["hand_rate"] * 100, 2), round(s["proc_fps"], 2),
                round(s["cap_fps"], 2), round(s["mp_median"], 2), round(s["mp_p95"], 2),
                tp, fp, fn, tn,
                round(e["precision"], 4), round(e["recall"], 4), round(e["f1"], 4), round(e["f2"], 4),
                round(e["accuracy"], 4), round(e["specificity"], 4),
                round(s["breaks_per_min"], 2), round(s["stray_per_min"], 2),
                s["missed"], s["segments"], s["guard"],
                round(s["ratio_pinch_med"], 4), round(s["ratio_pinch_p90"], 4), round(s["ratio_open_p10"], 4),
                s["late"], s["pinch_cues"],
            ])

    print(f"Saved {os.path.join(out_dir, 'results_summary.md')} and results_summary.csv")


if __name__ == "__main__":
    main()