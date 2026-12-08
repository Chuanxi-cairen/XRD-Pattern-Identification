"""Compute Top-1/3/5 accuracy for one model, using test_trained_model as the engine.

This script only *evaluates*; the inference code lives in ``test_trained_model.py``
and is imported, so predictions and metrics always share one implementation.

Truth can come from two places:

  --truth <csv>        columns ``file,class`` (extra columns ignored). ``file`` must
                       match the sample name reported by the inference step, i.e.
                       ``RRUFF_CaTiO3_1.npy`` for a single spectrum, or
                       ``impurgen__p07_r13.npy`` for a stacked array.
  --truth-from-meta <json>
                       ``impurgen_meta.json``; classes are taken per pattern index,
                       so every ``<stem>__pNN_rMM`` sample of pattern NN inherits the
                       class of ``meta[NN-1]``. Use this with ``impurgen.npy``.

Examples
  python compute_metrics.py --model o84 --truth truth.csv
  python compute_metrics.py --model o84 --truth truth.csv --no-constraint
  python compute_metrics.py --model o84 --data-dir ~/XRD/impur_out \
      --truth-from-meta ~/XRD/impur_out/impurgen8_meta.json

Outputs ``metrics.csv`` (one row per spectrum) and prints the summary.
"""

import argparse
import csv
import json
import os
import re
import sys

import torch

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
if SCRIPT_DIR not in sys.path:
    sys.path.insert(0, SCRIPT_DIR)

import test_trained_model as ttm


def load_truth_csv(path):
    truth = {}
    with open(path, encoding="utf-8-sig") as fh:
        for row in csv.DictReader(fh):
            f = (row.get("file") or "").strip()
            c = (row.get("class") or "").strip()
            if f and c:
                truth[f] = c
    if not truth:
        raise SystemExit("no valid rows in truth csv: %s" % path)
    return truth


def load_truth_from_meta(path, n_patterns=None):
    """Return a callable: sample name -> class string, using the meta list order."""
    meta = json.load(open(path, encoding="utf-8"))
    classes = []
    for m in meta:
        c = m.get("class")
        if not c:
            stem = m["file"].replace(".npy", "").split("_")
            c = "%s|%s" % (stem[0], stem[1])
        classes.append(c)

    def lookup(sample_name):
        m = re.match(r"^(.*)__p(\d+)_r(\d+)\.npy$", sample_name)
        if not m:
            return None
        idx = int(m.group(2)) - 1
        if idx < 0 or idx >= len(classes):
            return None
        return classes[idx]

    return lookup


def class_to_label(label_to_compound, cls):
    """Map a class string ('CaTiO3|62') to the model label index, if present."""
    candidates = [cls, cls.replace("|", "_"), cls.split("|")[0]]
    for key, val in label_to_compound.items():
        if val in candidates:
            return key
    for key, val in label_to_compound.items():
        if val.split("|")[0] == cls.split("|")[0]:
            return key
    return None


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="o84", help="model key, see test_trained_model.MODEL_CONFIGS")
    ap.add_argument("--data-dir", default=os.path.join(SCRIPT_DIR, "RRUFF_processed"))
    ap.add_argument("--truth", default=None, help="csv with columns file,class")
    ap.add_argument("--truth-from-meta", default=None, help="impurgen_meta.json (per-pattern classes)")
    ap.add_argument("--no-constraint", action="store_true", help="rank over the full label space")
    ap.add_argument("--topk", type=int, default=5)
    ap.add_argument("--out", default=None, help="output csv path")
    args = ap.parse_args()

    if not args.truth and not args.truth_from_meta:
        raise SystemExit("give --truth <csv> or --truth-from-meta <json>")

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Device: {device} | model: {args.model} | data: {args.data_dir}")

    results, info = ttm.run_folder(args.model, args.data_dir,
                                   use_element_constraint=not args.no_constraint,
                                   top_k=args.topk, device=device)
    label_to_compound = info["label_to_compound"]
    print(f"Samples: {info['n_samples']} from {info['n_files']} file(s) | classes: {info['n_phases']} | "
          f"candidates: {info['candidates']} | constraint: {'off' if args.no_constraint else 'on'}")

    truth_map = load_truth_csv(args.truth) if args.truth else None
    truth_fn = load_truth_from_meta(args.truth_from_meta) if args.truth_from_meta else None

    rows = []
    unknown_truth = 0
    truth_not_candidate = 0
    for r in results:
        name = r["file_name"]
        cls = truth_map.get(name) if truth_map else None
        if cls is None and truth_fn is not None:
            cls = truth_fn(name)
        if cls is None:
            unknown_truth += 1
            continue

        tlab = class_to_label(label_to_compound, cls)
        preds = [r.get(f"top{i}_label") for i in range(1, args.topk + 1)]
        if tlab is None:
            truth_not_candidate += 1
            rank = None
        else:
            rank = (preds.index(tlab) + 1) if tlab in preds else None

        rows.append({
            "file": name,
            "truth_class": cls,
            "top1_compound": r.get("top1_compound", ""),
            "top1_probability": r.get("top1_probability", ""),
            "rank": rank if rank is not None else "",
            "hit@1": int(rank == 1) if rank else 0,
            "hit@3": int(rank is not None and rank <= 3),
            "hit@5": int(rank is not None and rank <= 5),
        })

    scored = len(rows)
    if scored == 0:
        raise SystemExit("no sample could be matched to a truth value; check names in the truth file")

    t1 = sum(r["hit@1"] for r in rows) / scored
    t3 = sum(r["hit@3"] for r in rows) / scored
    t5 = sum(r["hit@5"] for r in rows) / scored

    print("\n%-30s %-12s %-14s %-6s" % ("file", "truth", "top-1", "rank"))
    for r in rows:
        print("%-30s %-12s %-14s %-6s" % (r["file"][:30], r["truth_class"], r["top1_compound"][:14],
                                          r["rank"] if r["rank"] != "" else ">%d" % args.topk))

    print("\nscored spectra      : %d" % scored)
    if unknown_truth:
        print("skipped (no truth)  : %d" % unknown_truth)
    if truth_not_candidate:
        print("truth not in cands  : %d" % truth_not_candidate)
    print("Top-1: %.4f (%d/%d)" % (t1, sum(r["hit@1"] for r in rows), scored))
    print("Top-3: %.4f (%d/%d)" % (t3, sum(r["hit@3"] for r in rows), scored))
    print("Top-5: %.4f (%d/%d)" % (t5, sum(r["hit@5"] for r in rows), scored))

    out = args.out or os.path.join(SCRIPT_DIR, "metrics.csv")
    with open(out, "w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=["file", "truth_class", "top1_compound", "top1_probability",
                                           "rank", "hit@1", "hit@3", "hit@5"])
        w.writeheader()
        for r in rows:
            w.writerow(r)
    print("\nwrote %s" % out)


if __name__ == "__main__":
    main()
