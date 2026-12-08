"""Inference script: classify XRD spectra with any of the seven trained models.

Loads a trained XRDNet checkpoint together with its label map, runs inference over
the spectra found in a folder, and writes the top-k predicted compounds to JSON
and CSV. This file does NOT compute any accuracy; use ``compute_metrics.py`` for
that (it imports this module).

``MODEL_KEY`` (or ``--model`` on the command line of compute_metrics.py) selects:

    mp177      Materials Project base model            177 classes
    icsd5203   ICSD transfer model                   5,203 classes
    cod2610    COD transfer model                    2,610 classes
    o84        Overlap-84, 100/cls, MP+ICSD+COD         84 classes
    o84_mp     Overlap-84-mp, 100/cls, MP only          84 classes
    o84_icsd   Overlap-84-icsd, 100/cls, ICSD only      84 classes
    o84_cod    Overlap-84-cod, 100/cls, COD only        84 classes

Legacy keys ``mp`` / ``icsd`` / ``cod`` / ``overlap`` are kept as aliases.

Input files
===========
Every ``*.npy`` in the input folder is read. Three layouts are accepted:

    (4501,) or (4501, 1) or (1, 4501, 1)   one spectrum, one prediction
    (N, 4501, 1)                           N spectra  -> N predictions
    (P, R, 4501)                           stacked run -> P*R predictions,
                                           named ``<stem>__p07_r13.npy``

The last form lets ``impurgen.npy`` (10 patterns x 50 impurity variants) be
predicted directly, without splitting it into hundreds of files.

Element constraint
==================
``USE_ELEMENT_CONSTRAINT`` reproduces the "Element" column of the benchmark
evaluation: a single, pattern-independent candidate set

    candidates = { classes whose element set is a subset of ALLOWED_ELEMENTS }

so the number of candidates only depends on the model's phase inventory
(6 for the 84-class models, 13 for mp177, 30 for cod2610, 166 for icsd5203).

Run from anywhere; all paths are resolved relative to this file.
"""

import os
import sys
import json
import glob
import re

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from torch.utils.data import DataLoader

# Resolve the repository root and add Model/ to sys.path so that the shared
# model definitions in basemodel.py can be imported regardless of the CWD.
SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
BASE_DIR = os.path.dirname(SCRIPT_DIR)
MODEL_DIR = os.path.join(BASE_DIR, "Model")
if MODEL_DIR not in sys.path:
    sys.path.insert(0, MODEL_DIR)

from basemodel import XRDNet, XRDDataset

# --------------------------------------------------------------------------
# Element prior -- MUST stay in sync with eval_selected_topk_v2.py
# --------------------------------------------------------------------------
ALLOWED_ELEMENTS = frozenset({"Ca", "Ti", "Mn", "Gd", "La", "Ni", "O"})

BASE_PARAMS_PATH = "Model/Checkpoints/basemodel_177.pth"

_O84 = {
    "label_map_path": "comp_label_map/o84_comp_labels.csv",
    "label_col": "label",
    "compound_col": "class_key",
    "n_phases": 84,
    "mask_mode": "flat",
}

MODEL_CONFIGS = {
    "mp177": {
        "checkpoint_path": "Model/Checkpoints/basemodel_177.pth",
        "label_map_path": "Clustering/compound_cluster_summary.csv",
        "label_col": "cluster_id",
        "compound_col": "Representative_Compound",
        "n_phases": 177,
        "mask_mode": "mp_fine",
    },
    "icsd5203": {
        "checkpoint_path": "Model/Checkpoints/icsd_5203.pth",
        "label_map_path": "comp_label_map/icsd_comp_labels.csv",
        "label_col": "class_index",
        "compound_col": "compound_name",
        "n_phases": 5203,
        "mask_mode": "flat",
    },
    "cod2610": {
        "checkpoint_path": "Model/Checkpoints/cod_2610.pth",
        "label_map_path": "comp_label_map/cod_comp_labels.csv",
        "label_col": "class_index",
        "compound_col": "compound_name",
        "n_phases": 2610,
        "mask_mode": "flat",
    },
    "o84": dict(_O84, checkpoint_path="Model/Checkpoints/o84.pth"),
    "o84_mp": dict(_O84, checkpoint_path="Model/Checkpoints/o84_mp.pth"),
    "o84_icsd": dict(_O84, checkpoint_path="Model/Checkpoints/o84_icsd.pth"),
    "o84_cod": dict(_O84, checkpoint_path="Model/Checkpoints/o84_cod.pth"),
}
# Legacy aliases so older invocations keep working.
MODEL_CONFIGS["mp"] = MODEL_CONFIGS["mp177"]
MODEL_CONFIGS["icsd"] = MODEL_CONFIGS["icsd5203"]
MODEL_CONFIGS["cod"] = MODEL_CONFIGS["cod2610"]
MODEL_CONFIGS["overlap"] = MODEL_CONFIGS["o84"]


def load_checkpoint_for_test(model: nn.Module, checkpoint_path: str):
    """Load model weights, preferring an exact match.

    Returns (missing, unexpected, used_strict). ``strict=True`` is tried first so
    that a renamed/renumbered layer cannot be silently skipped; on a mismatch the
    loader falls back to ``strict=False`` and reports what was dropped.
    """
    if not os.path.exists(checkpoint_path):
        raise FileNotFoundError(f"Checkpoint not found: {checkpoint_path}")

    state = torch.load(checkpoint_path, map_location="cpu")
    state_dict = state["model_state_dict"] if isinstance(state, dict) and "model_state_dict" in state else state
    try:
        model.load_state_dict(state_dict, strict=True)
        return [], [], True
    except RuntimeError as exc:
        print(f"Warning: strict load failed ({exc}); retrying with strict=False")
        missing, unexpected = model.load_state_dict(state_dict, strict=False)
        return list(missing), list(unexpected), False


def normalize_single_sample_shape(arr: np.ndarray) -> np.ndarray:
    """Normalize one sample to the expected shape (4501, 1)."""
    if arr.ndim == 3 and arr.shape == (1, 4501, 1):
        return arr[0]
    if arr.ndim == 2 and arr.shape == (4501, 1):
        return arr
    if arr.ndim == 1 and arr.shape[0] == 4501:
        return arr.reshape(4501, 1)
    raise ValueError(f"Unsupported sample shape: {arr.shape}")


def expand_sample_array(arr: np.ndarray, stem: str):
    """Turn one .npy array into a list of (name, (4501, 1) sample) pairs.

    Accepted layouts:
        (4501,), (4501,1), (1,4501,1)  -> one sample
        (N, 4501, 1)                   -> N samples
        (P, R, 4501)                   -> P*R samples, one per impurity variant
    """
    if arr.ndim == 3 and arr.shape[1] == 4501 and arr.shape[2] == 1:
        return [("%s__s%03d.npy" % (stem, i + 1), arr[i].reshape(4501, 1))
                for i in range(arr.shape[0])]
    if arr.ndim == 3 and arr.shape[2] == 4501:
        n_pat, n_rep = arr.shape[0], arr.shape[1]
        return [("%s__p%02d_r%02d.npy" % (stem, i + 1, j + 1), arr[i, j].reshape(4501, 1))
                for i in range(n_pat) for j in range(n_rep)]
    return [("%s.npy" % stem, normalize_single_sample_shape(arr))]


def load_rruff_folder_as_dataset(rruff_folder: str, n_phases: int):
    """Load all .npy spectra in a folder into an XRDDataset.

    Labels are dummy one-hot vectors used only to satisfy the XRDDataset
    signature; they are not used during inference.

    Returns (dataset, file_names, per_file_counts) where ``per_file_counts`` maps
    each source file to the number of samples it contributed.
    """
    npy_files = sorted(glob.glob(os.path.join(rruff_folder, "*.npy")))
    if not npy_files:
        raise FileNotFoundError(f"No .npy files found in: {rruff_folder}")

    samples = []
    file_names = []
    per_file_counts = {}
    for path in npy_files:
        stem = os.path.basename(path)[:-4]
        arr = np.load(path)
        expanded = expand_sample_array(arr, stem)
        per_file_counts[os.path.basename(path)] = len(expanded)
        for name, sample in expanded:
            samples.append(sample)
            file_names.append(name)

    samples = np.array(samples, dtype=np.float32)  # (N, 4501, 1)

    labels = np.zeros((len(samples), n_phases), dtype=np.float32)
    labels[:, 0] = 1.0

    return XRDDataset(samples, labels), file_names, per_file_counts


def load_label_to_compound_map(csv_path: str, label_col: str | None = None, compound_col: str | None = None):
    """Read a CSV and return a mapping ``{label_index: compound_name}``.

    When ``label_col`` / ``compound_col`` are not provided, the columns are
    guessed from their names (``label``/``index``/``id`` and
    ``compound``/``chem``/``name`` respectively).
    """
    if not os.path.exists(csv_path):
        raise FileNotFoundError(f"Label mapping CSV not found: {csv_path}")

    try:
        df = pd.read_csv(csv_path)
    except UnicodeDecodeError:
        df = pd.read_csv(csv_path, encoding="gbk")

    if df.shape[1] < 2:
        raise ValueError(f"CSV must have at least two columns: {csv_path}")

    if label_col is None or compound_col is None:
        auto_label_col = None
        auto_compound_col = None
        for col in df.columns:
            lower_col = str(col).lower()
            if auto_label_col is None and ("label" in lower_col or "index" in lower_col or lower_col == "id"):
                auto_label_col = col
            if auto_compound_col is None and ("compound" in lower_col or "chem" in lower_col or "name" in lower_col):
                auto_compound_col = col

        if label_col is None:
            label_col = auto_label_col if auto_label_col is not None else df.columns[0]
        if compound_col is None:
            compound_col = auto_compound_col if auto_compound_col is not None else df.columns[1]

    if label_col not in df.columns:
        raise ValueError(f"Label column not found: {label_col} in {csv_path}")
    if compound_col not in df.columns:
        raise ValueError(f"Compound column not found: {compound_col} in {csv_path}")

    mapping = {}
    for _, row in df.iterrows():
        try:
            label_idx = int(row[label_col])
            comp_name = str(row[compound_col]).strip()
            mapping[label_idx] = comp_name
        except Exception:
            continue

    if not mapping:
        raise ValueError(f"No valid label->compound rows parsed from: {csv_path}")

    return mapping


def parse_elements_from_formula(name: str):
    """Extract element symbols from a formula-like string.

    For an overlap class_key such as 'CaTiO3|62', keep only the compound side.
    """
    compound_part = str(name).split("|", 1)[0]
    return frozenset(re.findall(r"[A-Z][a-z]?", compound_part))


def build_candidate_mask(label_to_compound, n_classes: int, allowed_elements=ALLOWED_ELEMENTS):
    """Candidate mask for flat label maps: elements(compound) subset of allowed.

    Same rule (and therefore the same candidate count) as the "Element" column of
    the benchmark evaluation.
    """
    allowed = frozenset(allowed_elements)
    mask = np.zeros(n_classes, dtype=bool)
    for label_idx, comp_name in label_to_compound.items():
        if 0 <= label_idx < n_classes and parse_elements_from_formula(comp_name) <= allowed:
            mask[label_idx] = True

    if not mask.any():
        raise ValueError(
            f"Element constraint removed all {n_classes} classes. allowed_elements={sorted(allowed)}"
        )
    return mask


def build_candidate_mask_from_fine_table(csv_path: str, n_classes: int, allowed_elements=ALLOWED_ELEMENTS):
    """Candidate mask for the 177-class MP model.

    1) filter the fine-grained rows of the cluster table by the element prior;
    2) keep the coarse cluster ids they map to;
    3) return the mask plus the display name of each kept coarse label.
    """
    allowed = frozenset(allowed_elements)

    try:
        df = pd.read_csv(csv_path)
    except UnicodeDecodeError:
        df = pd.read_csv(csv_path, encoding="gbk")

    for col in ("Compound", "cluster_id", "Representative_Compound"):
        if col not in df.columns:
            raise ValueError(f"MP candidate mask requires column '{col}' in {csv_path}")

    mask = np.zeros(n_classes, dtype=bool)
    label_to_rep = {}
    for _, row in df.iterrows():
        fine_compound = str(row["Compound"]).strip()
        if not parse_elements_from_formula(fine_compound) <= allowed:
            continue
        try:
            coarse_label = int(row["cluster_id"])
        except Exception:
            continue
        if 0 <= coarse_label < n_classes:
            mask[coarse_label] = True
            if coarse_label not in label_to_rep:
                label_to_rep[coarse_label] = str(row["Representative_Compound"]).strip()

    if not mask.any():
        raise ValueError(
            f"Element constraint removed all {n_classes} MP clusters. allowed_elements={sorted(allowed)}"
        )
    return mask, label_to_rep


def apply_mask_to_logits(logits: torch.Tensor, mask_np):
    """Set disallowed class logits to a very small value."""
    if mask_np is None:
        return logits
    mask = torch.tensor(mask_np, device=logits.device, dtype=torch.bool)
    return logits.masked_fill(~mask.unsqueeze(0), -1e9)


def predict_compounds(model, loader, file_names, label_to_compound, device, top_k=5, mask_np=None):
    """Run inference and return top-k predicted compounds per sample.

    Predictions are ranked by softmax probability.
    """
    model.eval()

    results = []
    offset = 0

    with torch.no_grad():
        for x, _ in loader:
            x = x.to(device)
            logits = model(x)
            logits = apply_mask_to_logits(logits, mask_np)
            probs = torch.softmax(logits, dim=1)
            k = min(top_k, probs.size(1))
            topk_probs, topk_indices = torch.topk(probs, k=k, dim=1)
            topk_idx = topk_indices.cpu().numpy()
            topk_probs = topk_probs.cpu().numpy()

            for i in range(topk_idx.shape[0]):
                row = {"file_name": file_names[offset + i]}
                for rank in range(k):
                    idx = int(topk_idx[i, rank])
                    row[f"top{rank + 1}_label"] = idx
                    row[f"top{rank + 1}_compound"] = label_to_compound.get(idx, f"UNKNOWN_LABEL_{idx}")
                    row[f"top{rank + 1}_probability"] = float(topk_probs[i, rank])
                results.append(row)
            offset += topk_idx.shape[0]

    return results


def save_prediction_results(results, output_dir):
    """Write prediction results to JSON and CSV files, then return their paths."""
    os.makedirs(output_dir, exist_ok=True)

    json_path = os.path.join(output_dir, "predicted_compounds.json")
    with open(json_path, "w", encoding="utf-8") as f:
        json.dump(results, f, ensure_ascii=False, indent=2)

    csv_path = os.path.join(output_dir, "predicted_compounds.csv")
    with open(csv_path, "w", encoding="utf-8") as f:
        topk = 0
        if results:
            topk = len([k for k in results[0].keys() if k.startswith("top") and k.endswith("_label")])

        headers = ["file_name"]
        for rank in range(1, topk + 1):
            headers.extend([f"top{rank}_label", f"top{rank}_compound", f"top{rank}_probability"])

        f.write(",".join(headers) + "\n")
        for row in results:
            values = [str(row.get(h, "")).replace(",", " ") for h in headers]
            f.write(",".join(values) + "\n")

    return json_path, csv_path


# --------------------------------------------------------------------------
# Library entry points (used by compute_metrics.py)
# --------------------------------------------------------------------------
def load_model(model_key: str, device=None, use_element_constraint: bool = True):
    """Build a model and its label map; return (model, label_to_compound, mask, info)."""
    if model_key not in MODEL_CONFIGS:
        raise ValueError(f"Unknown model_key={model_key}, choose from {sorted(MODEL_CONFIGS.keys())}")
    cfg = MODEL_CONFIGS[model_key]

    base_params = torch.load(os.path.join(BASE_DIR, BASE_PARAMS_PATH), map_location="cpu")["best_params"]
    label_map_path = os.path.join(BASE_DIR, cfg["label_map_path"])
    label_to_compound = load_label_to_compound_map(label_map_path, cfg["label_col"], cfg["compound_col"])

    mask_np = None
    if use_element_constraint:
        if cfg["mask_mode"] == "mp_fine":
            mask_np, label_to_rep = build_candidate_mask_from_fine_table(
                label_map_path, n_classes=cfg["n_phases"])
            label_to_compound.update(label_to_rep)
        else:
            mask_np = build_candidate_mask(label_to_compound, n_classes=cfg["n_phases"])

    dev = device or torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = XRDNet(n_phases=cfg["n_phases"], best_params=base_params).to(dev)
    missing, unexpected, used_strict = load_checkpoint_for_test(
        model, os.path.join(BASE_DIR, cfg["checkpoint_path"]))

    info = {
        "model_key": model_key,
        "checkpoint": cfg["checkpoint_path"],
        "n_phases": cfg["n_phases"],
        "mask_mode": cfg["mask_mode"],
        "candidates": int(mask_np.sum()) if mask_np is not None else cfg["n_phases"],
        "missing_keys": missing,
        "unexpected_keys": unexpected,
        "strict": used_strict,
    }
    return model, label_to_compound, mask_np, info


def run_folder(model_key: str, folder: str, use_element_constraint: bool = True,
               top_k: int = 5, batch_size: int = 64, device=None):
    """Predict every .npy in ``folder``; return (results, info)."""
    model, label_to_compound, mask_np, info = load_model(model_key, device, use_element_constraint)
    dev = next(model.parameters()).device

    dataset, file_names, per_file_counts = load_rruff_folder_as_dataset(folder, n_phases=info["n_phases"])
    loader = DataLoader(dataset, batch_size=batch_size, shuffle=False, num_workers=2, pin_memory=True)

    results = predict_compounds(model, loader, file_names, label_to_compound, dev,
                                top_k=top_k, mask_np=mask_np)
    info.update({
        "folder": folder,
        "n_files": len(per_file_counts),
        "n_samples": len(file_names),
        "per_file_counts": per_file_counts,
        "top_k": top_k,
        "label_to_compound": label_to_compound,
    })
    return results, info


def main():
    model_key = os.environ.get("MODEL_KEY", "o84")
    use_element_constraint = os.environ.get("USE_ELEMENT_CONSTRAINT", "1") not in ("0", "false", "False")
    folder = os.environ.get("INPUT_FOLDER", os.path.join(SCRIPT_DIR, "RRUFF_processed"))
    output_root = os.path.join(SCRIPT_DIR, "experiments_report", "real_test")

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device}")
    print(f"Model: {model_key}")

    results, info = run_folder(model_key, folder, use_element_constraint=use_element_constraint,
                               top_k=5, device=device)

    print(f"Input: {folder}")
    for name, n in info["per_file_counts"].items():
        print(f"  {name}: {n} sample(s)")
    print(f"Model: {info['checkpoint']} ({info['n_phases']} classes)")
    if info["strict"]:
        print("Checkpoint loaded with strict=True (all keys matched)")
    if info["missing_keys"]:
        print(f"Warning: missing keys when loading checkpoint: {info['missing_keys']}")
    if info["unexpected_keys"]:
        print(f"Warning: unexpected keys when loading checkpoint: {info['unexpected_keys']}")
    if use_element_constraint:
        print(f"Element constraint ON: allowed_elements={sorted(ALLOWED_ELEMENTS)}, "
              f"candidates={info['candidates']}/{info['n_phases']}")
    else:
        print("Element constraint OFF: ranking over the full label space")

    out_dir = os.path.join(output_root, model_key)
    json_path, csv_path = save_prediction_results(results, out_dir)
    print(f"Predicted {len(results)} spectra")
    print(f"Saved predicted compounds JSON: {json_path}")
    print(f"Saved predicted compounds CSV: {csv_path}")


if __name__ == "__main__":
    main()
