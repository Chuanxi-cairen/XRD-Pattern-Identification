# XRD Pattern Identification

This repository contains code for data processing, clustering, model definition, active learning, and domain shift analysis, as well as trained checkpoint files.
It is designed to efficiently identify phases from perovskite-type XRD patterns with good transferability.

The key methodological components are:
1. **Physics-motivated data augmentation** — simulation of strain, texture,
   crystallite-size broadening, impurity phases, and peak shifts
   (`Data/data_augment/`), adapted from
   [XRD-AutoAnalyzer](https://github.com/njszym/XRD-AutoAnalyzer).
2. **Clustering** — hierarchical clustering of simulated
   patterns with the Wasserstein distance to build a 177-class taxonomy (`Clustering/`).
3. **Active learning** — BADGE sampling combined with Optuna hyper-parameter
   search to reduce training cost (`Active_Learning/`).
4. **Cross-database transfer learning** — models fine-tuned for Materials Project
   (MP), ICSD, COD, and their overlap (`Model/Checkpoints/`).
5. **Domain-shift analysis** — UMAP + per-dimension Wasserstein distance to
   quantify the shift between source and target domains (`Domain shift/`).

---

## Repository structure

```
.
├── Model/                              # Shared model definition + trained weights
│   ├── basemodel.py                    #   XRDNet / XRDDataset / CustomDropout
│   └── Checkpoints/                    #   7 checkpoints (see "Models")
├── Sample/                             # Inference + evaluation on real measured spectra
│   ├── test_trained_model.py           #   predict top-k phases for .npy spectra
│   ├── compute_metrics.py              #   Top-1/3/5 against a truth file
│   ├── truth.csv                       #   ground truth of the 8 measured patterns
│   ├── impurgen8.npy                   #   400 impurity-augmented spectra (8 x 50)
│   ├── impurgen8_meta.json             #   phase of each of the 8 source patterns
│   ├── rename_map.csv                  #   original -> short file name, sha256
│   └── RRUFF_processed/                #   the 8 measured patterns (ready to predict)
├── Domain shift/                       # Domain-shift analysis
│   └── domain_shift_analysis.py
├── Clustering/                         # Hierarchical clustering -> label taxonomy
│   ├── xrd_clustering.py               #   clustering entry point
│   ├── pure_peak.py                    #   pure-peak helper module
│   └── compound_cluster_summary.csv    #   177-class label map (pre-computed)
├── Data/                               # Data preparation pipeline
│   ├── tabulate_Perovskite.py          #   CIF standardization entry point
│   ├── tabulate_cifs_all/              #   CIF standardization + de-duplication
│   ├── augment.py                      #   data-augmentation entry point
│   ├── data_augment/                   #   augmentation package (6 physical effects)
│   └── build_xrd_dataset.py            #   merge / split / label the final datasets
├── comp_label_map/                     # Compound -> label maps
│   ├── icsd_comp_labels.csv            #   ICSD (5203 classes)
│   ├── cod_comp_labels.csv             #   COD  (2610 classes)
│   └── o84_comp_labels.csv             #   84-class overlap label space
└── Active_Learning/
    └── active_learning_optuna_3.8.py
```

---

## Requirements

Python 3.9+ (developed with 3.11).

```bash
pip install -r requirements.txt
```

`requirements.txt` pins the versions of the original environment (Linux, CUDA 12.4).
On a machine without a GPU, install the CPU build of PyTorch first
(`pip install torch --index-url https://download.pytorch.org/whl/cpu`), then the rest;
inference and `compute_metrics.py` do not need CUDA.

---

## Quick start: inference and evaluation on real samples

`Sample/RRUFF_processed/` holds **8 measured perovskite patterns** (5 CaTiO3,
2 GdMnO3, 1 LaNiO3). Every file is a float32 array of 4501 points on the model's
2θ grid, `np.linspace(10, 80, 4501)` (step ≈ 0.015556°), with the intensity
normalised to 0–100. The measured window differs per source (e.g. 20–70°,
15–80°, 0–90°); points outside the measured window are filled with noise, so the
array shape is uniform while the informative range is not. Their ground truth is
`Sample/truth.csv`.

### 1. Predict

```bash
cd Sample
python test_trained_model.py                 # default: Overlap-84
```

Select another model with the `MODEL_KEY` environment variable (or edit the
constant at the bottom of the script):

```bash
MODEL_KEY=o84_mp   python test_trained_model.py      # Linux / macOS
set MODEL_KEY=o84_mp && python test_trained_model.py # Windows cmd
$env:MODEL_KEY="o84_mp"; python test_trained_model.py # PowerShell
```

Turn the element prior off (rank over the full label space):

```bash
USE_ELEMENT_CONSTRAINT=0 python test_trained_model.py
```

Outputs go to `Sample/experiments_report/real_test/<MODEL_KEY>/`:

| File | Content |
|------|---------|
| `predicted_compounds.json` | top-5 predicted phases per spectrum |
| `predicted_compounds.csv`  | same result as CSV |

### 2. Score

`compute_metrics.py` imports `test_trained_model` and reports Top-1/3/5, so
predictions and metrics always share one implementation.

```bash
python compute_metrics.py --model o84 --truth truth.csv
python compute_metrics.py --model o84 --truth truth.csv --no-constraint
```

Output: a per-spectrum table with the rank of the true phase, a summary, and
`Sample/metrics.csv` (`file, truth_class, top1_compound, top1_probability, rank,
hit@1, hit@3, hit@5`).

Expected on the 8 patterns with `--model o84` (element constraint on):

```
Top-1: 0.8750 (7/8)   Top-3: 1.0000 (8/8)   Top-5: 1.0000 (8/8)
```

### 3. Score the 400 impurity-augmented spectra

`Sample/impurgen8.npy` holds 8 x 50 = 400 impurity-augmented versions of the same
8 patterns (shape `(8, 50, 4501)`), generated with the impurity module of
`Data/data_augment/`. `impurgen8_meta.json` gives the phase of each of the 8
source patterns, so the truth of every variant is known without a separate label
file.

```bash
python compute_metrics.py --model o84 --data-dir . --truth-from-meta impurgen8_meta.json
python compute_metrics.py --model o84 --data-dir . --truth-from-meta impurgen8_meta.json --no-constraint
```

Expected with `--model o84`:

| Setting | Top-1 | Top-3 | Top-5 |
|---|---:|---:|---:|
| element constraint on | 0.8225 | 0.9600 | 1.0000 |
| element constraint off | 0.6450 | 0.8000 | 0.8375 |

### Element constraint

The "Element" column of the paper is a fixed, pattern-independent candidate set:
a class is kept when its element set is a **subset** of

```python
ALLOWED_ELEMENTS = {"Ca", "Ti", "Mn", "Gd", "La", "Ni", "O"}
```

so the number of candidates depends only on the model's phase inventory
(6 for the 84-class models, 13 for `mp177`, 30 for `cod2610`, 166 for `icsd5203`).
Disallowed logits are set to −1e9, which is ranking-equivalent to scoring the
candidates only. The model itself is never retrained.

### Accepted input layouts

Every `*.npy` in the input folder is read; three layouts are supported:

| Shape | Meaning | Predictions |
|-------|---------|------------:|
| `(4501,)`, `(4501,1)`, `(1,4501,1)` | one spectrum | 1 |
| `(N, 4501, 1)` | N spectra | N |
| `(P, R, 4501)` | stacked set (e.g. an impurity-augmented file) | `P*R`, named `<stem>__p07_r13.npy` |

---

## Models

All checkpoints share the same XRDNet architecture. The architecture and the
training hyper-parameters are read from `Model/Checkpoints/basemodel_177.pth`
(`best_params`); each checkpoint contributes only its weights, and the state dict
is loaded with `strict=True`, so a shape mismatch is reported instead of being
silently skipped.

| `MODEL_KEY` | Checkpoint | Classes | Label map |
|-------------|-----------|--------:|-----------|
| `mp177` | `basemodel_177.pth` | 177 | `Clustering/compound_cluster_summary.csv` |
| `icsd5203` | `icsd_5203.pth` | 5203 | `comp_label_map/icsd_comp_labels.csv` |
| `cod2610` | `cod_2610.pth` | 2610 | `comp_label_map/cod_comp_labels.csv` |
| `o84` | `o84.pth` | 84 | `comp_label_map/o84_comp_labels.csv` |
| `o84_mp` | `o84_mp.pth` | 84 | same 84-class map |
| `o84_icsd` | `o84_icsd.pth` | 84 | same 84-class map |
| `o84_cod` | `o84_cod.pth` | 84 | same 84-class map |

`Overlap-84` (`o84`) is trained on MP + ICSD + COD; `o84_mp`, `o84_icsd` and
`o84_cod` are the single-source controls on the same 84 phases. Legacy keys
`mp`, `icsd`, `cod`, `overlap` are aliases for `mp177`, `icsd5203`, `cod2610`,
`o84`.

---

## Dependency map

| Entry point | Local imports | Needs |
|---|---|---|
| `Sample/test_trained_model.py` | `basemodel` (via `sys.path.insert(0, ../Model)`) | `Model/Checkpoints/*.pth`, label maps, `Sample/RRUFF_processed/` |
| `Sample/compute_metrics.py` | `test_trained_model` (same directory) | a truth file, the prediction inputs |
| `Domain shift/domain_shift_analysis.py` | `basemodel` (via `sys.path.insert`) | `Model/Checkpoints/basemodel_177.pth`, the overlap datasets |
| `Clustering/xrd_clustering.py` | `pure_peak` (same directory) | raw CIF files |
| `Data/augment.py` | `data_augment` package (same directory) | standardised CIF files |
| `Data/tabulate_Perovskite.py` | `tabulate_cifs_all` package (same directory) | raw CIF files |
| `Data/build_xrd_dataset.py` | — (standalone CLI) | augmented `.npy` files |
| `Active_Learning/active_learning_optuna_3.8.py` | — (standalone CLI) | `../data_set/*.npy`, `../val_test/*.npy` |

Local imports resolve relative to the script's own directory (or to the path
inserted explicitly), so importing never depends on the working directory. The
data paths inside each stage *are* working-directory relative, however, so run
each stage from the directory shown in the examples below. The only external
requirements are the datasets, which are not shipped (see `Notes`).

---

## Data preparation pipeline

The pipeline turns raw CIF files into labeled, augmented `.npy` datasets. The
three stages run in order.

### 1. Standardize CIF files

```bash
cd Data
python tabulate_Perovskite.py
```

`tabulate_Perovskite.py` is a thin wrapper over the `tabulate_cifs_all` package:

```python
import tabulate_cifs_all as tc
tc.main('./icsd_perov', 'icsd_perov_all')   # input CIF dir -> output dir
```

Edit the input/output directories for each database (`mp_perovskite_raw`,
`icsd_perov_raw`, `cod_perovskite_raw`). The routine normalizes the CIF files
and removes duplicates by grouping structures by (reduced formula, space group).

### 2. Augment the spectra

```bash
cd Data
python augment.py
```

`augment.py` instantiates `data_augment.SpectraGenerator` to simulate spectra
with controlled physical artifacts (see `data_augment/__init__.py` for the
constructor arguments):

```python
xrd_obj = data_augment.SpectraGenerator(
    './icsd_perov_all', 'aug_icsd_all', num_spectra=50,
    max_texture=0.5, min_domain_size=5.0, max_domain_size=30.0,
    max_strain=0.03, max_shift=0.5, impur_amt=70.0,
    min_angle=10.0, max_angle=80.0, batch_size=100, separate=True,
)
xrd_obj.generate_and_save()
```

The `data_augment` package implements six independent effects:
`uniform_shifts`, `strain_shifts`, `peak_broadening`, `intensity_changes`,
`impurity_peaks`, and `mixed`.

### 3. Build the labeled dataset

```bash
cd Data
python build_xrd_dataset.py --input-dir aug_mp --output-dir val_test \
    --split-counts 80 10 10 --label-source csv \
    --label-csv ../Clustering/compound_cluster_summary.csv
```

`build_xrd_dataset.py` merges the per-compound `.npy` files into aligned
samples/labels, optionally splitting each file into train/val/test subsets.
Key options:

- `--split-counts TRAIN VAL TEST` — per-file split; omit to extract everything.
- `--label-source sorted|csv` — label by sorted name or by a CSV map.
- `--label-format onehot|index` — one-hot vectors or integer indices.

---

## Clustering (label taxonomy)

The 177-class label system is produced by hierarchical clustering:

```bash
cd Clustering
python xrd_clustering.py --cif_dir ../mp_perov_cif6 --outdir results_by_tau
```

`xrd_clustering.py` simulates one pattern per CIF, computes the pairwise
Wasserstein distance matrix, and applies agglomerative clustering. It writes
`compound_cluster_summary.csv` (the 177-class `Compound -> cluster_id` map used
everywhere else) and `cluster_quality_details.csv` (per-cluster quality
metrics). Pass `--recompute-dist` to regenerate the (large) distance matrix.

---

## Active learning

```bash
cd Active_Learning
python active_learning_optuna_3.8.py --weight_search --select_way class \
    --rounds 20 --save_dir ./exp_class
```

The script performs BADGE-based active learning over the labeled dataset, with
an optional Optuna hyper-parameter search (`--weight_search`). It loads
`../data_set/X_{train,val,test}.npy` and `../val_test/*.npy`, which are the
outputs of the data-preparation pipeline above. After a search, re-run without
`--weight_search` and point `--param_path` at the saved best hyper-parameters.

---

## Domain-shift analysis

```bash
cd "Domain shift"
python domain_shift_analysis.py
```

This script quantifies the domain shift between the MP source domain and a
COD/ICSD target domain. Set `TARGET_DOMAIN` and the `MP_DIR` / `TARGET_DIR`
data directories in the `CONFIG` section before running. It writes, to the
current working directory:

- `domain_shift_scores_{cod|icsd}.csv` — per-class shift scores (core result);
- `model_accuracy_{cod|icsd}.csv` — overall / MP / target-domain accuracy;
- `model_accuracy_by_class_{cod|icsd}.csv` — per-class target-domain accuracy;
- `domain_shift_a_global_umap.png/.pdf` — global UMAP scatter plot.

The model backbone is imported from `Model/basemodel.py` and the weights from
`Model/Checkpoints/basemodel_177.pth`.

---

## Notes and known gaps

- The raw CIF files and intermediate datasets (`data_set/`, `val_test/`,
  `mp_cod_icsd_overlap/`, augmented pattern folders) are **not** part of the
  repository; adjust the data directories marked in each script's config or CLI
  before running the corresponding stage.
- The 8 patterns in `Sample/RRUFF_processed/` were digitised from RRUFF and from
  the literature. `Sample/truth.csv` gives the class of each file, and
  `Sample/rename_map.csv` maps the short file names back to the original
  descriptive names, together with source IDs and DOIs.


---

## Cite

If you find this code useful for your research, please consider citing it. The associated paper is currently under review; the DOI will be added here upon publication.

---

## Contact

For bugs or questions, please contact 2024222030032@stu.scu.edu.cn.
