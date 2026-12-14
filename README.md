# MTF-SolarNet

Code for the paper "Cross-Solar-Cycle Flare Forecasting Using Multi-Threshold Magnetic Polarity Inversion Features".

The repository holds the full pipeline: it downloads SHARP line-of-sight magnetograms, decomposes each record into
polarity-inversion masks at four field thresholds (±50, ±100, ±250, ±500 G), labels the records with SWPC flare
reports, trains the baselines and the neural models, and produces the tables and figures of the paper.

## Layout

| Path | Content |
|---|---|
| `src/mtfsolarnet/` | Library: data pipeline, descriptors, models, training, evaluation |
| `scripts/` | Command-line entry points for every stage |
| `configs/` | One YAML file per model of the paper (B1–B8, A1–A9, variants) |
| `analysis/` | Scripts for the figures and the single-descriptor analyses, with their result tables in `analysis/data/` |
| `manifest/` | Record manifests with splits and flare labels, as used in the paper |
| `docs/baselines.md` | Definition of every baseline |
| `tests/` | Unit tests |

## Installation

Python 3.11 or newer.

```bash
pip install -e ".[dev,train]"
```

```bash
pytest
```

## Data

No data are stored in the repository. All inputs are public:

- SHARP magnetograms (`hmi.sharp_cea_720s`) from the Joint Science Operations Center, http://jsoc.stanford.edu
- SWPC daily solar event reports from the NOAA National Centers for Environmental Information
- The public HMI polarity-inversion-line dataset on Harvard Dataverse, used only to validate the masks

One file of the public dataset is needed before the first step and is not redistributed here: download
`folder_mapping_v1.tab` from https://doi.org/10.7910/DVN/BKP1RH and place it at `data_refs/folder_mapping_v1.tab`.
It maps each HARP number to the archive of the dataset that holds it.

Every script takes a data root (`--root`). The pipeline writes `manifest/`, `labels/`, `shards/` and `reports/` there.

## Record manifests

`manifest/` holds the exact records and labels of the paper, one row per hourly record:

| File | Records | Use |
|---|---|---|
| `records_2011-2016_2022-2025.csv.gz` | 350,267 | Train (2011–2014), validation (2015–2016), test (2022–2025) |
| `records_2017-2021.csv.gz` | 34,967 | Additional test period |

Columns: `harpnum` and `t_rec` identify the SHARP record. `noaa_ars`, `noaa_num`, `lon_fwt` and `quality` come from the
SHARP keywords. `year` and `split` give the HARP-level split. `label_class`, `label_rank` (0 none, 1 C, 2 M, 3 X) and
`label_peak_flux` (W/m², after the GOES rescaling) describe the largest flare of the region within the next 24 h.

`scripts/build_manifest.py` rebuilds these tables from the public sources. The rebuilt table has two more columns
that the pipeline uses (the JSOC segment path and the archive number of the public mask dataset).

## Reproducing the results

Replace `ROOT` and `CACHE` with directories of your choice.

1. Build the record manifest and the flare labels (train 2011–2014, validation 2015–2016, test 2022–2025).

```bash
python scripts/build_manifest.py --root ROOT
```

2. Download the magnetograms and compute the masks and descriptors. The magnetograms are not kept on disk.

```bash
python scripts/generate_tiers.py --root ROOT --workers 12
```

3. Optionally compare the masks with the public dataset, at model resolution and at native resolution.

```bash
python scripts/validate_v4.py --root ROOT
```

```bash
python scripts/validate_v4_native.py --root ROOT
```

4. Pack the splits for training.

```bash
python scripts/pack_splits.py --root ROOT --cache CACHE
```

5. Train and evaluate every model. The queue resumes after an interruption.

```bash
python scripts/run_queue.py --root ROOT --cache CACHE
```

6. Produce the result tables.

```bash
python scripts/analyze.py --root ROOT --cache CACHE
```

7. Draw the figures. The two example regions of the decomposition figure are taken from the shards of step 2,
so they are extracted first. Without this file the figure is skipped.

```bash
MTF_ROOT=ROOT python analysis/extract_examples.py analysis/data/example_regions.npz
```

```bash
python analysis/figures.py figures
```

### Additional test period 2017–2021

The solar-minimum years are built as a separate data root and evaluated with the frozen models.

```bash
python scripts/build_manifest.py --root ROOT_MIN --minimum --exclude-manifest ROOT/manifest/records.csv
```

```bash
python scripts/generate_tiers.py --root ROOT_MIN --workers 12
```

```bash
python scripts/pack_splits.py --root ROOT_MIN --cache CACHE --splits test
```

```bash
python scripts/evaluate_minimum.py --cache CACHE --out OUT --drive ROOT
```

`--drive` is the directory that holds the `runs/` and `checkpoints/` of step 5.

### Single-descriptor analyses

The scripts in `analysis/` read the data root from the environment variable `MTF_ROOT`.

```bash
MTF_ROOT=ROOT python analysis/descriptor_selection.py analysis/data/descriptor_selection.json
```

```bash
MTF_ROOT=ROOT python analysis/single_descriptor.py analysis/data/single_descriptor.json
```

## Notes on reproducibility

- Flare classes reported before 9 December 2019 carry the 0.7 scaling of GOES-13 to GOES-15 and are divided by 0.7.
- The logistic regression on the 64 tier descriptors (B1) is sensitive to the platform: a refit on another machine
  gave a test TSS of 0.620 against 0.627 in the paper, with the same ROC-AUC.
- Neural models were trained with three seeds on an NVIDIA A100.

## Citation

To be added on publication.

## License

To be added.
