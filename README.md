# DualGT-VAE

**A Transformer-Graph Attention Variational Autoencoder for the De Novo Design of SGLT2 Inhibitors**

[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](LICENSE)
[![Python](https://img.shields.io/badge/Python-3.13-blue.svg)](code/requirements.txt)

## 1. Project overview

DualGT-VAE is a target-conditioned molecular generation framework investigated for the de novo design of sodium-glucose cotransporter 2 (SGLT2) inhibitor candidates. The framework integrates local molecular topology and global SMILES sequence context through parallel graph attention and Transformer encoders. Directed cross-attention uses atom-level graph embeddings as queries and sequence embeddings as keys and values. The fused molecular representation is mapped to a variational latent space, and a target-pocket descriptor conditions autoregressive SMILES generation.

This repository provides a manuscript-based, independently developed **reference implementation**, executable training and sampling examples, data acquisition utilities, and the aggregate benchmark and ablation results reported in the accompanying manuscript. It supports inspection of the model architecture and new computational experiments. It does not contain the historical implementation, trained weights, or molecule-level experimental records used to obtain the reported results. Exact numerical reproduction of the manuscript has therefore not been established.

## 2. Features

- RDKit-based molecular graph construction and character-level SMILES tokenization.
- Parallel graph attention network (GAT) and Transformer encoders with directed cross-attention and dense graph-history fusion.
- Variational latent sampling and target-conditioned autoregressive decoding.
- Reconstruction and KL-divergence objectives with monotonic or cyclical beta annealing.
- Pretraining, conditional fine-tuning, checkpoint serialization, and batch molecular generation.
- Basic RDKit-based validity, uniqueness, novelty, and Bemis-Murcko scaffold-frequency similarity evaluation.
- Public data retrieval utilities and a self-contained CPU smoke test.

The conditional decoder accepts an externally prepared 256-dimensional pocket vector. The ESM-2/RBF feature extraction pipeline, weak pyranose decoding preference, QSAR rescoring, drug-likeness optimization, complete MOSES evaluation, component ablations, molecular docking, and PubChem similarity searches described in the manuscript are not implemented in this release.

## 3. Repository structure

```text
DualGT-VAE/
|-- code/
|   |-- configs/             # Manuscript settings and executable reference configurations
|   |-- data_preparation/    # Public data retrieval and ChEMBL 33 activity export
|   |-- model.py             # DualGT-VAE reference architecture
|   |-- molecules.py         # SMILES tokenization and molecular graph features
|   |-- train.py             # Pretraining and conditional fine-tuning
|   |-- generate.py          # Checkpoint-based molecular generation
|   |-- evaluate.py          # Basic molecular generation metrics
|   |-- smoke_test.py        # End-to-end software verification
|   `-- requirements.txt    # Python dependencies
|-- data/
|   |-- examples/           # Small software-test fixture
|   |-- reported/           # Aggregate values transcribed from the manuscript
|   `-- README.md            # Data sources, provenance, and required inputs
|-- .gitignore
|-- LICENSE
`-- README.md
```

## 4. Installation

The reference implementation uses PyTorch, RDKit, and NumPy. The local software verification was performed with Python 3.13 on a CPU using the dependency versions in [`code/requirements.txt`](code/requirements.txt). A compatible CUDA-enabled PyTorch installation is recommended for large-scale training. The manuscript reports an NVIDIA A100 80 GB GPU; full-scale GPU training of this reference implementation has not been verified.

Extract or clone the repository, open a terminal in its root directory, and create an isolated Python environment:

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install -r code/requirements.txt
```

For Windows PowerShell, replace the activation command with `.venv\Scripts\Activate.ps1`. For GPU-specific installation instructions, consult the [PyTorch installation guide](https://pytorch.org/get-started/locally/).

### Verify the installation

```bash
python code/smoke_test.py
```

The test runs a small CPU training and sampling pipeline, checks checkpoint loading, verifies the evaluator against known-answer fixtures, and removes temporary files. Successful completion is indicated by:

```text
Smoke test passed; temporary outputs deleted.
```

This test verifies software execution rather than molecular generation performance. In the recorded local test, none of the four sampled strings from the tiny training run was chemically valid; the separate known-answer metric checks passed.

## 5. Usage

All commands below are executed from the repository root. Output directories are created automatically.

### 5.1. Data preparation

Retrieve the official MOSES training, test, and scaffold-test partitions and the protein structures referenced in the manuscript:

```bash
python code/data_preparation/fetch_public.py --group moses
python code/data_preparation/fetch_public.py --group structures
```

The downloader checks the pinned MOSES SHA-256 hashes and records file provenance in `data/public/download_manifest.json`.

For target-associated activity records, obtain and extract the [ChEMBL 33 SQLite database](https://ftp.ebi.ac.uk/pub/databases/chembl/ChEMBLdb/releases/chembl_33/) and run:

```bash
python code/data_preparation/export_chembl33.py --db /path/to/chembl_33.db --out data/public/chembl33
```

This utility exports activity records for human SGLT2 (UniProt P31639) and SGLT1 (UniProt P13866). It does not reconstruct the manuscript's curated datasets or scaffold-split assignments. The public datasets and protein structures are not bundled, and external retrieval and ChEMBL extraction have not been verified by execution in the packaging environment.

See [data provenance and input specifications](data/README.md) for source links, input requirements, and outstanding study artifacts.

### 5.2. MOSES pretraining

After obtaining the MOSES training partition, run:

```bash
python code/train.py --train data/public/moses/train.csv.gz --config code/configs/reference_pretrain.json --out checkpoints/pretrain
```

The reference configuration uses 100 epochs, an initial learning rate of `3e-4`, monotonic beta annealing, and a zero target-condition vector. The training script writes `checkpoint.pt` and `training_log.json` to the specified output directory.

### 5.3. SGLT2-conditioned fine-tuning

Fine-tuning requires a pretrained reference checkpoint and two externally supplied inputs:

- `data/inputs/sglt2_train.csv`: curated training molecules with a `SMILES` column.
- `data/inputs/pocket_vector.npy`: a finite NumPy array of shape `(256,)` representing the SGLT2 binding pocket.

These paths are examples for genuine study inputs and are not included in this release. Once the inputs are available, run:

```bash
python code/train.py --train data/inputs/sglt2_train.csv --condition data/inputs/pocket_vector.npy --init checkpoints/pretrain/checkpoint.pt --config code/configs/reference_finetune.json --out checkpoints/finetune
```

The reference fine-tuning configuration uses 50 epochs, a learning rate of `1e-5`, and cyclical beta annealing. The pretrained vocabulary and architecture are retained. Invalid, unknown-token, and over-length inputs are skipped, with processed-row counts recorded in the training log.

### 5.4. Molecular generation

Sample 30,000 molecular strings from a newly trained conditional checkpoint:

```bash
python code/generate.py --checkpoint checkpoints/finetune/checkpoint.pt --out outputs/generated.csv --n 30000 --seed 42
```

The output CSV contains `sample_id`, `SMILES`, and `terminated`. All generation attempts, including invalid and unfinished strings, are retained. Sampling uses the target descriptor stored in the checkpoint. The manuscript's weak pyranose-oriented decoding reward is not implemented.

### 5.5. Molecular evaluation

```bash
python code/evaluate.py --generated outputs/generated.csv --train data/public/moses/train.csv.gz --test-scaffolds data/public/moses/test_scaffolds.csv.gz --out outputs/metrics.json
```

The evaluator reports RDKit validity, uniqueness among up to 10,000 valid samples, novelty relative to the supplied training set (both distinct-molecule and row-weighted variants), and optional scaffold-frequency cosine similarity. Use the [official MOSES package](https://github.com/molecularsets/moses) and the historical evaluation settings for exact benchmark comparisons, including IntDiv1 and IntDiv2.

## 6. Worked example

The following commands demonstrate the full local software workflow without downloading research datasets. The four-molecule fixture is provided solely for testing and is not part of the manuscript's experimental dataset.

```bash
python code/train.py --train data/examples/smiles.csv --config code/configs/reference_smoke.json --out checkpoints/example --device cpu
python code/generate.py --checkpoint checkpoints/example/checkpoint.pt --out outputs/example_generated.csv --n 4 --batch 2 --device cpu
python code/evaluate.py --generated outputs/example_generated.csv --train data/examples/smiles.csv --out outputs/example_metrics.json
```

| Output | Description |
| --- | --- |
| `checkpoints/example/checkpoint.pt` | Newly trained reference checkpoint |
| `checkpoints/example/training_log.json` | Training loss and processed-row counts |
| `outputs/example_generated.csv` | Four sampled strings and termination indicators |
| `outputs/example_metrics.json` | Basic evaluation results |

The example is intended to verify installation and file interfaces. It is not a benchmark or a demonstration of SGLT2 inhibitory activity.

## 7. Reported results and reproducibility

For comparison, the following values are reported in Table 1 of the accompanying manuscript for the selected DualGT-VAE (1H/4C) configuration.

| Metric | Manuscript-reported value |
| --- | ---: |
| Validity | 0.943 |
| Unique@10K | 0.999 |
| Novelty | 0.978 |
| IntDiv1 | 0.871 |
| IntDiv2 | 0.867 |
| TestSF ScafSim | 0.247 |

The complete aggregate benchmark and ablation tables are available as [`table1_moses.csv`](data/reported/table1_moses.csv) and [`table2_ablation.csv`](data/reported/table2_ablation.csv). These files contain manuscript-reported values, not measurements independently obtained with this software release.

[`manuscript_settings.json`](code/configs/manuscript_settings.json) documents the reported experimental settings and explicitly marks unspecified values as `null`. The executable `reference_*.json` configurations contain additional implementation choices, including the tokenizer, latent dimension, sequence attention heads, dropout, batch size, maximum sequence length, random seed, and beta-cycle definition. Dense graph projection and gradient clipping are also reference implementation choices. These settings should not be interpreted as recovered historical parameters. No validation-based checkpoint selection is implemented.

Exact reproduction of the manuscript requires the original source code and trained checkpoints; curated training, validation, and test partitions; pocket feature extraction and projection parameters; generated molecular strings; per-run evaluation records; and the original docking, pharmacophore, QSAR, and PubChem protocols and outputs. These materials are not included. The available validation is limited to the local CPU software workflow and known-answer metric checks. See [data availability and provenance](data/README.md) for details.

The manuscript's docking and pharmacophore findings support computational candidate prioritization, not experimentally established inhibition, selectivity, or chemical novelty beyond the specified comparisons.

## 8. Authors and contact

Research authors and corresponding author: see the accompanying manuscript. Verified names, affiliations, and contact details are not provided in this repository version.

## 9. Citation

When using this repository, cite the accompanying manuscript and identify the exact repository commit or release used for the reference implementation.

> A Transformer-Graph Attention Variational Autoencoder for the De Novo Design of SGLT2 Inhibitors.

The author list, publication year, venue, and DOI should be taken from the final bibliographic record when available. Please also acknowledge the relevant upstream resources, including [MOSES](https://github.com/molecularsets/moses), [ChEMBL](https://www.ebi.ac.uk/chembl/), the [RCSB Protein Data Bank](https://www.rcsb.org/), and [ESM](https://github.com/facebookresearch/esm), as applicable.

## 10. License

The repository software is provided under the [MIT License](LICENSE). The copyright attribution in `LICENSE` is provisional pending confirmation of the rights holders. Third-party datasets and other external resources remain subject to their respective terms of use.
