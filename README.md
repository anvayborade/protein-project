# Protein Synthesis Using Neural Networks

A beginner-friendly, single-file protein design and structure prediction pipeline that goes from **sequence generation** to **3D backbone reconstruction** and **PDB export**. The project was built to make protein ML easier to understand and prototype: it generates amino-acid sequences with a **GRU**, predicts pairwise residue distances with a **DenseNet-U distogram model**, reconstructs **Cα coordinates** using **Classical MDS**, converts those into an idealized full backbone (**N, CA, C, O**), and writes the result as a **PDB file**. The project also supports lightweight **2D/3D quality judges** and writes a **proxy pLDDT-like confidence** into the PDB B-factor field.

## Why this project exists

Designing stable proteins is difficult because the mapping from **sequence to 3D structure** is highly non-linear, and small sequence changes can alter folding behavior significantly. Traditional simulation-heavy approaches are slow and expensive, so this project focuses on a fast, modular, explainable workflow for rapid experimentation, learning, and first-pass screening.

## Project objectives

This project was built around six practical goals:

1. **Generate plausible protein sequences** using a simple GRU trained on real amino-acid patterns.
2. **Predict structural geometry** by converting residue embeddings into pairwise features and estimating a **distogram** with a DenseNet-U model.
3. **Recover 3D coordinates** from the distance map using **Classical MDS** followed by light smoothing.
4. **Reconstruct a full backbone** from the predicted Cα trace by placing **N, CA, C, O** atoms with idealized geometry.
5. **Provide quick quality hints** using lightweight 2D and 3D judge models that produce a **proxy pLDDT-like score**.
6. Keep everything in a **single Python file** that reads FASTA, generates sequences, predicts structure, and writes CA-only or full-backbone PDB output.

## Core idea

The system follows this flow:

**Sequence / seed** → **embedding** → **GRU generation** → **pairwise feature construction** → **DenseNet-U distogram prediction** → **expected distance matrix** → **Classical MDS** → **Cα smoothing** → **backbone reconstruction** → **PDB writing** → **optional scoring**

## Models used

### 1. GRU sequence generator
The GRU acts like a next-token sequence model for proteins. It reads residues in order, keeps contextual memory through recurrent hidden states, and predicts the most likely next amino acid at every position. During generation, the model uses sampling controls like **temperature**, **top-k**, **top-p**, **repetition penalty**, and **no-repeat-ngram** to avoid repetitive loops and improve diversity.

### 2. DenseNet-U distogram predictor
This is an encoder-decoder CNN built on **DenseNet121** with a U-Net-like upsampling path. It takes a 3-channel **L×L pairwise feature image** and predicts a **distance-bin distribution** for every residue pair `(i, j)`, effectively treating distogram prediction like a dense per-pixel classification problem over the pairwise matrix.

### 3. DenseNet-2D contact-map judge
This lightweight 2D CNN takes a binary contact map derived from predicted coordinates and outputs a single scalar score. It serves as a fast plausibility check: “does this contact map look like a reasonable protein-like fold?”

### 4. Conv3D voxel judge
This small 3D CNN operates on a coarse voxel grid built from centered Cα coordinates. It complements the 2D judge by learning basic volumetric plausibility patterns directly in 3D space.

### 5. Optional PLM embeddings
Instead of using plain one-hot residue encodings, the project can use a **protein language model** (`Rostlab/prot_bert`) to generate richer per-residue embeddings. This gives the downstream models more context than simple identity-only inputs.

## Technical architecture

### 1. Input representation

The project supports two input modes:

- **PLM mode**: each residue is embedded using ProtBERT.
- **Fallback mode**: each residue is represented with a 20-dimensional one-hot encoding.

The `embed_sequence()` function pads or truncates sequences to `max_len`, so the pipeline always works with fixed-length tensors. The feature dimension is determined dynamically using `infer_feat_dim_quick()`.

### 2. Sequence dataset and targets

Training data is handled by `SequenceDataset`, which reads FASTA files from a manifest and builds next-token labels for GRU training. Labels are shifted by one position so the GRU learns “given residues up to position t, predict residue at t+1,” while padded positions are marked with `PAD_IGNORE = -100` so they do not affect the cross-entropy loss.

### 3. GRU training

`TimeNetLike_GRU` first projects residue features into a fixed 256-dimensional space, then feeds them into a bidirectional GRU, followed by a linear layer that outputs logits over the 20 amino acids. Training is done with `train_seq_model()` using masked cross-entropy and simple token-level accuracy reporting, while `eval_seq_loss()` handles validation-style loss computation.

### 4. Pairwise feature construction

The function `pairwise_features_simple()` converts residue embeddings into pairwise features using four components:

- `Ei`
- `Ej`
- `|Ei - Ej|`
- `Ei * Ej`

These are concatenated for every residue pair and then mean-reduced into **3 channels**, producing a compact `L×L×3` representation that the distogram CNN can consume like an image.

### 5. Distogram prediction

`DistogramDenseNetU` uses a pretrained DenseNet121 backbone in `features_only=True` mode and builds a U-Net-like decoder using transpose convolutions. The network predicts `[B, n_bins, L, L]` logits, where each position `(i, j)` contains a probability distribution over distance bins.

### 6. Distance matrix generation

The function `expected_dist_matrix()` converts the per-bin logits into an expected distance value by applying softmax across bins and taking the weighted average with bin centers. The result is symmetrized and the diagonal is forced to zero.

### 7. 3D reconstruction from distances

`cmds_from_dist()` performs **Classical Multidimensional Scaling (MDS)** to transform the predicted distance matrix into 3D Cα coordinates. A post-processing step, `smooth_refine()`, improves backbone continuity by encouraging approximately **3.8 Å** distances between neighboring Cα atoms and penalizing excessive curvature.

### 8. Backbone reconstruction

`reconstruct_backbone_from_ca()` builds idealized **N, CA, C, O** coordinates around the Cα trace. It estimates local **tangent**, **normal**, and **binormal** directions from the Cα chain and places the backbone atoms using idealized bond lengths and small heuristic offsets, producing a visually consistent backbone without relying on full atomic geometry software.

### 9. PDB writing

The project supports:

- **CA-only output** via `write_ca_pdb()`
- **Full-backbone output** via `write_backbone_pdb()`

Both writers support occupancy and B-factor fields. When no fixed B-factor is supplied, the project can write a **proxy pLDDT-like value** estimated from the judge models.

### 10. Quality judges and proxy pLDDT

The pipeline includes:

- `DenseNet2DScorer` for contact-map scoring
- `Volume3DScorer` for voxel scoring
- `proxy_plddt_for_pred()` to combine these into a single **0–100 confidence-like score**

This score is not true AlphaFold pLDDT, but it is useful as a quick internal quality signal during prototyping.

## Repository structure

```text
protein-project/
│
├── protein_end2endv3.py
├── checkpoints/
│   ├── timenet_gru.pt
│   ├── dist_densenetU.pt
│   ├── densenet2d.pt
│   └── vol3d.pt
│
├── data/
│   ├── casp7_assets/
│   ├── afdb_extracted/
│   └── swissprot/
│
└── README.md
```

## Installation

Create a Python 3.11 environment and install the dependencies:

```bash
pip install torch torchvision torchaudio
pip install numpy tqdm biopython timm transformers
```

If you plan to run on GPU, install the CUDA-compatible version of PyTorch appropriate for your system.

## Data expectations

The current code expects:

- **ProteinNet/CASP-style FASTA + CA-PDB pairs** under `data/casp7_assets`
- **AFDB-style `.pdb` / `.pdb.gz` files** under `data/afdb_extracted`
- **SwissProt FASTA files** under `data/swissprot`

The code scans these folders automatically using `scan_proteinnet()` and `scan_afdb()`.

## How to train

### Train the GRU
```bash
python protein_end2endv3.py --train-gru --seq-epochs 3 --max-len 256
```

### Notes
At the moment, the beginner version wires up **GRU training only**. The CLI includes flags for `--train-densenet2d`, `--train-vol3d`, and `--train-dist`, but these are placeholders in the current file and do not yet execute full dataset-backed training loops.

## How to predict

### Basic prediction
```bash
python protein_end2endv3.py --predict --seed-seq M --gen-len 200 --max-len 256
```

### Full-backbone PDB output
```bash
python protein_end2endv3.py --predict --full-backbone --seed-seq M --gen-len 200 --max-len 256
```

### Prediction with custom decoding
```bash
python protein_end2endv3.py \
  --predict \
  --full-backbone \
  --seed-seq "MQIFVKTLTGKTITLEVEPSDTIENVKAKIQDKEGIPPDQQRLIFAGKQLEDGRTLSDYNIQKESTLHLVLRLRGG" \
  --gen-len 200 \
  --max-len 256 \
  --temp 1.05 \
  --top-k 8 \
  --top-p 0.9 \
  --rep-penalty 1.1 \
  --no-repeat-ngram 3
```

### Important note on `gen-len` vs `max-len`
- `gen-len` = requested generated sequence length
- `max-len` = processing cap for embeddings, pairwise tensors, and structure prediction

So the effective modeled length is `min(gen-len, max-len)`.

## Output

After prediction, the script writes:

- `generated_predicted.pdb`

If `--full-backbone` is enabled, the file contains **N, CA, C, O** atoms per residue. Otherwise it contains Cα atoms only. The script also prints summary B-factor / proxy-pLDDT statistics from the CA atoms.

## Design choices and limitations

### What this project does well
- Keeps the full workflow in one file
- Uses interpretable stages
- Supports both beginner-friendly one-hot mode and richer PLM mode
- Produces immediate structural artifacts (PDB files) for inspection
- Includes basic confidence estimation and simple anti-repetition decoding

### Current limitations
- The current file trains only the GRU end-to-end; judge and distogram training are still marked as simplified placeholders.
- No explicit train/validation/test split helper is wired into the current beginner version.
- Backbone reconstruction is **idealized**, not physically rigorous.
- Proxy pLDDT is a heuristic, not a calibrated accuracy estimate.
- Structure quality depends heavily on the availability and quality of pretrained checkpoints.

## Suggested future upgrades

Strong next steps include:

- adding **bond angles, dihedrals, and planarity**
- enforcing **Ramachandran constraints**
- adding **motif/disulfide/hydrophobicity constraints** in generation
- replacing proxy scores with learned **pLDDT/PAE** or external QA models
- exploring **SE(3)-equivariant GNNs / transformers** for direct 3D prediction

## Related work

This project is conceptually aligned with modern protein ML systems such as:

- **DeepMind AlphaFold** for sequence-to-structure prediction with distograms, attention, and pLDDT/PAE
- **Meta ESM / ESMFold** for protein language modeling and fast folding
- **Rosetta / OpenFold** for community modeling and design workflows
- **NVIDIA BioNeMo / Clara** for GPU-accelerated biomolecular foundation models
- **Baker Lab RFdiffusion / ProteinMPNN** for backbone generation and inverse folding/design

## Best use cases

This project is especially useful for:

- learning how protein ML pipelines are stitched together
- rapid prototyping of sequence-to-structure ideas
- educational demos of GRUs, distograms, and 3D reconstruction
- lightweight generation and first-pass screening before deeper modeling

## Resume-ready project summary

### Short, polished version
Built a single-file **protein design and structure prediction pipeline** in **Python/PyTorch** that generates amino-acid sequences with a **GRU**, predicts residue-pair **distograms** using a **DenseNet-U** encoder-decoder CNN, reconstructs **3D Cα coordinates** via **Classical MDS** and smoothing, and exports **full-backbone PDBs** with proxy confidence scores. Integrated **PLM/one-hot embeddings**, **anti-repetition decoding** (temperature, top-k/top-p, repetition penalty, no-repeat-ngram), **2D contact-map** and **3D voxel judge models**, and a lightweight geometry module for **N-CA-C-O backbone reconstruction**.

### Slightly more concise resume paragraph
Developed an end-to-end **protein synthesis using neural networks** pipeline that combines **GRU-based sequence generation**, **DenseNet-U distogram prediction**, **Classical MDS 3D reconstruction**, and **full-backbone PDB generation** in a single Python script. Added support for **protein language model embeddings**, **controlled decoding**, **contact-map/voxel quality judges**, and **proxy pLDDT scoring**, creating a fast, modular framework for protein ML prototyping and structure-aware sequence generation.
