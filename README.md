# NMRBridge: Bridging Molecular Geometry and Electronic Environments for 3D Property Prediction

Official implementation of **NMRBridge** (*Proceedings of the 33rd ACM SIGKDD Conference on Knowledge Discovery and Data Mining V.1 (KDD '27)*).

NMRBridge is a two-stage cross-modal knowledge distillation framework that leverages large-scale 1D/2D Nuclear Magnetic Resonance (NMR) spectroscopy data ($^{13}\text{C}$, $^{1}\text{H}$, COSY, HSQC, HMBC) during training to enrich 3D molecular representations, while requiring **only 3D molecular geometry at inference time**.

---

## Framework Overview

1. **Stage 1 — NMR Proxy Teacher Pretraining**
   - **NMR Masked Autoencoding (NMR-MAE):** Pretrains a multi-modal Transformer NMR encoder across five NMR modalities ($^{13}\text{C}$, $^{1}\text{H}$, COSY, HSQC, HMBC) with 50% peak masking (`scripts/pretrain_nmr_mae.py`).
   - **Molecular Graph Encoder Pretraining (Diff-AE):** Pretrains a 2D Graph Transformer via discrete diffusion autoencoding (`scripts/pretrain_graph_encoder.py`).
   - **Cross-Modal Contrastive Alignment:** Aligns the graph encoder and frozen NMR encoder via InfoNCE contrastive loss (`scripts/train_contrastive_alignment.py`).
   - **NMR Proxy Teacher (`NMRPred`):** Trains an MLP predictor mapping frozen graph representations to NMR feature space (`scripts/pretrain_nmr_teacher.py`).
2. **Stage 2 — Knowledge Distillation into 3D Geometric Students**
   - Transfers electronic-environment knowledge from the frozen NMR proxy teacher into geometry-only 3D GNN backbones (**SchNet**, **EGNN**, **SphereNet**) via SmoothL1 distillation anchored to the frozen `NMRPred` ($\lambda = 0.5$).
   - Evaluated across **9 downstream quantum-chemical tasks** on the `QM9_subset` ($\text{QM9} \cap \text{qm9-nmr}$) benchmark:
     - **Node-level (4):** Isotropic chemical shielding `sigma_iso` for $^{1}\text{H}$, $^{13}\text{C}$, $^{15}\text{N}$, $^{17}\text{O}$ (ppm)
     - **Edge-level (2):** Scalar spin-spin couplings `1JHC` and `3JHH` (Hz)
     - **Graph-level (3):** Dipole moment `mu` (Debye), isotropic polarizability `alpha` ($\text{Bohr}^3$), and HOMO–LUMO `gap` (eV)

---

## Repository Structure

```text
nmrbridge/
├── config.py                            # Stage 1 central configuration
├── eval.py                              # NMR proxy teacher evaluation utilities
├── src/                                 # Stage 1 core models & datasets
│   ├── data_parser.py                   # Parse raw NMRMind JSON entries
│   ├── data_split.py                    # SMILES-deduplicated train/val/test split
│   ├── dataset.py                       # Multi-modal NMR + molecular graph dataset
│   ├── rbf_encoding.py                  # 128-center RBF peak encoding
│   ├── nmr_encoders.py                  # Modality sub-encoders (C13, H1, NMR2D)
│   ├── nmr_encoder_full.py              # Unified 5-modality NMR Transformer encode
│   ├── nmr_tokenizer.py                 # Spectral peak tokenize
│   ├── nmr_mae_model.py                 # NMR-MAE pretraining model
│   ├── nmr_mae_dataset.py               # NMR-MAE dataset
│   ├── mol_encoder.py                   # 2D Graph Transformer (GraphTeacher)
│   ├── mol_pretrain.py                  # Graph encoder pretraining wrappe
│   ├── diff_ae.py                       # Diffusion Autoencoder for molecular graphs
│   ├── graph_decoder.py                 # Graph diffusion decode
│   ├── diffusion_utils.py               # Discrete graph diffusion schedules
│   ├── contrastive_model.py             # InfoNCE cross-modal alignment (NMRMolCLR)
│   └── utils.py                         # Logging and retrieval metrics
├── NMR_teacher/                         # Stage 1 NMR Proxy Teacher (Graph -> NMR)
│   ├── pretrain_utils.py
│   ├── dataloader/                      # Teacher dataset & graph utilities
│   ├── model/                           # Graph encoder & NMRPredictor MLP
│   └── utils/                           # Logger & helpers
├── scripts/                             # Stage 1 end-to-end training & feature extraction
│   ├── merge_raw_nmr.py                 # Merge raw NMRMind JSON files
│   ├── inspect_nmr_data.py              # Inspect NMR dataset statistics
│   ├── split_nmr_data.py                # Train/val/test split with SMILES dedup
│   ├── pretrain_nmr_mae.py              # NMR-MAE self-supervised pretraining
│   ├── pretrain_graph_encoder.py        # Diff-AE molecular graph pretraining
│   ├── train_contrastive_alignment.py   # Cross-modal InfoNCE alignment
│   ├── extract_nmr_encoder.py           # Export trained NMR encode
│   ├── extract_nmr_feats.py             # Extract NMR features for proxy teache
│   ├── pretrain_nmr_teacher.py          # Train NMR proxy teacher (NMRPred)
│   └── extract_proxy_feats_qm9.py       # Extract proxy NMR features for QM9_subset
├── downstream/                          # Stage 2 downstream 3D GNN distillation (9 tasks)
│   ├── config_distillation.py           # Downstream training arguments
│   ├── data_utils.py                    # 3D geometry + NMR feature collato
│   ├── distillation_utils.py            # Alignment mapper & teacher checkpoint loade
│   ├── splitters.py                     # Fixed customized_01 (80/10/10) splitte
│   ├── logger.py                        # Training logge
│   ├── train_nmrbridge_3d.py            # Main 9-task distillation & baseline script
│   ├── collect_results.py               # Aggregate results into summary table
│   ├── run_all_experiments.sh           # Run all 9 tasks (baseline + NMRBridge)
│   └── Geom3D/                          # 3D GNN backbones (SchNet, EGNN, SphereNet)
├── checkpoints/                         # Pretrained Stage 1 checkpoints
│   ├── nmr_mae/                         # best_nmr_encoder.pt, best_nmr_mae.pt
│   ├── mol_pretrain/                    # best_mol_encoder.pt, best_graph_decoder.pt
│   ├── contrastive/                     # best_model.pt
│   └── nmr_proxy_teacher/               # best_epoch=29_loss=0.0115.pth
└── data/
    └── QM9_subset/
        └── processed/                   # Pre-extracted NMR proxy features & 9-task targets
            ├── nmr_teacher_feats.npy
            ├── nmr_teacher_feats_meta.csv
            ├── feat_demean_stats.npz
            ├── graph_targets.csv
            ├── node_targets.csv
            ├── edge_targets.csv
            ├── name.csv
            └── smiles.csv
```

> **Note on raw 3D geometry files:** Because `QM9_subset/processed/geometric_data_processed.pt` (~159 MB) and `QM9_subset/raw/gdb9.sdf` (~225 MB) exceed GitHub's 100 MB single-file limit, place the standard QM9 raw files (`gdb9.sdf`, `gdb9.sdf.csv`, `uncharacterized.txt`, `atomref.txt`) under `data/QM9_subset/raw/` and PyTorch Geometric will automatically generate `geometric_data_processed.pt` on the first run.

---

## Environment Setup

```bash
conda create -n nmrbridge python=3.9 -y
conda activate nmrbridge
pip install torch torchvision torch-geometric rdkit numpy pandas scipy scikit-learn tqdm
```

---

## Usage

### Stage 1: NMR Proxy Teacher Pretraining (Optional — Pretrained Checkpoints Included)

Pretrained Stage 1 checkpoints are already provided in `checkpoints/`. To retrain Stage 1 from scratch on NMRMind:

```bash
# 1. Prepare and split NMRMind data
python scripts/merge_raw_nmr.py
python scripts/split_nmr_data.py

# 2. Pretrain NMR encoder via masked spectral reconstruction (NMR-MAE)
python scripts/pretrain_nmr_mae.py

# 3. Pretrain 2D molecular graph encoder (Diff-AE)
python scripts/pretrain_graph_encoder.py

# 4. Cross-modal contrastive alignment (InfoNCE)
python scripts/train_contrastive_alignment.py
python scripts/extract_nmr_encoder.py

# 5. Train NMR proxy teacher (NMRPred) & extract downstream proxy features
python scripts/extract_nmr_feats.py
python scripts/pretrain_nmr_teacher.py
python scripts/extract_proxy_feats_qm9.py
```

### Stage 2: Downstream 9-Task 3D GNN Distillation

Run all 9 tasks (baseline + NMRBridge distillation, $\lambda = 0.5$) for a chosen 3D backbone (`EGNN`, `SchNet`, or `SphereNet`):

```bash
cd downstream
bash run_all_experiments.sh EGNN       # or SchNet / SphereNet
```

Or run a single task directly (e.g., $^{13}\text{C}$ isotropic shielding with EGNN):

```bash
cd downstream
python train_nmrbridge_3d.py \
    --task sigma_iso \
    --sigma_eval_atom C \
    --model_3d EGNN \
    --dataset QM9_subset \
    --dataroot ../data \
    --nmr_feat_path ../data/QM9_subset/processed/nmr_teacher_feats.npy \
    --pretrained_pth ../checkpoints/nmr_proxy_teacher/best_epoch=29_loss=0.0115.pth \
    --graph_targets_csv ../data/QM9_subset/processed/graph_targets.csv \
    --node_targets_csv ../data/QM9_subset/processed/node_targets.csv \
    --edge_targets_csv ../data/QM9_subset/processed/edge_targets.csv \
    --output_model_dir ./output/EGNN_sigma_iso_C_NMRBridge \
    --use_nmr_distill \
    --weight_nmr 0.5 \
    --epochs 500 \
    --batch_size 128 \
    --lr 1e-4 \
    --split customized_01 \
    --loss mae \
    --device 0
```

---

## Citation

If you find this code useful in your research, please cite our paper:

```bibtex
@inproceedings{xiang2027nmrbridge,
  title     = {NMRBridge: Bridging Molecular Geometry and Electronic Environments for 3D Property Prediction},
  author    = {Xiang, Chengrui and Ma, Tengfei and Zhang, Jia and Liu, Yiping and Zeng, Xiangxiang},
  booktitle = {Proceedings of the 33rd ACM SIGKDD Conference on Knowledge Discovery and Data Mining V.1 (KDD '27)},
  year      = {2027},
  doi       = {10.1145/3862868.3871625}
}
```
