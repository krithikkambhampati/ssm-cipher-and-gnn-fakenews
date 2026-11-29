# State-Space Models vs. Transformers for Cipher Decryption, and GNNs for Fake-News Detection

**ANLP Assignment 3 (Monsoon 2026), IIIT Hyderabad**
Krithik Kambhampati (2024101086)

Two parts, with every model written from scratch in PyTorch (no `mamba-ssm`, no PyG layers):

- **Part A: cipher decryption.** A Transformer, Mamba, DeltaNet and a Mamba–DeltaNet hybrid, all at about 4.8M parameters and trained on the same 118M characters, decrypt a noisy character-level cipher back into English. Includes a bonus **fused Triton kernel** for Mamba's selective scan.
- **Part B: fake-news detection on GossipCop (UPFD).** MLP, GCN, GraphSAGE, GAT and BiGCN classify news propagation trees as real or fake, followed by an ablation over node-feature types.

Full report: [`docs/2024101086_a3.pdf`](docs/2024101086_a3.pdf). Implementation choices: [`CHOICES.md`](CHOICES.md). Hybrid design and hypotheses: [`docs/DESIGN.md`](docs/DESIGN.md).

## Links

- **Checkpoints (Hugging Face):** https://huggingface.co/krithik3001/a3
- **Training logs (Weights & Biases):**
  - Part A: https://forge.coreweave.com/wandb/krithik-kambhampati-iiit-hyderabad/anlp-a3-part1
  - Part B: https://forge.coreweave.com/wandb/krithik-kambhampati-iiit-hyderabad/anlp-a3-part2

## Results

### Part A: cipher decryption (test set, 1,318 lines)

| Model | Params | Best val loss | Char acc. | Word acc. | Exact match | CER | Train time (L40S) | Peak inference mem. |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| Transformer | 4.76M | 1.067 | **0.341** | **0.223** | **14.7%** | 0.761 | 58 min | 4.5 GiB |
| Mamba | 4.85M | 1.063 | 0.168 | 0.062 | 3.9% | 0.754 | **10 min** | 0.6 GiB |
| DeltaNet | 4.79M | 1.091 | 0.204 | 0.095 | 6.1% | 0.736 | 17 min | **0.4 GiB** |
| Hybrid (`MDMDMDMD`) | 4.82M | **1.056** | 0.172 | 0.067 | 4.2% | **0.734** | 14 min | 0.5 GiB |

Each cipher symbol depends on the entire plaintext prefix, so the cipher can only be learned near the start of a line. Only the Transformer learned to read the cipher there. The recurrent models fell back to language modelling of the plaintext, and on that the hybrid is the best (lowest validation loss). The report has the full analysis.

**Triton bonus:** forward and backward match the PyTorch scan to within 1e-6. The scan runs **71× faster** and a full Mamba training step **48× faster**, with half the peak memory (RTX 5000 Ada, batch 32 × length 512).

### Part B: GossipCop fake-news detection (test set, mean over 5 seeds)

| Model (BERT features) | Accuracy | Precision | Recall | F1 |
| :--- | :---: | :---: | :---: | :---: |
| Root-only MLP | 0.729 | 0.732 | 0.726 | 0.728 |
| GCN | 0.934 | 0.923 | 0.948 | 0.935 |
| **GraphSAGE** | **0.951** | **0.947** | **0.956** | **0.951** |
| GAT | 0.945 | 0.941 | 0.951 | 0.946 |
| BiGCN (Chen et al.) | 0.919 | 0.919 | 0.920 | 0.919 |

| GraphSAGE input features | profile | spacy | bert | **content** |
| :--- | :---: | :---: | :---: | :---: |
| F1 | 0.944 | 0.959 | 0.951 | **0.972** |

## Repository structure

```text
.
|-- src/
|   |-- common.py, upload_to_hf.py
|   |-- part1/          # transformer.py, mamba.py, deltanet.py, hybrid.py, triton_scan.py,
|   |                   # layers.py, model.py, data.py, train.py, infer.py, metrics.py
|   `-- part2/          # layers.py (GCN/SAGE/GAT/BiGCN from scratch), models.py, data.py, train.py
|-- config/part{1,2}/   # YAML configs per model
|-- scripts/part{1,2}/  # entry-point shell scripts
|-- results/part{1,2}/  # metrics, FLOPs, Triton benchmark, per-seed GNN results
|-- output/part{1,2}/   # decrypted validation/test files, GNN results.json
|-- data/  models/  logs/   # created locally (git-ignored)
|-- docs/               # report, assignment PDF, DESIGN.md
|-- CHOICES.md  CLARIFICATIONS.md
`-- run_all.sh
```

## Setup

Requires [uv](https://docs.astral.sh/uv/) and Python 3.14.

```bash
uv sync
cp .env.example .env    # fill in HUGGINGFACE_KEY, WANDB_KEY, WANDB_ENTITY, HF_USER
```

Part A data is not included: place the course's `cipher.jsonl` and `cleaned.jsonl` in `data/part1/{train,validation,test}/`, and an optional held-out set at `data/part1/heldout/cipher.jsonl`. Part B data (UPFD GossipCop) is downloaded automatically into `data/part2/`.

## Running

### Part A: cipher decryption

```bash
bash scripts/part1/test_assn.sh                                  # decrypt val/test with the HF checkpoints
bash scripts/part1/test_assn.sh --heldout                        # held-out set, hybrid model (default)
bash scripts/part1/test_assn.sh --heldout --model transformer    # held-out set, pick a model
bash scripts/part1/test_assn.sh --source local                   # use checkpoints in models/part1/

bash scripts/part1/test_training.sh                              # train all four models
PUSH=1 bash scripts/part1/test_training.sh                       # ...and push checkpoints to HF
bash scripts/part1/check_triton.sh                               # Triton scan: correctness + benchmark
```

### Part B: GossipCop GNNs

```bash
bash scripts/part2/test_gnn.sh          # all models + feature ablation, 5 seeds
bash scripts/part2/test_gnn.sh --ta     # same, written to *_ta files so reported results are kept
```

### Everything

```bash
bash run_all.sh
uv run python -m src.upload_to_hf
```
