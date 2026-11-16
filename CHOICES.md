# Implementation Choices

## Part A: cipher decryption

### Data
- I train and evaluate on the `data_new` dataset, placed in `data/part1/{train,validation,test}`. The cipher lines use the key `ciphertext`; the loader also accepts `cipher` and `text`.
- I join `cipher.jsonl` and `cleaned.jsonl` by `id`.
- I treat the 18 symbols ``!'+,-./:;<=>?[]_{}`` as inserted noise and remove them from the ciphertext (`data.noise_chars` in the configs). After removal, the ciphertext is exactly as long as the plaintext on every line of every split, so each remaining cipher character is aligned with one plaintext character. The noise is random: the same plaintext gets the same letters but different noise.
- What I measured about the cipher, which drives the formulation below:
  - It is deterministic given the plaintext prefix: two lines that share their first k plaintext characters share their first k cipher characters exactly.
  - Every cipher character depends on the whole prefix. After the first plaintext difference between two lines, their ciphers agree only at chance level (≈1/63) for the rest of the line, even where the plaintexts match again. The same 40-character plaintext at two different positions gets unrelated ciphers.
  - Given any local context (the last few plaintext characters, the previous cipher character, the position, or running sums of the plaintext), the cipher character agrees at chance level, so there is no shortcut through a small local window.
  - The plaintext prefix therefore has to be read from the start of the line.
- Vocabularies: 63 cipher symbols (space, digits, upper and lower case letters) and 27 plaintext symbols (space and a–z), plus `<pad>`, `<bos>`, `<unk>`.
- Training segments are line prefixes: the first 4,096 characters of every line (`data.segments: prefix`, `data.max_len: 4096`), which cover 93% of all characters. A segment starting mid-line would not contain the start of the line, which the cipher depends on, so I don't use one. Batches are bucketed by length under a 16,384-token budget.
- Decoding always runs over the whole line from its first character, with no splitting, so lines longer than 4,096 characters are decoded past the training length.

### Task formulation
- All models share one causal decoder (`CipherDecoder`). At position t the input is the embedding of the aligned cipher character plus the embedding of the previous plaintext character, and the output is plaintext character t.
- Training uses teacher forcing. Inference is greedy decoding that feeds back the predicted character, using each layer's recurrent `step()` (KV cache for the Transformer, recurrent state for Mamba and DeltaNet).

### Models
- All four models have about 4.8M parameters (Transformer 4.76M, Mamba 4.85M, DeltaNet 4.79M, hybrid 4.82M) with `d_model = 256`, so the comparison is at matched size.
- **Transformer** (`src/part1/transformer.py`): 6 pre-norm blocks, 8-head causal self-attention with RoPE, SwiGLU MLP (hidden 683), RMSNorm. Attention is written out explicitly rather than with a fused kernel. Because 4,096-token sequences make the attention matrices large, it is computed in query blocks of 512 (`model.attn_block`): each block attends only to the keys up to its own end, so the fully masked part of the causal matrix is never computed (about 56% of the full matrix at 4,096). Each Transformer block is also recomputed in the backward pass (activation checkpointing, `model.checkpoint`). Both change speed and memory use, not the result (identical to full masked attention up to 1e-7). During decoding the KV cache is a preallocated buffer that doubles when full.
- **Mamba** (`src/part1/mamba.py`), following Gu & Dao: 11 blocks of `in_proj → causal depthwise conv (width 4) → SiLU → selective SSM → gate with SiLU(z) → out_proj`, with no MLP, as in the paper. Δ, B and C are computed from the input (Δ through a low-rank projection and softplus). A uses the S4D-real initialisation `A_n = −(n+1)` stored as `A_log`, and the Δ bias uses the paper's inverse-softplus initialisation over [1e-3, 1e-1]. `d_state = 16`, `expand = 2`.
  - Training uses a parallel (Hillis–Steele) scan with a hand-written backward pass that runs the same scan in reverse. Decoding uses the exact recurrence.
- **DeltaNet** (`src/part1/deltanet.py`), following Yang et al.: 6 blocks. q, k and v come from linear projections, short causal convolutions (width 4) and SiLU; q and k are L2-normalised per head; β = sigmoid(W_β x). The output goes through a per-head RMSNorm and an output projection, followed by a SwiGLU MLP (hidden 683).
  - Training uses the chunkwise-parallel form (chunk size 64): within each chunk, the WY/UT representation is obtained with two unit-lower-triangular solves, and the state is carried between chunks. This part runs in fp32 with autocast disabled. Decoding uses the recurrent delta rule `S ← S + β k (v − Sᵀk)ᵀ`, `o = Sᵀq`.
- **Hybrid** (`src/part1/hybrid.py`): the design and its reasoning are in `docs/DESIGN.md`. It is implemented independently of the pure models: `hybrid.py` has its own Mamba and DeltaNet layers, block and decoder, and shares only generic pieces (RMSNorm, SwiGLU, the causal convolution and the Triton scan kernel). It builds its blocks from a pattern string (`MDMDMDMD`). DeltaNet blocks in the hybrid use a SwiGLU hidden size of 640 to keep the parameter count matched.

### Training
- AdamW (β = 0.9, 0.95), peak learning rate 1e-3, 1,000 warmup steps, then cosine decay to 10% of the peak. Weight decay 0.1, not applied to biases, norms, embeddings, `A_log`, `D` or the Δ bias. Gradient clipping at 1.0, dropout 0.1, bf16 autocast, seed 42.
- 8,000 steps with a budget of 16,384 tokens per step, including padding, for every model: 118M target characters in total. I keep the checkpoint with the lowest teacher-forced validation loss, evaluated every 1,000 steps.
- I trained the reported models on two NVIDIA L40S GPUs in bf16, with the full 16,384-token batch in one step. Training took 58 min for the Transformer, 10 min for Mamba, 17 min for DeltaNet and 14 min for the hybrid.
- Each step can also be split into micro-batches (`train.micro_batch_tokens`) whose gradients are accumulated, with the loss normalised by the total number of target characters in the step, so a step is the same 16,384 tokens whatever GPU it runs on. The configs set 8,192 tokens (4,096 for the Transformer) so that training fits an 11 GB GPU. Mamba and DeltaNet trained on an RTX 2080 Ti with these micro-batches reach the same validation loss as on the L40S (DeltaNet 1.089 vs 1.091, Mamba 1.064 vs 1.063).
- I use bf16 autocast when the GPU supports it natively, and otherwise fp16 autocast with a gradient scaler. The selective scan and the DeltaNet chunk computation run in fp32 either way.
- Every 1,000 steps the full training state (model, optimizer, scaler, step, position in the data order, RNG state and W&B run id) is saved to `models/part1/<model>/resume.pt`. Re-running the same command continues from there (`--fresh` starts over), so a job that is stopped or pre-empted loses at most 1,000 steps.

### Metrics
- **Character accuracy:** for each line, position-aligned matches divided by the longer of prediction and reference, then averaged over lines.
- **Word accuracy:** for each line, position-aligned word matches (after splitting on spaces) divided by the longer word count, then averaged over lines.
- **Precision, recall, F1:** macro-averaged over plaintext characters, using position-aligned predictions.
- **Levenshtein distance:** mean per sequence; I also report CER (total edits divided by reference characters).
- Character accuracy is also reported by position in the line, pooled over all lines (0–63, 64–255, 256–1023, 1024–4095, 4096+), and teacher-forced validation loss is logged throughout training.
- **FLOPs:** measured matmul and convolution FLOPs from `torch.utils.flop_counter` on a 4,096-token forward pass (the training length), plus analytically counted recurrence FLOPs that the counter cannot see (`7 · d_inner · d_state` per token per Mamba layer, and the triangular solves per DeltaNet layer). Reported per token.
- Peak inference memory is measured during decoding; the recurrent models stay under 1 GB and the Transformer peaks at 4.6 GB because its KV cache grows with line length, all inside the 10 GB limit.

### Bonus: Triton selective scan
- `src/part1/triton_scan.py` implements Mamba's selective scan as fused Triton kernels. In the forward kernel, each program owns one sequence and 32 channels, keeps the `32 × d_state` state in registers and loops over time, computing the discretisation, state update and output in one pass. The backward kernel walks time in reverse, computing the gradient for Δ, u, A, B, C and D in the same loop. Partial sums for B, C, A and D are written per block and reduced afterwards, so no atomics are needed.
- `test_training.sh` uses it by default (`SCAN=torch` selects the PyTorch scan). On a machine without a GPU it falls back to the PyTorch scan automatically, and decoding never uses the kernel.
- `scripts/part1/check_triton.sh` compares it with the PyTorch scan and benchmarks both. On an RTX 5000 Ada at batch 32 × length 512, the outputs and all gradients match to within 1e-6 (largest relative error 8.7e-7, for dA), the scan is 71× faster (491 ms → 6.9 ms forward + backward), and a full Mamba training step is 48× faster (4.46 s → 0.09 s) with half the peak memory (17.3 GB → 8.6 GB). Results are in `results/part1/triton_scan_check.json`.

### Inference and models
- All checkpoints are in one HuggingFace repo, `krithik3001/a3`, in the subfolders `part1/<model>/` and `part2/`. `test_assn.sh` downloads from HuggingFace by default (`--source local` uses `models/part1/`).
- Training never pushes to HuggingFace unless `PUSH=1` is set, so `test_training.sh` and `run_all.sh` run end to end without write access to the repo. If a push is requested and fails, the error is printed and training continues, because results and checkpoints are saved before the push.
- `--heldout` reads `data/part1/heldout/cipher.jsonl`, decrypts it with the hybrid by default (`primary` in `config/part1/infer.yaml`; `--model transformer|mamba|deltanet|hybrid` picks another, and `combo` is accepted as another name for the hybrid) and writes `output/part1/heldout_result_2024101086.jsonl`, one `{"id", "text"}` object per line.

## Part B: GossipCop (UPFD)

### Data
- I use PyG's `UPFD` loader only for downloading, caching and batching, on the fixed 20/10/70 split. Node 0 of every graph is the news post.
- Label 1 is fake news. Precision, recall and F1 are binary with fake as the positive class; macro F1 is also recorded in `results/part2/summary.json`.

### Models
- All graph layers are written from scratch in PyTorch (`src/part2/layers.py`) using `index_add_` and `scatter_reduce`.
- GCN, GraphSAGE, GAT and BiGCN use the propagation tree as an undirected graph, with 2 layers, hidden size 128, ReLU and dropout 0.3, followed by global max pooling. As in the UPFD reference model, the pooled vector is concatenated with a projection of the news node's own features before a 2-layer classifier.
- **Root-only MLP:** uses only node 0's features, through 2 hidden layers of 128.
- **GCN:** symmetric normalisation with self-loops.
- **GraphSAGE:** mean aggregation with separate weights for the node itself and its neighbours.
- **GAT:** 4 heads concatenated, LeakyReLU(0.2) attention with self-loops, attention dropout 0.1.
- **BiGCN** (Chen et al., the paper linked in the assignment): each layer applies the bi-directional low-pass filter by running 2 ADMM iterations with the first-order Taylor approximation, then a linear layer. The node-graph filter uses the GCN-normalised graph; the feature graph is learned per layer from an upper-triangular parameter W as `A₂ = σ(W) + σ(W)ᵀ`, symmetrically normalised. I use p = 3 and filter coefficients λ₁ = λ₂ = 1 (the paper's `2λ/(1+p)`), and add an L1 penalty (weight 1e-3) on the feature graph.
- **Bian et al. Bi-GCN** (extra, `bigcn_bian`): a top-down GCN on the given edges and a bottom-up GCN on the reversed edges, each with root-feature enhancement, DropEdge 0.2 and mean pooling, concatenated before the classifier. I ran it because it is the Bi-GCN usually applied to UPFD; it is not in `results.json`.

### Training and evaluation
- Adam, learning rate 1e-3, weight decay 5e-4, batch size 128, 100 epochs, seeds 0–4.
- For every run, the checkpoint from the epoch with the best validation F1 is evaluated on the test set. I report the test mean ± standard deviation over the 5 seeds.
- The feature ablation fixes GraphSAGE and every hyperparameter; only the input feature type changes (profile, spacy, bert, content).
- `test_gnn.sh` writes `output/part2/results.json` (means, in the template format) and `results/part2/summary.json` (mean, std, per-seed values). With `--ta` the files are `results_ta.json` and `summary_ta.json`, and checkpoints and W&B runs get a `_ta` suffix, so the reported results are never overwritten.

## Environment
- Python 3.14 managed with `uv` (`pyproject.toml`, `uv.lock`), torch with CUDA 12.6 wheels, torch-geometric, Triton.
- Keys go in `.env` (see `.env.example`); W&B projects are `anlp-a3-part1` and `anlp-a3-part2`.
