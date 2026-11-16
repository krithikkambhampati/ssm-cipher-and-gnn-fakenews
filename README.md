# ANLP A3

## Setup

```bash
uv sync
cp .env.example .env
```

## Part A

```bash
bash scripts/part1/test_assn.sh
bash scripts/part1/test_assn.sh --heldout
bash scripts/part1/test_assn.sh --heldout --model transformer
bash scripts/part1/test_assn.sh --source local
```

```bash
bash scripts/part1/test_training.sh
PUSH=1 bash scripts/part1/test_training.sh
bash scripts/part1/check_triton.sh
```

## Part B

```bash
bash scripts/part2/test_gnn.sh
bash scripts/part2/test_gnn.sh --ta
```

## All

```bash
bash run_all.sh
uv run python -m src.upload_to_hf
```
