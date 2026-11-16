import argparse
import copy
import json
import statistics

import torch
import torch.nn.functional as F

from src.common import ROOT, count_parameters, get_device, init_wandb, load_config, load_env, push_folder_to_hub, seed_everything, write_json
from src.part2.data import load_splits, make_loaders
from src.part2.models import build_model

METRICS = ("accuracy", "precision", "recall", "f1")


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default=str(ROOT / "config" / "part2" / "gnn.yaml"))
    parser.add_argument("--rerun", action="store_true")
    parser.add_argument("--seeds", type=int, nargs="+")
    parser.add_argument("--epochs", type=int)
    parser.add_argument("--no-wandb", action="store_true")
    parser.add_argument("--push", action="store_true")
    return parser.parse_args()


def classification_metrics(y_true, y_pred):
    tp = int(((y_pred == 1) & (y_true == 1)).sum())
    fp = int(((y_pred == 1) & (y_true == 0)).sum())
    fn = int(((y_pred == 0) & (y_true == 1)).sum())
    tn = int(((y_pred == 0) & (y_true == 0)).sum())
    precision = tp / (tp + fp) if tp + fp else 0.0
    recall = tp / (tp + fn) if tp + fn else 0.0
    f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
    neg_precision = tn / (tn + fn) if tn + fn else 0.0
    neg_recall = tn / (tn + fp) if tn + fp else 0.0
    neg_f1 = 2 * neg_precision * neg_recall / (neg_precision + neg_recall) if neg_precision + neg_recall else 0.0
    return {
        "accuracy": (tp + tn) / max(len(y_true), 1),
        "precision": precision,
        "recall": recall,
        "f1": f1,
        "macro_f1": (f1 + neg_f1) / 2,
    }


@torch.no_grad()
def evaluate(model, loader, device):
    model.eval()
    truth, preds = [], []
    for batch in loader:
        batch = batch.to(device)
        preds.append(model(batch).argmax(-1).cpu())
        truth.append(batch.y.cpu())
    return classification_metrics(torch.cat(truth), torch.cat(preds))


def train_one(model_name, feature, seed, splits, cfg, device, use_wandb, suffix=""):
    seed_everything(seed)
    train_cfg = cfg["train"]
    loaders = make_loaders(splits, train_cfg["batch_size"], seed)
    model = build_model(model_name, splits["train"].num_features, cfg["model"]).to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=train_cfg["lr"], weight_decay=train_cfg["weight_decay"])
    run = init_wandb(use_wandb, cfg["wandb"]["project"], f"{model_name}-{feature}-s{seed}{suffix}", {**cfg, "model_name": model_name, "feature": feature, "seed": seed}, group=f"{model_name}-{feature}{suffix}")
    best = {"f1": -1.0}
    best_state, best_epoch = None, -1
    for epoch in range(train_cfg["epochs"]):
        model.train()
        loss_sum, graphs = 0.0, 0
        for batch in loaders["train"]:
            batch = batch.to(device)
            loss = F.cross_entropy(model(batch), batch.y) + model.regularization()
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            optimizer.step()
            loss_sum += loss.item() * batch.num_graphs
            graphs += batch.num_graphs
        val = evaluate(model, loaders["val"], device)
        if val["f1"] > best["f1"]:
            best, best_epoch = val, epoch
            best_state = copy.deepcopy({k: v.detach().cpu() for k, v in model.state_dict().items()})
        if run:
            run.log({"epoch": epoch, "train/loss": loss_sum / max(graphs, 1), **{f"val/{k}": v for k, v in val.items()}})
    model.load_state_dict(best_state)
    test = evaluate(model, loaders["test"], device)
    ckpt = ROOT / "models" / "part2" / f"{model_name}_{feature}_seed{seed}{suffix}.pt"
    ckpt.parent.mkdir(parents=True, exist_ok=True)
    torch.save(best_state, ckpt)
    if run:
        run.summary.update({"best_epoch": best_epoch, **{f"best_val/{k}": v for k, v in best.items()}, **{f"test/{k}": v for k, v in test.items()}})
        run.finish()
    return {"seed": seed, "best_epoch": best_epoch, "params": count_parameters(model), "val": best, "test": test}


def aggregate(runs):
    keys = runs[0]["test"].keys()
    return {
        "mean": {k: statistics.mean(r["test"][k] for r in runs) for k in keys},
        "std": {k: statistics.stdev(r["test"][k] for r in runs) if len(runs) > 1 else 0.0 for k in keys},
        "params": runs[0]["params"],
        "runs": runs,
    }


def jobs_from(experiments):
    jobs = [(m, experiments["part_a"]["feature"]) for m in experiments["part_a"]["models"]]
    jobs += [(experiments["part_b"]["model"], f) for f in experiments["part_b"]["features"]]
    jobs += [(m, experiments["extra"]["feature"]) for m in experiments["extra"]["models"]]
    return list(dict.fromkeys(jobs))


def main():
    args = parse_args()
    load_env()
    cfg = load_config(args.config)
    if args.epochs:
        cfg["train"]["epochs"] = args.epochs
    seeds = args.seeds or cfg["seeds"]
    device = get_device()
    experiments = cfg["experiments"]
    use_wandb = cfg["wandb"]["enabled"] and not args.no_wandb
    data_root = ROOT / cfg["data"]["root"]
    suffix = "_rerun" if args.rerun else ""
    summary, datasets = {}, {}
    for model_name, feature in jobs_from(experiments):
        if feature not in datasets:
            datasets[feature] = load_splits(data_root, cfg["data"]["name"], feature)
        runs = [train_one(model_name, feature, seed, datasets[feature], cfg, device, use_wandb, suffix) for seed in seeds]
        summary[f"{model_name}/{feature}"] = aggregate(runs)
        stats = summary[f"{model_name}/{feature}"]
        print(model_name, feature, " ".join(f"{k}={stats['mean'][k]:.4f}±{stats['std'][k]:.4f}" for k in METRICS), flush=True)

    def means(model_name, feature):
        return {k: round(summary[f"{model_name}/{feature}"]["mean"][k], 4) for k in METRICS}

    results = {
        "part_a": {m: means(m, experiments["part_a"]["feature"]) for m in experiments["part_a"]["models"]},
        "part_b": {f: means(experiments["part_b"]["model"], f) for f in experiments["part_b"]["features"]},
    }
    write_json(ROOT / "output" / "part2" / f"results{suffix}.json", results)
    write_json(ROOT / "results" / "part2" / f"summary{suffix}.json", {"seeds": seeds, "config": cfg, "results": summary})
    print(json.dumps(results, indent=2))
    if args.push:
        try:
            print("pushed", push_folder_to_hub(ROOT / "models" / "part2", cfg["hub"]["repo"], cfg["hub"]["path"]))
        except Exception as error:
            print(f"push to HuggingFace failed: {error}")


if __name__ == "__main__":
    main()
