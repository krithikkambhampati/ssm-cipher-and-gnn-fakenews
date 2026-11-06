import argparse

from src.common import ROOT, hf_repo_id, load_config, load_env, push_folder_to_hub


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument("--parts", nargs="+", choices=["part1", "part2"], default=["part1", "part2"])
    return parser.parse_args()


def main():
    args = parse_args()
    load_env()
    infer_cfg = load_config(ROOT / "config" / "part1" / "infer.yaml")
    repo = infer_cfg["hub_repo"]
    if "part1" in args.parts:
        for name, subfolder in infer_cfg["models"].items():
            folder = ROOT / "models" / "part1" / name
            if not (folder / "model.pt").exists():
                print(f"skip {name}: no checkpoint at {folder}")
                continue
            print("pushed", push_folder_to_hub(folder, repo, subfolder), flush=True)
    if "part2" in args.parts:
        gnn_cfg = load_config(ROOT / "config" / "part2" / "gnn.yaml")
        folder = ROOT / "models" / "part2"
        if any(folder.glob("*.pt")):
            print("pushed", push_folder_to_hub(folder, gnn_cfg["hub"]["repo"], gnn_cfg["hub"]["path"]), flush=True)
        else:
            print(f"skip part2: no checkpoints in {folder}")
    print(f"https://huggingface.co/{hf_repo_id(repo)}")


if __name__ == "__main__":
    main()
