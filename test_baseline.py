import argparse
import time

import pandas as pd
import torch

import ecg_train as et


parser = argparse.ArgumentParser()
parser.add_argument("--model", required=True, choices=["resnet50", "alexnet", "squeezenet"])
parser.add_argument("--representations", nargs="+", default=["cwt", "gaf", "rp"], choices=["gaf", "cwt", "rp"])
parser.add_argument("--folds", type=int, nargs="+", default=[0, 1, 2, 3, 4])
parser.add_argument("--tag", default="", help="same tag that was used for training, for example _5s")
parser.add_argument("--rank", type=int, default=1, help="which saved checkpoint of each fold to use, 1 is the best one")
args = parser.parse_args()

checkpoint_root = et.project_root/"checkpoints"/"baseline"
test_dir = et.project_root/"results"/"test"
test_dir.mkdir(parents=True, exist_ok=True)

manifest = pd.read_csv(et.processed_dir/"shard_manifest.csv")
test_records = manifest.loc[manifest["partition"] == "test", "record_id"].tolist()

print("model:", args.model, flush=True)
print("device:", et.device, flush=True)
print("data folder:", et.processed_dir.parent, flush=True)
print("test records:", len(test_records), flush=True)
print(f"checkpoint rank {args.rank} of folds {args.folds}", flush=True)


for representation in args.representations:
    run_name = f"{args.model}_{representation}{args.tag}"
    checkpoint_dir = checkpoint_root/run_name

    print(f"\n=== {run_name}", flush=True)

    start_time = time.time()

    # the test images are loaded once and used by the checkpoints of all folds
    test_data = et.load_split(test_records, representation, partition="test")

    et.describe("test", test_data)
    print(f"loaded in {time.time() - start_time:.0f} s", flush=True)

    rows = []

    # evaluate the saved checkpoint of each fold on the test set
    for fold in args.folds:
        matches = sorted(checkpoint_dir.glob(f"fold{fold}_top{args.rank}_epoch*.pt"))

        if len(matches) != 1:
            raise FileNotFoundError(f"expected one checkpoint for fold {fold} rank {args.rank} in {checkpoint_dir}, found {len(matches)}")

        path = matches[0]

        model = et.build_model(args.model, 0.0, pretrained=False)
        model.load_state_dict(torch.load(path, map_location=et.device))

        scores = et.evaluate(model, test_data)

        row = {"fold": fold, "checkpoint": path.name}
        row.update(scores)
        rows.append(row)

        print(f"  fold {fold} ({path.name}): balanced acc {row['balanced_accuracy']:.4f}, "
              f"auroc {row['auroc']:.4f}, f1 {row['f1_noisy']:.4f}", flush=True)

        del model
        torch.cuda.empty_cache()

    table = pd.DataFrame(rows)
    table.to_csv(test_dir/f"{run_name}_test_per_fold.csv", index=False)

    numeric = table.drop(columns=["fold", "checkpoint"])

    print(f"\nsummary over {len(rows)} fold checkpoints on the test set (mean and sample std)", flush=True)

    for column in numeric.columns:
        mean = numeric[column].mean()
        std = numeric[column].std(ddof=1)

        print(f"  {column}: {mean:.4f} +- {std:.4f}", flush=True)

    del test_data
    torch.cuda.empty_cache()