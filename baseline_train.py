import argparse
import json
import time

import numpy as np
import pandas as pd
import torch

import ecg_train as et


parser = argparse.ArgumentParser()
parser.add_argument("--model", required=True, choices=["resnet50", "alexnet", "squeezenet"])
parser.add_argument("--representation", required=True, choices=["gaf", "cwt", "rp"])
parser.add_argument("--folds", type=int, nargs="+", default=[0, 1, 2, 3, 4])
parser.add_argument("--epochs", type=int, default=8)
parser.add_argument("--tag", default="", help="added to the file names, use it for test runs")
args = parser.parse_args()


# shared baseline settings
# adam, cross entropy, lr decay of 0.1 every 5 epochs: Wang et al. 2021
# learning rate 1e-4, batch size 20, 8 epochs: the squeezenet paper
# weight decay and dropout are 0
params = {
    "learning_rate": 1e-4,
    "batch_size": 20,
    "weight_decay": 0.0,
    "dropout": 0.0,
}

optimizer_name = "adam"
select_metric = "balanced_accuracy"
lr_step = 5
lr_gamma = 0.1

run_name = f"{args.model}_{args.representation}{args.tag}"

results_dir = et.project_root/"results"/"baseline"
checkpoint_dir = et.project_root/"checkpoints"/"baseline"/run_name

results_dir.mkdir(parents=True, exist_ok=True)

print("run:", run_name, flush=True)
print("device:", et.device, flush=True)
print("params:", params, flush=True)
print(f"optimizer {optimizer_name}, lr x{lr_gamma} every {lr_step} epochs, {args.epochs} epochs", flush=True)
print(f"no early stopping, best epoch chosen by {select_metric}", flush=True)

all_folds = sorted(et.folds["cv_fold"].unique().tolist())

print("folds in the data:", all_folds, "folds to run:", args.folds, flush=True)


# one run per validation fold
# train on the other folds (all rows, no subsample), validate on this fold
for fold in args.folds:

    result_path = results_dir/f"{run_name}_fold{fold}.json"

    if result_path.exists():
        print(f"\nfold {fold}: result file exists, skipping", flush=True)
        continue

    train_folds = []

    for number in all_folds:
        if number != fold:
            train_folds.append(number)

    train_records = et.records_for_folds(train_folds)
    val_records = et.records_for_folds([fold])

    overlap = set(train_records) & set(val_records)

    assert len(overlap) == 0, "training and validation records overlap"

    print(f"\n=== fold {fold}: validation records {val_records}", flush=True)

    start_time = time.time()

    train_data = et.load_split(train_records, args.representation)
    val_data = et.load_split(val_records, args.representation)

    et.describe(f"train (folds {train_folds})", train_data)
    et.describe(f"validation (fold {fold})", val_data)

    print(f"loaded in {time.time() - start_time:.0f} s", flush=True)

    train_start = time.time()

    result = et.train_model(
        args.model,
        params,
        train_data,
        val_data,
        max_epochs=args.epochs,
        patience=None,
        keep_top=3,
        optimizer_name=optimizer_name,
        lr_step=lr_step,
        lr_gamma=lr_gamma,
        select_metric=select_metric,
        log_prefix=f"[fold {fold}] ",
    )

    train_seconds = time.time() - train_start

    # save the weights of the 3 best epochs for the test code
    checkpoint_dir.mkdir(parents=True, exist_ok=True)

    top_epochs = []

    for rank, item in enumerate(result["top_states"], start=1):
        checkpoint_path = checkpoint_dir/f"fold{fold}_top{rank}_epoch{item['epoch']}.pt"
        torch.save(item["state"], checkpoint_path)

        top_epochs.append({"rank": rank, "epoch": item["epoch"], select_metric: item["score"]})

        print(f"  saved top {rank}: epoch {item['epoch']}, {select_metric} {item['score']:.4f}", flush=True)

    last = result["history"][-1]
    best = result["best"]

    # keep only the validation metrics of the last epoch
    last_metrics = {}

    for key, value in last.items():
        if key in ["epoch", "train_loss", "lr"]:
            continue

        last_metrics[key] = value

    print(f"fold {fold} done in {train_seconds:.0f} s", flush=True)
    print(f"  best epoch {result['best_epoch']} (by {select_metric}): "
          f"f1 {best['f1_noisy']:.4f}, "
          f"balanced acc {best['balanced_accuracy']:.4f}, "
          f"auroc {best['auroc']:.4f}", flush=True)
    print(f"  last epoch {last['epoch']}: "
          f"f1 {last['f1_noisy']:.4f}, "
          f"balanced acc {last['balanced_accuracy']:.4f}, "
          f"auroc {last['auroc']:.4f}", flush=True)

    saved_result = {
        "run": run_name,
        "model": args.model,
        "representation": args.representation,
        "fold": fold,
        "params": params,
        "optimizer": optimizer_name,
        "lr_step": lr_step,
        "lr_gamma": lr_gamma,
        "epochs": args.epochs,
        "train_records": train_records,
        "val_records": val_records,
        "seconds": train_seconds,
        "best_epoch": result["best_epoch"],
        "top_checkpoints": top_epochs,
        "best": best,
        "last": last_metrics,
        "history": result["history"],
    }

    result_path.write_text(json.dumps(saved_result, indent=2))

    # free the memory before the next fold
    del train_data
    del val_data
    torch.cuda.empty_cache()


# summary over the folds that have a result file
rows = []

for fold in all_folds:
    path = results_dir/f"{run_name}_fold{fold}.json"

    if not path.exists():
        continue

    saved = json.loads(path.read_text())

    for kind in ["best", "last"]:
        row = {"fold": fold, "epoch_choice": kind}
        row.update(saved[kind])
        rows.append(row)

if len(rows) > 0:
    table = pd.DataFrame(rows)
    table.to_csv(results_dir/f"{run_name}_summary_per_fold.csv", index=False)

    metric_columns = []

    for column in table.columns:
        if column not in ["fold", "epoch_choice"]:
            metric_columns.append(column)

    print(f"\nsummary over {table['fold'].nunique()} folds (mean and sample std)", flush=True)

    for kind in ["best", "last"]:
        part = table[table["epoch_choice"] == kind]

        print(f"\n{kind} epoch:", flush=True)

        for column in metric_columns:
            values = part[column].to_numpy(dtype=float)

            if len(values) > 1:
                std = values.std(ddof=1)
            else:
                std = float("nan")

            mean = np.nanmean(values)

            print(f"  {column}: {mean:.4f} +- {std:.4f}", flush=True)