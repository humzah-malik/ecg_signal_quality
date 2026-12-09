import os
import copy
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
from sklearn.metrics import roc_auc_score
from torchvision import models


# paths
project_root = Path("/nfs/roberts/Humzah-Workspace/CS9548 Project")
data_name = os.environ.get("DATA_NAME", "data")
processed_dir = project_root/data_name/"processed"
shards_dir = processed_dir/"shards"
image_dir = project_root/data_name/"images"

# settings
input_size = 224
seed = 42
eval_batch_size = 512

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

folds = pd.read_csv(processed_dir/"train_cv_folds.csv")

imagenet_mean = torch.tensor([0.485, 0.456, 0.406], device=device).view(1, 3, 1, 1)
imagenet_std = torch.tensor([0.229, 0.224, 0.225], device=device).view(1, 3, 1, 1)


def records_for_folds(fold_numbers):
    mask = folds["cv_fold"].isin(fold_numbers)
    return folds.loc[mask, "record_id"].tolist()


# used to sort the top epochs by their score
def score_of(item):
    return item["score"]


# data: the images of the chosen rows are loaded once and kept on the gpu as uint8
# so no time is wasted on loading during training
def load_split(records, representation, partition="train", row_indices=None):
    image_parts = []
    label_parts = []
    rhythm_parts = []
    snr_parts = []
    offset = 0

    for record in records:
        stem = f"{partition}_{record}"

        with np.load(shards_dir/f"{stem}.npz") as data:
            shard_labels = data["quality_label"]
            shard_rhythm = data["rhythm_label"]
            shard_snr = data["snr_db"]

        n_rows = len(shard_labels)

        # row_indices count rows over all the records in order
        # so turn them into rows of this shard
        if row_indices is None:
            local = np.arange(n_rows)
        else:
            inside = (row_indices >= offset) & (row_indices < offset + n_rows)
            local = row_indices[inside] - offset

        array = np.load(image_dir/f"{stem}_{representation}.npy", mmap_mode="r")

        if array.shape[0] != n_rows:
            raise ValueError(f"{stem}_{representation}: {array.shape[0]} images but {n_rows} rows in the shard")

        image_parts.append(np.ascontiguousarray(array[local]))
        label_parts.append(shard_labels[local])
        rhythm_parts.append(shard_rhythm[local])
        snr_parts.append(shard_snr[local])

        offset += n_rows

    labels = np.concatenate(label_parts)

    return {
        "images": torch.from_numpy(np.concatenate(image_parts)).to(device),
        "labels": torch.from_numpy(labels).long().to(device),
        "labels_np": labels,
        "rhythm_np": np.concatenate(rhythm_parts),
        "snr_np": np.concatenate(snr_parts),
    }


def describe(name, data):
    labels = data["labels_np"]

    n_clean = int((labels == 0).sum())
    n_noisy = int((labels == 1).sum())
    shape = tuple(data["images"].shape)

    noisy_per_clean = n_noisy/max(n_clean, 1)
    arrhythmia_share = data["rhythm_np"].mean()

    print(f"{name}: {len(labels)} rows, images {shape}, clean {n_clean}, noisy {n_noisy}, "
          f"noisy per clean {noisy_per_clean:.3f}, arrhythmia share {arrhythmia_share:.4f}", flush=True)


# turn a batch of stored images into network input
def prepare_batch(images):
    images = images.float()/255
    images = images[:, None]

    if images.shape[-1] != input_size:
        images = F.interpolate(images, size=(input_size, input_size), mode="bilinear", align_corners=False)

    images = images.repeat(1, 3, 1, 1)

    return (images - imagenet_mean)/imagenet_std


# models: dropout sits directly before the last classification layer in every network
def build_model(name, dropout, pretrained=True):
    if name == "resnet50":
        weights = models.ResNet50_Weights.DEFAULT if pretrained else None
        model = models.resnet50(weights=weights)
        model.fc = nn.Sequential(nn.Dropout(p=dropout), nn.Linear(model.fc.in_features, 2))

    elif name == "alexnet":
        weights = models.AlexNet_Weights.DEFAULT if pretrained else None
        model = models.alexnet(weights=weights)
        model.classifier[6] = nn.Sequential(nn.Dropout(p=dropout), nn.Linear(model.classifier[6].in_features, 2))

    elif name == "squeezenet":
        weights = models.SqueezeNet1_1_Weights.DEFAULT if pretrained else None
        model = models.squeezenet1_1(weights=weights)
        model.classifier[0] = nn.Dropout(p=dropout)
        model.classifier[1] = nn.Conv2d(512, 2, kernel_size=1)
        model.classifier[2] = nn.Identity()
        model.num_classes = 2

    else:
        raise ValueError(f"Unknown model name: {name}")

    return model.to(device)


# metrics
def compute_metrics(data, predictions, probabilities):
    labels = data["labels_np"]
    rhythm = data["rhythm_np"]
    snr = data["snr_np"]

    clean = labels == 0
    noisy = labels == 1

    recall_clean = (predictions[clean] == 0).mean()
    recall_noisy = (predictions[noisy] == 1).mean()

    predicted_noisy = (predictions == 1).sum()
    precision_noisy = ((predictions == 1) & noisy).sum()/max(predicted_noisy, 1)
    f1_noisy = 2*precision_noisy*recall_noisy/max(precision_noisy + recall_noisy, 1e-8)

    # how often clean rows with an arrhythmia get called noisy
    clean_arrhythmia = clean & (rhythm == 1)

    if clean_arrhythmia.any():
        false_noisy_rate = (predictions[clean_arrhythmia] == 1).mean()
    else:
        false_noisy_rate = float("nan")

    result = {
        "f1_noisy": f1_noisy,
        "balanced_accuracy": (recall_clean + recall_noisy)/2,
        "auroc": roc_auc_score(labels, probabilities),
        "precision_noisy": precision_noisy,
        "recall_noisy": recall_noisy,
        "recall_clean": recall_clean,
        "false_noisy_rate_arrhythmia": false_noisy_rate,
    }

    # recall of the noisy rows at each noise level (clean rows are stored with snr 999)
    noise_levels = sorted(np.unique(snr[noisy]).tolist())

    for level in noise_levels:
        at_level = noisy & (snr == level)
        result[f"recall_noisy_snr_{level:g}"] = (predictions[at_level] == 1).mean()

    metrics = {}

    for key, value in result.items():
        metrics[key] = float(value)

    return metrics


def evaluate(model, data):
    model.eval()

    n_rows = len(data["labels"])
    use_amp = device.type == "cuda"

    predictions = []
    probabilities = []

    with torch.no_grad():
        for start in range(0, n_rows, eval_batch_size):
            inputs = prepare_batch(data["images"][start:start + eval_batch_size])

            with torch.autocast("cuda", dtype=torch.float16, enabled=use_amp):
                outputs = model(inputs)

            outputs = outputs.float()

            predictions.append(outputs.argmax(dim=1).cpu().numpy())
            probabilities.append(torch.softmax(outputs, dim=1)[:, 1].cpu().numpy())

    predictions = np.concatenate(predictions)
    probabilities = np.concatenate(probabilities)

    return compute_metrics(data, predictions, probabilities)


# train one model on one image type
# keep_top=3 keeps the weights of the 3 best epochs (by select_metric) in cpu memory and returns them
# select_metric is the validation metric used to pick the best epoch and for early stopping
# patience=None trains for all max_epochs, lr_step=5 multiplies the learning rate by lr_gamma every 5 epochs
def train_model(model_name, params, train_data, val_data, max_epochs=40, patience=5,
                epoch_callback=None, keep_state=False, verbose=True,
                optimizer_name="adamw", lr_step=None, lr_gamma=0.1, select_metric="f1_noisy",
                log_prefix="", keep_top=0):

    torch.manual_seed(seed)
    np.random.seed(seed)

    model = build_model(model_name, params["dropout"])

    # class weights: the rarer class counts more (inverse frequency)
    counts = np.bincount(train_data["labels_np"], minlength=2)
    weights = torch.tensor(len(train_data["labels_np"])/(2*counts), dtype=torch.float32, device=device)
    loss_function = nn.CrossEntropyLoss(weight=weights)

    if optimizer_name == "adam":
        optimizer = torch.optim.Adam(model.parameters(), lr=params["learning_rate"], weight_decay=params["weight_decay"])
    else:
        optimizer = torch.optim.AdamW(model.parameters(), lr=params["learning_rate"], weight_decay=params["weight_decay"])

    scheduler = None

    if lr_step is not None:
        scheduler = torch.optim.lr_scheduler.StepLR(optimizer, step_size=lr_step, gamma=lr_gamma)

    use_amp = device.type == "cuda"
    scaler = torch.amp.GradScaler("cuda", enabled=use_amp)

    batch_size = params["batch_size"]
    n_rows = len(train_data["labels"])
    n_batches = n_rows//batch_size

    best_score = -1.0
    best_metrics = None
    best_epoch = 0
    best_state = None
    top_states = []
    epochs_without_improvement = 0
    history = []

    try:
        for epoch in range(1, max_epochs + 1):
            start_time = time.time()
            model.train()

            order = torch.randperm(n_rows, device=device)
            running_loss = torch.zeros((), device=device)

            # one pass over the training rows in batches
            for batch_number in range(n_batches):
                batch_start = batch_number*batch_size
                batch_end = (batch_number + 1)*batch_size

                index = order[batch_start:batch_end]
                inputs = prepare_batch(train_data["images"][index])
                targets = train_data["labels"][index]

                with torch.autocast("cuda", dtype=torch.float16, enabled=use_amp):
                    outputs = model(inputs)
                    loss = loss_function(outputs, targets)

                optimizer.zero_grad(set_to_none=True)
                scaler.scale(loss).backward()
                scaler.step(optimizer)
                scaler.update()

                running_loss += loss.detach()

            train_seconds = time.time() - start_time
            epoch_lr = optimizer.param_groups[0]["lr"]

            if scheduler is not None:
                scheduler.step()

            train_loss = running_loss.item()/max(n_batches, 1)

            metrics = evaluate(model, val_data)

            entry = {"epoch": epoch, "train_loss": train_loss, "lr": epoch_lr}
            entry.update(metrics)
            history.append(entry)

            # keep the weights of the best epochs so far
            if keep_top > 0:
                score = metrics[select_metric]

                if len(top_states) < keep_top or score > top_states[-1]["score"]:
                    copied = {}

                    for key, value in model.state_dict().items():
                        copied[key] = value.detach().cpu().clone()

                    top_states.append({"epoch": epoch, "score": score, "state": copied})
                    top_states.sort(key=score_of, reverse=True)
                    top_states = top_states[:keep_top]

            if metrics[select_metric] > best_score:
                best_score = metrics[select_metric]
                best_metrics = metrics
                best_epoch = epoch
                epochs_without_improvement = 0

                if keep_state:
                    best_state = copy.deepcopy(model.state_dict())
            else:
                epochs_without_improvement += 1

            # one running line per epoch for tracking, with the best epoch so far
            if verbose:
                epoch_seconds = time.time() - start_time
                images_per_second = n_batches*batch_size/train_seconds

                print(f"  {log_prefix}epoch {epoch}/{max_epochs} | lr {epoch_lr:.0e} | train loss {train_loss:.4f} | "
                      f"val balanced acc {metrics['balanced_accuracy']:.4f} | f1 {metrics['f1_noisy']:.4f} | "
                      f"auroc {metrics['auroc']:.4f} | best so far: epoch {best_epoch}, {select_metric} {best_score:.4f} | "
                      f"{epoch_seconds:.0f} s, {images_per_second:.0f} images/s",
                      flush=True)

            # optuna related: lets optuna report the score and stop weak trials (it raises to stop)
            if epoch_callback is not None:
                epoch_callback(epoch - 1, metrics[select_metric])

            if patience is not None and epochs_without_improvement >= patience:
                if verbose:
                    print("  early stop", flush=True)

                break

    finally:
        del model
        del optimizer

        if device.type == "cuda":
            torch.cuda.empty_cache()

    return {
        "best": best_metrics,
        "best_epoch": best_epoch,
        "epochs_run": epoch,
        "history": history,
        "state": best_state,
        "top_states": top_states,
    }