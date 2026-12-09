import json
import os
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from ssqueezepy import cwt, Wavelet

import rp_images as rp


# settings
project_root = Path("/nfs/roberts/Humzah-Workspace/CS9548 Project")
data_dir = project_root/os.environ.get("DATA_NAME", "data_5s")
processed_dir = data_dir/"processed"
shards_dir = processed_dir/"shards"
output_dir = data_dir/"images"
output_dir.mkdir(parents=True, exist_ok=True)

cwt_size = 224
gaf_size = 32
rp_size = 224
cwt_voices = 16
batch_size = 64

# optional first argument: how many shards to convert (for a quick test)
if len(sys.argv) > 1:
    limit = int(sys.argv[1])
else:
    limit = None

# the rp module guesses its folders from the working directory, so point it at ours
rp.SHARDS_DIR = shards_dir
rp.IMAGE_DIR = output_dir

shard_manifest = pd.read_csv(processed_dir/"shard_manifest.csv")


# gaf images
def make_gaf_batch(windows, size=32):

    # step 1: rescale every window to the range -1 to 1
    low = windows.min(axis=1, keepdims=True)
    high = windows.max(axis=1, keepdims=True)
    scaled = (windows - low)/np.maximum(high - low, 1e-8)*2 - 1
    scaled = np.clip(scaled, -1, 1)

    # step 2: the scaled value is cos(angle), and sin(angle) follows from it
    cosines = torch.from_numpy(scaled).float()[:, None, :]
    sines = torch.sqrt(1 - cosines**2)

    # step 3: cos(a + b) = cos(a)cos(b) - sin(a)sin(b), computed on the shrunken signals
    small_cos = F.adaptive_avg_pool1d(cosines, size)[:, 0, :]
    small_sin = F.adaptive_avg_pool1d(sines, size)[:, 0, :]

    gaf = small_cos[:, :, None]*small_cos[:, None, :] - small_sin[:, :, None]*small_sin[:, None, :]

    # step 4: fixed mapping from -1..1 to 0..255
    return ((gaf.numpy() + 1)/2*255).round().astype(np.uint8)


# cwt images
morlet_wavelet = Wavelet("morlet")


def make_cwt_batch(windows, size=224, voices=16):
    # step 1: wavelet transform of the whole batch (1800 samples at 360 hz)
    coefficients, scales = cwt(windows.astype(np.float64), morlet_wavelet, scales="log", nv=voices, fs=360)

    # step 2: keep the absolute value, shape (batch, n_scales, 1800)
    scalogram = np.abs(coefficients)

    # step 3: resize to size x size, antialias because the time axis shrinks a lot
    tensor = torch.from_numpy(scalogram).float()[:, None]
    resized = F.interpolate(tensor, size=(size, size), mode="bilinear", align_corners=False, antialias=True)
    images = resized[:, 0].numpy()

    # step 4: rescale each image to 0..1 on its own, then to 0..255
    low = images.min(axis=(1, 2), keepdims=True)
    high = images.max(axis=(1, 2), keepdims=True)
    scaled = (images - low)/np.maximum(high - low, 1e-8)

    return (scaled*255).round().astype(np.uint8)


def save_array(path, array):
    # write to a temporary name first, so an interrupted run never leaves a broken file
    temp_path = path.with_name(path.name + ".tmp")

    with open(temp_path, "wb") as file:
        np.save(file, array)

    temp_path.rename(path)


print("rp device:", rp.DEVICE, flush=True)


# rp scale constant: fitted once on train windows only, then reused for every shard
rp_config_path = output_dir/"rp_config.json"

if rp_config_path.exists():
    rp_scale = json.loads(rp_config_path.read_text())["c"]
    print("rp scale loaded:", rp_scale, flush=True)
else:
    rp_scale = rp.fit_scale(rp.load_train_sample())
    rp.save_config(rp_scale)
    print("rp scale fitted:", rp_scale, flush=True)


# convert every shard
converted = 0
start_all = time.time()

for item in shard_manifest.itertuples():
    file_name = Path(item.shard.replace("\\", "/")).name
    stem = file_name.replace(".npz", "")

    cwt_path = output_dir/f"{stem}_cwt.npy"
    gaf_path = output_dir/f"{stem}_gaf.npy"
    rp_path = output_dir/f"{stem}_rp.npy"

    if cwt_path.exists() and gaf_path.exists() and rp_path.exists():
        continue

    with np.load(shards_dir/file_name) as data:
        x = data["X"]

    n_rows = len(x)

    cwt_images = np.zeros((n_rows, cwt_size, cwt_size), dtype=np.uint8)
    gaf_images = np.zeros((n_rows, gaf_size, gaf_size), dtype=np.uint8)
    rp_images = np.zeros((n_rows, rp_size, rp_size), dtype=np.uint8)

    start_time = time.time()

    for start in range(0, n_rows, batch_size):
        batch = x[start:start + batch_size]

        cwt_images[start:start + batch_size] = make_cwt_batch(batch, cwt_size, cwt_voices)
        gaf_images[start:start + batch_size] = make_gaf_batch(batch, gaf_size)
        rp_images[start:start + batch_size] = rp.make_rp_batch(batch, rp_size, rp_scale)

    # rp is saved last, so its existence means all three files of this shard are complete
    save_array(gaf_path, gaf_images)
    save_array(cwt_path, cwt_images)
    save_array(rp_path, rp_images)

    print(f"{stem}: {n_rows} rows in {time.time() - start_time:.0f} s", flush=True)

    converted += 1

    if limit is not None and converted >= limit:
        break


# check every shard that has files
expected_sides = {"cwt": cwt_size, "rp": rp_size, "gaf": gaf_size}
problems = []
checked = 0

for item in shard_manifest.itertuples():
    stem = Path(item.shard.replace("\\", "/")).name.replace(".npz", "")

    if not (output_dir/f"{stem}_rp.npy").exists():
        continue

    checked += 1

    for name, side in expected_sides.items():
        array = np.load(output_dir/f"{stem}_{name}.npy", mmap_mode="r")

        if array.shape != (item.samples, side, side) or array.dtype != np.uint8:
            problems.append(f"{stem}_{name}: shape {array.shape}, dtype {array.dtype}")

total_bytes = 0

for npy_file in output_dir.glob("*.npy"):
    total_bytes += npy_file.stat().st_size

total_gb = total_bytes/1e9

print(f"\nConverted {converted} shards in {(time.time() - start_all)/60:.1f} min")
print(f"Checked {checked} shards, total image size {total_gb:.1f} GB")

if len(problems) > 0:
    print("Problems found:")

    for problem in problems:
        print(" -", problem)
else:
    print("All image files match their shards.")