# cs9548 project: ecg data preprocessing
# datasets: mit-bih arrhythmia database (mitdb) and mit-bih noise stress test database (nstdb)
# purpose: prepare the ecg data for the rp, cwt scalogram and gaf comparison
#
# install: pip install numpy pandas scipy scikit-learn wfdb
# run: python ecg_sqa_pipeline.py
# optional: python ecg_sqa_pipeline.py --project-root "D:/Projects/CS9548 Project"
#
# labels: clean = 0, em contaminated = 1 (aami is a beat label, not a quality label)
# the filter is applied to the clean ecg before the unfiltered em noise is added
# the five cv folds and the holdout use disjoint noise intervals of the nstdb recording
# all intervals come from one source recording, so this is not noise session independent validation

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
import wfdb
from scipy.signal import butter, sosfiltfilt
from sklearn.model_selection import StratifiedGroupKFold


# default project directory, change only this value if the project moves
default_project_root = Path("/nfs/roberts/Humzah-Workspace/CS9548 Project")


# experiment settings: one lead, five second windows, patient disjoint splits
fs = 360
window = 5*fs

train_records = [101, 106, 108, 109, 112, 114, 115, 116, 118, 119, 122, 124, 201, 203, 205, 207, 208, 209, 215, 220, 223, 230]
test_records = [100, 103, 105, 111, 113, 117, 121, 123, 200, 210, 212, 213, 214, 219, 221, 222, 228, 231, 232, 233, 234]
excluded_records = [102, 104, 107, 217, 202]

# aami beat grouping, these are beat labels and not quality labels
# n is normal like, sveb is supraventricular ectopic, veb is ventricular ectopic, f is fusion
aami_map = {
    "N": "N", "L": "N", "R": "N", "e": "N", "j": "N",
    "A": "SVEB", "a": "SVEB", "J": "SVEB", "S": "SVEB",
    "V": "VEB", "E": "VEB",
    "F": "F",
}

# paced and unclassifiable beats, windows with these are left out
q_symbols = {"/", "f", "Q"}

# snr in db, a larger value means less added noise
train_snrs = (12, 6, 0, -6)
test_snrs = (12, 6, 0, -6)

# marks the clean windows (no noise added), not a real measured snr
snr_clean = 999.0


# only checks that the raw databases exist, nothing is downloaded or written here
def check_raw_data(raw_root):
    mit_dir = raw_root/"mitdb"
    noise_dir = raw_root/"nstdb"

    required = sorted(set(train_records + test_records))
    missing = []

    for record_id in required:
        for extension in ["hea", "dat", "atr"]:
            file_path = mit_dir/f"{record_id}.{extension}"

            if not file_path.exists():
                missing.append(str(file_path))

    for extension in ["hea", "dat"]:
        file_path = noise_dir/f"em.{extension}"

        if not file_path.exists():
            missing.append(str(file_path))

    if len(missing) > 0:
        raise FileNotFoundError(f"{len(missing)} raw files are missing under {raw_root}, first ones: {missing[:5]}")

    print("raw data found:", raw_root)


# zero mean and unit std for one window
# done after the noise is added, otherwise the requested snr would change
def zscore(x, eps=1e-8):
    x = np.asarray(x, dtype=np.float64)

    # population std of this one window
    sd = x.std()

    if sd < eps:
        return np.zeros_like(x, dtype=np.float32)

    scaled = (x - x.mean())/sd

    return scaled.astype(np.float32)


# mean centered em noise, scaled by the mean square power of the window
def noise_at_snr(clean, noise, snr_db):
    noise_centered = np.asarray(noise, dtype=np.float64) - float(np.mean(noise))
    clean_signal = np.asarray(clean, dtype=np.float64)

    power_clean = float(np.mean(clean_signal*clean_signal))
    power_noise = float(np.mean(noise_centered*noise_centered))

    if power_clean < 1e-12 or power_noise < 1e-12:
        raise ValueError("Near-zero ECG/noise power: cannot define requested SNR")

    # snr(db) = 10*log10(power_ecg / (alpha**2 * power_em))
    # solve for alpha to get the requested ratio before the z-score
    alpha = np.sqrt(power_clean/(power_noise*10**(snr_db/10)))

    return (clean_signal + alpha*noise_centered).astype(np.float64)


# filters the mlii lead, cuts non overlapping windows and finds the beat classes in each
# rhythm label is 1 if any beat in the window is sveb, veb or f, otherwise 0
# windows with q beats are left out
# returns the filtered trace and the info of the eligible windows
def extract_record(path, record_id, sos):
    record_path = str(path/str(record_id))

    rec = wfdb.rdrecord(record_path)

    lead_names = []

    for name in rec.sig_name:
        lead_names.append(name.upper().replace(" ", ""))

    if "MLII" not in lead_names:
        raise ValueError(f"Record {record_id} has no MLII lead: {rec.sig_name}")

    if round(rec.fs) != fs:
        raise ValueError(f"Unexpected ECG sampling frequency {rec.fs}")

    lead = np.asarray(rec.p_signal[:, lead_names.index("MLII")], dtype=np.float64)

    # forward backward filtering has no phase shift, but it is offline only
    filtered = sosfiltfilt(sos, lead)

    ann = wfdb.rdann(record_path, "atr")

    beat_positions = []
    beat_classes = []
    q_positions = []

    for position, symbol in zip(ann.sample, ann.symbol):
        if symbol in aami_map:
            beat_positions.append(position)
            beat_classes.append(aami_map[symbol])

        if symbol in q_symbols:
            q_positions.append(position)

    beat_positions = np.asarray(beat_positions, dtype=int)
    q_positions = np.asarray(q_positions, dtype=int)

    windows = []

    # step is the same as the window length, so there is no overlap
    for start in range(0, len(filtered) - window + 1, window):
        stop = start + window

        left = np.searchsorted(beat_positions, start, side="left")
        right = np.searchsorted(beat_positions, stop, side="left")
        classes = beat_classes[left:right]

        q_left = np.searchsorted(q_positions, start, side="left")
        q_right = np.searchsorted(q_positions, stop, side="left")
        contains_q = q_right > q_left

        # keep only windows with at least one mapped beat and no q beat
        if len(classes) == 0 or contains_q:
            continue

        segment = filtered[start:stop]

        if not np.all(np.isfinite(segment)) or np.std(segment) < 1e-8:
            continue

        counts = {}

        for class_name in ["N", "SVEB", "VEB", "F"]:
            counts[class_name] = classes.count(class_name)

        # one sveb, veb or f is enough to call the window an arrhythmia
        rhythm_label = 0

        for class_name in classes:
            if class_name != "N":
                rhythm_label = 1

        windows.append({
            "start": start,
            "stop": stop,
            "counts": counts,
            "rhythm_label": rhythm_label,
            "ecg": segment,
        })

    return filtered, windows


# five fold cv stratified by rhythm and grouped by record
def build_folds(manifest):

    # base training windows only, before the noisy copies
    train = manifest[manifest["partition"] == "train"].reset_index(drop=True)

    splitter = StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=42)

    splits = splitter.split(
        X=train[["record_id"]],
        y=train["rhythm_label"],
        groups=train["record_id"],
    )

    fold_of = {}

    for fold, (_, val_idx) in enumerate(splits):
        val_records = train.iloc[val_idx]["record_id"].unique()

        for record_id in val_records:
            fold_of[int(record_id)] = fold

    return fold_of


# used to sort the noise regions by where they start
def region_start_of(item):
    return item[1][0]


# five disjoint cv regions in the first half of the em recording, one holdout region in the second half
# bounds are [start, stop) in the original nstdb sample numbers
# a 10 second guard separates the two halves and every neighbouring cv region
def build_noise_regions(em):
    mid = len(em)//2
    guard = 10*fs

    train_stop = mid - guard
    test_start = mid + guard

    # split the first half into 5 regions with four guards in between
    usable = train_stop - 4*guard

    if usable < 5*window:
        raise ValueError("NSTDB EM recording too short for five CV regions")

    # spread the leftover samples over the first regions
    lengths = []

    for fold in range(5):
        lengths.append(usable//5)

    for i in range(usable % 5):
        lengths[i] += 1

    regions = {}
    cursor = 0

    for fold, length in enumerate(lengths):
        regions[f"cv_{fold}"] = (cursor, cursor + length)

        cursor += length

        if fold < 4:
            cursor += guard

    assert cursor == train_stop

    regions["test"] = (test_start, len(em))

    # check that every region is long enough and none of them overlap
    ordered = sorted(regions.items(), key=region_start_of)

    for name, bounds in ordered:
        if bounds[1] - bounds[0] < window:
            raise ValueError(f"Noise region {name} is too short")

    for i in range(len(ordered) - 1):
        prev_stop = ordered[i][1][1]
        next_start = ordered[i + 1][1][0]

        assert prev_stop <= next_start, "Noise regions overlap"

    return regions


def main(args):
    # everything stays inside the same project, raw and processed are separate folders
    # the script can be run from any working folder
    project_root = Path(args.project_root).expanduser()

    # raw data is only read from the existing data/raw, everything new goes to data_5s/processed
    if args.raw_root:
        raw_root = Path(args.raw_root).expanduser()
    else:
        raw_root = project_root/"data"/"raw"

    if args.output_root:
        output_root = Path(args.output_root).expanduser()
    else:
        output_root = project_root/"data_5s"

    root = output_root/"processed"

    # never write inside the existing data folder
    protected = (project_root/"data").resolve()
    target = output_root.resolve()

    if target == protected or protected in target.parents:
        raise ValueError(f"output folder {target} is inside the existing data folder, refusing to write there")

    check_raw_data(raw_root)
    root.mkdir(parents=True, exist_ok=True)

    # 4th order butterworth bandpass, 0.5 to 50 hz at 360 hz sampling
    # sosfiltfilt runs it forward and backward (zero phase)
    sos = butter(4, [0.5, 50], btype="bandpass", fs=fs, output="sos")

    noise_record = wfdb.rdrecord(str(raw_root/"nstdb"/"em"))

    if round(noise_record.fs) != fs:
        raise ValueError(f"NSTDB em fs={noise_record.fs}, expected {fs}")

    em = np.asarray(noise_record.p_signal[:, 0], dtype=np.float64)

    if not np.all(np.isfinite(em)):
        raise ValueError("NSTDB em contains non-finite samples")

    # noise regions are set before any noisy copy is made, bounds are absolute nstdb positions
    noise_regions = build_noise_regions(em)

    for name, bounds in noise_regions.items():
        region_start = bounds[0]
        region_stop = bounds[1]
        print(f"Noise region {name}: [{region_start}, {region_stop}) ({(region_stop - region_start)/fs:.1f} s)")

    noise_pools = {}

    for name, bounds in noise_regions.items():
        noise_pools[name] = sosfiltfilt(sos, em[bounds[0]:bounds[1]])

    # fixed seed so the noise excerpts can be reproduced
    rng = np.random.default_rng(args.seed)

    partitions = [("train", train_records), ("test", test_records)]


    # pass 1: window info and the record grouped cv folds, before any clean or noisy copy exists
    # this way the copies of one window can never be split across folds
    base_rows = []

    for partition, ids in partitions:
        for record_id in ids:
            _, windows = extract_record(raw_root/"mitdb", record_id, sos)

            for w in windows:
                row = {
                    "partition": partition,
                    "record_id": record_id,
                    "start_sample": w["start"],
                    "end_sample": w["stop"],
                }

                for class_name in ["N", "SVEB", "VEB", "F"]:
                    row[f"n_{class_name}"] = w["counts"][class_name]

                row["has_non_n"] = w["rhythm_label"]
                row["rhythm_label"] = w["rhythm_label"]

                base_rows.append(row)

            print(f"{partition} record {record_id}: {len(windows)} eligible windows")

    manifest = pd.DataFrame(base_rows)

    if manifest.empty:
        raise RuntimeError("No eligible ECG windows were extracted")

    # by default the record to fold mapping of the existing 2 s data is reused, so the folds stay the same
    if args.folds_file:
        folds_file = Path(args.folds_file).expanduser()
    else:
        folds_file = project_root/"data"/"processed"/"train_cv_folds.csv"

    if folds_file.exists() and not args.new_folds:
        saved_folds = pd.read_csv(folds_file)

        folds = {}

        for record_id, fold in zip(saved_folds["record_id"], saved_folds["cv_fold"]):
            folds[int(record_id)] = int(fold)

        if sorted(folds) != sorted(train_records):
            raise ValueError(f"records in {folds_file} differ from train_records")

        print("using the existing folds from", folds_file)

    else:
        folds = build_folds(manifest)
        print("built new folds with StratifiedGroupKFold")

    # train windows get their record's fold, test windows get -1
    fold_column = []

    for partition, record_id in zip(manifest["partition"], manifest["record_id"]):
        if partition == "train":
            fold_column.append(folds[int(record_id)])
        else:
            fold_column.append(-1)

    manifest["cv_fold"] = fold_column
    manifest["base_window_id"] = np.arange(len(manifest), dtype=np.int64)

    manifest.to_csv(root/"base_window_manifest.csv", index=False)

    folds_table = pd.DataFrame({
        "record_id": list(folds.keys()),
        "cv_fold": list(folds.values()),
    })
    folds_table.to_csv(root/"train_cv_folds.csv", index=False)


    # pass 2: make the signal arrays, the clean copy and one noisy copy for every requested snr
    # all copies of a window keep the same base_window_id and record partition
    # saved as compressed shards, one per record, so the whole set is never held in ram
    shards = root/"shards"
    shards.mkdir(exist_ok=True)

    all_meta = []

    for partition, ids in partitions:
        if partition == "train":
            snrs = train_snrs
        else:
            snrs = test_snrs

        for record_id in ids:
            selected = manifest[(manifest["partition"] == partition) & (manifest["record_id"] == record_id)]

            signals = []
            quality_labels = []
            rhythm_labels = []
            base_ids = []
            snr_values = []
            noise_starts = []
            noise_region_ids = []

            # filter the whole record again, the windows are cut from it below
            rec = wfdb.rdrecord(str(raw_root/"mitdb"/str(record_id)))

            lead_names = []

            for name in rec.sig_name:
                lead_names.append(name.upper().replace(" ", ""))

            lead = np.asarray(rec.p_signal[:, lead_names.index("MLII")], dtype=np.float64)
            filtered_ecg = sosfiltfilt(sos, lead)

            for row in selected.itertuples(index=False):
                base = filtered_ecg[int(row.start_sample):int(row.end_sample)]

                # clean copy: quality 0, rhythm stays whatever the annotations say
                signals.append(zscore(base))
                quality_labels.append(0)
                rhythm_labels.append(int(row.rhythm_label))
                base_ids.append(int(row.base_window_id))
                snr_values.append(snr_clean)
                noise_starts.append(-1)
                noise_region_ids.append(-1)

                # the noise region follows the ecg fold of the record, not the snr
                if partition == "train":
                    region_id = int(row.cv_fold)
                    region_name = f"cv_{region_id}"
                else:
                    region_id = 5
                    region_name = "test"

                region_start, region_stop = noise_regions[region_name]
                pool = noise_pools[region_name]

                for snr in snrs:
                    # a new random em excerpt for every noisy copy, excerpts can overlap
                    pos = int(rng.integers(0, len(pool) - window + 1))

                    # noisy copy: quality 1 even if the rhythm is an arrhythmia
                    # unfiltered em is added to the filtered clean ecg, then z-score
                    noisy = noise_at_snr(base, pool[pos:pos + window], snr)

                    signals.append(zscore(noisy))
                    quality_labels.append(1)
                    rhythm_labels.append(int(row.rhythm_label))
                    base_ids.append(int(row.base_window_id))

                    absolute_pos = region_start + pos

                    assert absolute_pos + window <= region_stop

                    snr_values.append(float(snr))
                    noise_starts.append(absolute_pos)
                    noise_region_ids.append(region_id)

            if len(signals) == 0:
                continue

            signals = np.stack(signals).astype(np.float32)
            quality = np.asarray(quality_labels, dtype=np.uint8)

            path = shards/f"{partition}_{record_id}.npz"

            # keep both the quality and rhythm labels, plus where each sample came from
            np.savez_compressed(
                path,
                X=signals,
                y=quality,
                quality_label=quality,
                rhythm_label=np.asarray(rhythm_labels, dtype=np.uint8),
                base_window_id=np.asarray(base_ids, dtype=np.int64),
                snr_db=np.asarray(snr_values, dtype=np.float32),
                noise_start_sample=np.asarray(noise_starts, dtype=np.int64),
                noise_region_id=np.asarray(noise_region_ids, dtype=np.int8),
            )

            all_meta.append({
                "partition": partition,
                "record_id": record_id,
                "samples": len(quality),
                "clean": int(np.sum(quality == 0)),
                "noisy": int(np.sum(quality == 1)),
                "shard": str(path.relative_to(root)),
            })

            print(f"Saved {path.name}: {signals.shape}")

    pd.DataFrame(all_meta).to_csv(root/"shard_manifest.csv", index=False)


    # save all the processing choices next to the arrays
    noise_regions_samples = {}

    for key, value in noise_regions.items():
        noise_regions_samples[key] = list(value)

    config = {
        "fs": fs,
        "window_samples": window,
        "window_seconds": 5,
        "butterworth_order": 4,
        "bandpass_hz": [0.5, 50],
        "filter": "sosfiltfilt",
        "train_records": train_records,
        "test_records": test_records,
        "excluded_records": excluded_records,
        "train_snrs_db": train_snrs,
        "test_snrs_db": test_snrs,
        "clean_snr_sentinel": snr_clean,
        "seed": args.seed,
        "noise_channel": noise_record.sig_name[0],
        "noise_split": "5 guarded CV regions in first half; holdout region in second half; same NSTDB em source",
        "noise_regions_samples": noise_regions_samples,
        "noise_guard_samples": 10*fs,
        "normalization": "per-window z-score after injection",
        "noise_scaling": "per-window mean-square power; mean-centered EM",
        "aami_mapping": aami_map,
        "rhythm_label_mapping": {"Normal": 0, "Arrhythmia": 1},
        "quality_label_mapping": {"Clean_no_added_EM": 0, "EM_contaminated": 1},
        "rhythm_rule": "Arrhythmia if at least one SVEB, VEB or F beat; otherwise Normal. Exclude Q windows.",
        "warning": "SNR contamination labels are not expert clinical quality annotations; source-level noise generalization is not established.",
    }

    (root/"pipeline_config.json").write_text(json.dumps(config, indent=2))

    n_train = (manifest["partition"] == "train").sum()
    n_test = (manifest["partition"] == "test").sum()

    print("project:", project_root)
    print("raw data:", raw_root)
    print("processed:", root)
    print("shards:", shards)
    print("base windows:", len(manifest), "train:", n_train, "test:", n_test)
    print("fold record counts:", pd.Series(folds).value_counts().sort_index().to_dict())


    # audit all the saved shards, every noisy excerpt must sit inside its own region
    for meta in all_meta:
        with np.load(root/meta["shard"]) as data:
            starts = data["noise_start_sample"]
            region_ids = data["noise_region_id"]
            labels = data["quality_label"]

        assert np.all(starts[labels == 0] == -1)
        assert np.all(region_ids[labels == 0] == -1)

        for region_id in np.unique(region_ids[labels == 1]):
            if region_id == 5:
                name = "test"
            else:
                name = f"cv_{int(region_id)}"

            lower, upper = noise_regions[name]
            mask = (labels == 1) & (region_ids == region_id)

            assert np.all((starts[mask] >= lower) & (starts[mask] + window <= upper))

        if meta["partition"] == "train":
            expected_fold = folds[int(meta["record_id"])]
            assert np.all(region_ids[labels == 1] == expected_fold)
        else:
            assert np.all(region_ids[labels == 1] == 5)

    print("pass: all saved noisy excerpts belong to their own disjoint regions")


# entry point, extra arguments from jupyter are ignored
if __name__ == "__main__":
    parser = argparse.ArgumentParser()

    parser.add_argument("--project-root", type=Path, default=default_project_root,
                        help="main CS9548 project folder")
    parser.add_argument("--raw-root", type=Path, default=None,
                        help="folder with mitdb/ and nstdb/ (default: <project root>/data/raw, only read)")
    parser.add_argument("--output-root", type=Path, default=None,
                        help="output folder (default: <project root>/data_5s), the shards go to <output root>/processed/shards")
    parser.add_argument("--folds-file", type=Path, default=None,
                        help="train_cv_folds.csv to reuse (default: <project root>/data/processed/train_cv_folds.csv if it exists)")
    parser.add_argument("--new-folds", action="store_true",
                        help="build new folds with StratifiedGroupKFold instead of reusing the existing ones")
    parser.add_argument("--seed", type=int, default=42)

    args, _ = parser.parse_known_args()

    main(args)