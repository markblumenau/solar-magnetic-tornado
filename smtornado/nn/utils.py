import datetime
import glob
import os
import re
import warnings
from pathlib import Path

from omegaconf import DictConfig
from torch import optim

# Because WandB has issues
# See https://github.com/wandb/wandb/issues/982


def flatten_json(json_like):
    json_out = json_like
    if type(json_out) is dict:
        for key, value in list(json_out.items()):
            if type(value) is dict:
                flatten_json(value)
                json_out.pop(key)
                for key_inner, value_inner in value.items():
                    json_out[key + "." + key_inner] = value_inner
    return json_out


def get_optimizer(model_parameters, cfg: DictConfig):
    optimizer_algo = cfg.optim.get("optim_type", "Adam")
    lr = cfg.optim.get("lr", None)
    if optimizer_algo == "Adam" or optimizer_algo is None:
        return (
            optim.Adam(model_parameters, lr=lr)
            if lr is not None
            else optim.Adam(model_parameters)
        )
    elif optimizer_algo == "SGD":
        return (
            optim.SGD(model_parameters, lr=lr)
            if lr is not None
            else optim.SGD(model_parameters, lr=1e-2)
        )
    else:
        warnings.warn(
            "An unknown optimizer was requested, defaulting to Adam.", stacklevel=2
        )
        return optim.Adam(model_parameters)


def get_save_name(model, cfg: DictConfig = None):
    save_name = cfg.model.get("save_name", True)

    if type(save_name) is str:
        if model.model_type != "video":
            warnings.warn(
                "You might want to save imgsz of the YOLO model separately.",
                stacklevel=2,
            )
        return save_name

    elif save_name:
        if model.model_type == "video":
            return Path(
                f"model_{model.model_type}_{int(datetime.datetime.now().timestamp())}.ptv"
            )
        else:
            return Path(
                f"model_{model.model_type}_{int(datetime.datetime.now().timestamp())}_{model.imgsz}.pt"
            )
    else:
        warnings.warn(
            "The model won't be saved.",
            stacklevel=2,
        )

    return False


def get_original_name(query, names):
    true_query = query.split("/")[-1].split("_")[0]
    for name in names:
        if true_query in name:
            return name
    return None


def parse_filename(filename):
    base = os.path.basename(filename)
    base = os.path.splitext(base)[0]
    m = re.match(r"(\d{4}-\d{2}-\d{2}T\d{6}Z)_(\d+)", base)
    if not m:
        return None
    time_str, segment = m.groups()
    try:
        timestamp = datetime.datetime.strptime(time_str, "%Y-%m-%dT%H%M%SZ")
    except ValueError:
        return None
    return timestamp, segment


def group_files_by_segment(file_list):
    groups = {}
    for file in file_list:
        parsed = parse_filename(file)
        if parsed is None:
            continue
        timestamp, segment = parsed
        groups.setdefault(segment, []).append((timestamp, file))
    for segment in groups:
        groups[segment].sort(key=lambda tup: tup[0])
    return groups


def get_contiguous_sequences(sorted_entries, expected_gap, epsilon_delta):
    sequences = []
    if not sorted_entries:
        return sequences
    current_seq = [sorted_entries[0]]
    for prev, curr in zip(sorted_entries, sorted_entries[1:], strict=True):
        gap = curr[0] - prev[0]
        if abs(gap - expected_gap) <= epsilon_delta:
            current_seq.append(curr)
        else:
            sequences.append(current_seq)
            current_seq = [curr]
    sequences.append(current_seq)
    return sequences


def form_batches(
    file_list_or_pattern,
    L,
    T_minutes,
    OVERLAP,
    epsilon=0,
    epsilon_unit="s",
    verbose=False,
):

    if isinstance(file_list_or_pattern, str):
        file_list = glob.glob(file_list_or_pattern)
    else:
        file_list = file_list_or_pattern

    expected_gap = datetime.timedelta(minutes=T_minutes)

    if epsilon_unit.lower().startswith("m"):
        epsilon_delta = datetime.timedelta(minutes=epsilon)
    else:
        epsilon_delta = datetime.timedelta(seconds=epsilon)

    groups = group_files_by_segment(file_list)
    all_batches = []

    for segment, entries in groups.items():
        sequences = get_contiguous_sequences(entries, expected_gap, epsilon_delta)
        for seq in sequences:
            if len(seq) < L:
                continue
            step = L - OVERLAP
            for i in range(0, len(seq) - L + 1, step):
                batch = seq[i : i + L]
                valid = True
                for j in range(1, L):
                    gap = batch[j][0] - batch[j - 1][0]
                    if abs(gap - expected_gap) > epsilon_delta:
                        valid = False
                        break
                if not valid:
                    continue
                all_batches.append([fname for (_, fname) in batch])
            num_full_batches = (len(seq) - L) // step + 1
            used_frames = (num_full_batches - 1) * step + L
            leftover = len(seq) - used_frames
            if leftover and verbose:
                warnings.warn(
                    f"Segment {segment}: {leftover} frame(s) left unused under your settings.",
                    stacklevel=2,
                )

    if not len(all_batches):
        warnings.warn(
            "No valid batches could be formed. Check that the image gaps match the provided T value (within epsilon tolerance).",
            stacklevel=2,
        )
        return None

    return all_batches
