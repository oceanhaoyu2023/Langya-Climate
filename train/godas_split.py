"""Calendar checks for GODAS 12-input/24-target monthly hindcasts.

Table S2: fine-tuning 1980-01 through 1999-12; 2000 is available for
initialization only; verification 2001-01 through 2024-12.
The filename's numeric prefix must be the zero-based INPUT START month
from 1980-01, not the final input or target month.
"""
import os
import re

INPUT_MONTHS = 12
TARGET_MONTHS = 24
FINETUNE_FIRST_START = 0
FINETUNE_LAST_START = 204  # 239 - (12 + 24 - 1)
TEST_FIRST_START = 240     # 2000-01 input; 2001-01 first target
TEST_LAST_START = 504      # 2022-01 input; 2024-12 last target


def _month_index(value):
    year, month = int(value[:4]), int(value[4:])
    if not 1 <= month <= 12:
        raise ValueError(f"Invalid calendar month: {value}")
    return (year - 1980) * 12 + month - 1


def godas_start_index(path):
    """Validate filename dates before accepting a numerical split index."""
    name = os.path.basename(path)
    raw = re.fullmatch(r"(\d+)_.+?_(\d{6})-(\d{6})\.npy", name)
    generated = re.fullmatch(
        r"(\d+)_In_(\d{6})-(\d{6})_Out_(\d{6})-(\d{6})\.nc", name
    )
    match = raw or generated
    if match is None:
        raise ValueError(f"Unrecognized GODAS sample filename: {name}")
    index = int(match[1])
    start, end = _month_index(match[2]), _month_index(match[3])
    if index != start or end != start + INPUT_MONTHS - 1:
        raise ValueError(f"GODAS index/date or 12-month history mismatch: {name}")
    if generated is not None:
        first_target, last_target = _month_index(match[4]), _month_index(match[5])
        if first_target != end + 1 or last_target != end + TARGET_MONTHS:
            raise ValueError(f"GODAS 24-month target date mismatch: {name}")
    return index


def filter_hindcast_dataset(dataset):
    """Keep input/output pairs aligned for the 265 complete test windows."""
    if len(dataset.files_input) != len(dataset.files_output):
        raise ValueError("Input/output file lists are not aligned")
    pairs = [(x, y) for x, y in zip(dataset.files_input, dataset.files_output)
             if TEST_FIRST_START <= godas_start_index(x) <= TEST_LAST_START]
    if not pairs:
        raise ValueError("No eligible 2001-2024 GODAS hindcasts")
    dataset.files_input, dataset.files_output = map(list, zip(*pairs))


def filter_hindcast_moe_dataset(dataset):
    """Keep only complete 24-month test forecasts for Stage III inference."""
    dataset.files = [f for f in dataset.files
                     if TEST_FIRST_START <= godas_start_index(f) <= TEST_LAST_START]
    if not dataset.files:
        raise ValueError("No eligible 2001-2024 GODAS hindcasts")
