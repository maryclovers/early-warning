"""turns the public intensive care records into one tidy table for each hospital.

python data.py downloads 40,336 small files, so it takes a while the first time.
"""
import re
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from urllib.request import urlopen

import numpy as np
import pandas as pd

HERE = Path(__file__).parent
LISTING = "https://physionet.org/files/challenge-2019/1.0.0/training/training_set{}/"
FILES = "https://physionet-open.s3.amazonaws.com/challenge-2019/1.0.0/training/training_set{}/{}"
SIGNS = ["HR", "O2Sat", "Temp", "SBP", "Resp"]  # what a bedside monitor or a wrist sensor could give you
LABEL_STARTS_EARLY = 6  # the file marks sepsis from 6 hours before the doctors' time, so i add them back


def fetch(address):
    for wait in (1, 3, 9, 0):
        try:
            return urlopen(address, timeout=60).read()
        except OSError:
            time.sleep(wait)
    raise SystemExit(f"could not download {address}")


def download(hospital):
    folder = HERE / "data" / hospital
    folder.mkdir(parents=True, exist_ok=True)
    names = sorted(set(re.findall(r"p\d+\.psv", fetch(LISTING.format(hospital)).decode())))

    def one(name):
        if not (folder / name).exists():
            (folder / name).write_bytes(fetch(FILES.format(hospital, name)))
    with ThreadPoolExecutor(24) as pool:
        list(pool.map(one, names))
    tables = []
    for name in names:
        table = pd.read_csv(folder / name, sep="|", usecols=SIGNS + ["Age", "ICULOS", "SepsisLabel"])
        table.insert(0, "patient", name[:-4])
        tables.append(table)
    pd.concat(tables, ignore_index=True).to_pickle(HERE / "data" / f"{hospital}.pkl")


def onset_hours(table):
    """the hour each patient got sepsis, for the ones who did. counted from their own first hour."""
    hour = table.groupby("patient").cumcount()
    first = hour[table["SepsisLabel"] == 1].groupby(table["patient"]).min()
    return first + LABEL_STARTS_EARLY


def load(hospital, first_hours=4):
    """one row an hour. stops when sepsis starts, because a warning after that is no use to anybody.

    people who already had sepsis when they arrived, or in the first few hours, are left out. there was nothing to warn about.
    """
    path = HERE / "data" / f"{hospital}.pkl"
    if not path.exists():
        raise SystemExit("no data yet. run python data.py first.")
    table = pd.read_pickle(path)
    table["hour"] = table.groupby("patient").cumcount()
    onset = onset_hours(table)
    # a label that starts in their first hour could mean it began before the record did
    first_label = onset - LABEL_STARTS_EARLY
    too_soon = onset.index[(onset < first_hours + LABEL_STARTS_EARLY) | (first_label == 0)]
    table = table[~table["patient"].isin(too_soon)].copy()
    table["onset"] = table["patient"].map(onset)
    return table[~(table["hour"] >= table["onset"])].reset_index(drop=True)


def features(table):
    """what the model sees each hour. only ever that hour and the ones before it."""
    by = table.groupby("patient", sort=False)
    out = {"Age": table["Age"]}
    for sign in SIGNS:
        now = by[sign].ffill()
        out[sign] = now
        seen = table["hour"].where(table[sign].notna()).groupby(table["patient"], sort=False).ffill()
        out[f"{sign} age"] = table["hour"] - seen  # hours since anybody checked
        own = now.groupby(table["patient"], sort=False)
        out[f"{sign} change in 6 hours"] = now - own.shift(6)
        out[f"{sign} from their own usual"] = now - own.expanding().mean().reset_index(level=0, drop=True).reindex(table.index)
        rolling = own.rolling(12, min_periods=1)
        out[f"{sign} highest in 12 hours"] = rolling.max().reset_index(level=0, drop=True).reindex(table.index)
        out[f"{sign} lowest in 12 hours"] = rolling.min().reset_index(level=0, drop=True).reindex(table.index)
    out["heart rate over blood pressure"] = out["HR"] / out["SBP"].replace(0, np.nan)
    return pd.DataFrame(out)


if __name__ == "__main__":
    for hospital in sys.argv[1:] or "AB":
        download(hospital)
        print(f"hospital {hospital} is in data/{hospital}.pkl")
