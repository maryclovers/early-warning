import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).parent.parent))
from alarms import count, news2, ring
from data import SIGNS, features


def ward(*patients):
    """each patient is (hours in hospital, hour sepsis starts or None)."""
    rows = [{"patient": f"p{n}", "hour": h, "onset": np.nan if onset is None else onset, "Age": 60, "HR": 80.0, "O2Sat": 97.0, "Temp": 36.8, "SBP": 125.0, "Resp": 16.0}
            for n, (hours, onset) in enumerate(patients) for h in range(hours)]
    return pd.DataFrame(rows)


def test_one_alarm_keeps_quiet_for_six_hours():
    assert ring(ward((13, None)), np.ones(13), 0.5)["hour"].tolist() == [0, 6, 12]


def test_quiet_time_belongs_to_one_patient():
    assert ring(ward((2, None), (2, None)), np.ones(4), 0.5)["patient"].tolist() == ["p0", "p1"]


def test_an_alarm_two_days_early_is_a_false_alarm():
    table = ward((60, 60))
    score = np.zeros(60)
    score[10] = 1
    r = count(table, score, 0.5)
    assert r["caught"] == 0 and r["alarms"] == 1 and r["false_a_nurse_a_day"] == pytest.approx(1 / (60 / 24) * 8)
    score[40] = 1
    r = count(table, score, 0.5)
    assert r["caught"] == 1 and r["hours_early"] == 20


def test_the_model_never_sees_the_future():
    table = ward((30, None))
    rng = np.random.default_rng(0)
    table[SIGNS] = rng.normal(100, 10, size=(30, 5))
    whole = features(table)
    for hour in (0, 5, 17):
        only_so_far = features(table.iloc[: hour + 1])
        pd.testing.assert_series_equal(whole.iloc[hour], only_so_far.iloc[hour])


def test_one_patient_does_not_leak_into_the_next():
    table = ward((10, None), (10, None))
    table.loc[table["patient"] == "p1", "HR"] = np.nan
    assert features(table)["HR"].iloc[10:].isna().all()


def test_news2_on_a_well_patient_and_an_ill_one():
    table = ward((1, None), (1, None))
    table.loc[1, ["HR", "O2Sat", "Temp", "SBP", "Resp"]] = [135, 90, 39.5, 88, 27]
    assert news2(table).tolist() == [0, 3 + 3 + 2 + 3 + 3]


@pytest.mark.parametrize("sign, value, points", [("Resp", 8, 3), ("Resp", 9, 1), ("Resp", 20, 0), ("Resp", 21, 2), ("Resp", 25, 3), ("O2Sat", 91, 3), ("O2Sat", 93, 2), ("O2Sat", 95, 1), ("O2Sat", 96, 0),
                                                 ("SBP", 90, 3), ("SBP", 100, 2), ("SBP", 110, 1), ("SBP", 219, 0), ("SBP", 220, 3), ("HR", 40, 3), ("HR", 50, 1), ("HR", 90, 0), ("HR", 91, 1), ("HR", 130, 2), ("HR", 131, 3),
                                                 ("Temp", 35.0, 3), ("Temp", 36.0, 1), ("Temp", 38.0, 0), ("Temp", 38.1, 1), ("Temp", 39.1, 2)])
def test_news2_edges(sign, value, points):
    table = ward((1, None))
    table[sign] = float(value)
    assert news2(table)[0] == points
