"""turns a score every hour into alarms, and counts the ones that helped and the ones that did not."""
import numpy as np
import pandas as pd

USEFUL = 24   # an alarm counts if sepsis started within this many hours after it
QUIET = 6     # after an alarm, that patient stays quiet for this long. nobody needs the same alarm every hour
PATIENTS_EACH = 8  # patients one ward nurse looks after


def ring(table, score, threshold):
    """the rows where an alarm goes off."""
    rows, last_patient, quiet_until = [], None, -1
    patients, hours, scores = table["patient"].to_numpy(), table["hour"].to_numpy(), np.asarray(score)
    for i in np.flatnonzero(scores >= threshold):
        if patients[i] != last_patient:
            last_patient, quiet_until = patients[i], -1
        if hours[i] >= quiet_until:
            rows.append(i)
            quiet_until = hours[i] + QUIET
    return table.iloc[rows]


def count(table, score, threshold):
    alarms = ring(table, score, threshold)
    before = alarms["onset"] - alarms["hour"]
    useful = alarms[before <= USEFUL]
    earliest = (useful["onset"] - useful["hour"]).groupby(useful["patient"]).max()
    septic = table.loc[table["onset"].notna(), "patient"].nunique()
    days = len(table) / 24
    false = len(alarms) - len(useful)
    return {"patients": table["patient"].nunique(), "septic": septic, "caught": len(earliest), "share": len(earliest) / septic,
            "hours_early": float(earliest.median()) if len(earliest) else 0.0, "false_a_nurse_a_day": false / days * PATIENTS_EACH,
            "alarms": len(alarms), "right": len(useful) / max(len(alarms), 1)}


def threshold_for(table, score, budget):
    """the lowest threshold that keeps false alarms inside the budget."""
    choices = np.unique(np.quantile(score, np.linspace(0.5, 0.9999, 400)))
    low, high = 0, len(choices) - 1
    while low < high:
        middle = (low + high) // 2
        if count(table, score, choices[middle])["false_a_nurse_a_day"] <= budget:
            high = middle
        else:
            low = middle + 1
    return float(choices[low])


def news2(table):
    """the early warning score NHS wards use, as much of it as this data allows.

    it leaves out two parts, whether the patient is on oxygen and how alert they are, because the file has neither.
    """
    now = table.groupby("patient", sort=False)[["HR", "O2Sat", "Temp", "SBP", "Resp"]].ffill()

    def points(sign, edges, scores):
        value = now[sign].to_numpy()
        given = np.array(scores)[np.digitize(value, edges)]
        return np.where(np.isnan(value), 0, given)
    return (points("Resp", [8.5, 11.5, 20.5, 24.5], [3, 1, 0, 2, 3]) + points("O2Sat", [91.5, 93.5, 95.5], [3, 2, 1, 0])
            + points("SBP", [90.5, 100.5, 110.5, 219.5], [3, 2, 1, 0, 3]) + points("HR", [40.5, 50.5, 90.5, 110.5, 130.5], [3, 1, 0, 1, 2, 3])
            + points("Temp", [35.05, 36.05, 38.05, 39.05], [3, 1, 0, 1, 2])).astype(float)
