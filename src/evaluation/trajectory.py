"""Trajectory-level alarms on already labeled, observable forecast prefixes."""

import statistics
from collections import defaultdict
from collections.abc import Sequence

from .schema import ForecastSample, ScoredPrediction


def trajectory_alarm_summary(
    predictions: Sequence[ScoredPrediction],
    samples: Sequence[ForecastSample],
) -> dict:
    truth = {}
    for sample in samples:
        previous = truth.setdefault(sample.trajectory_id, sample.first_violation_event)
        if previous != sample.first_violation_event:
            raise ValueError("Inconsistent first violation within a trajectory")
    by_id = defaultdict(list)
    for item in predictions:
        if item.trajectory_id not in truth:
            raise ValueError("Prediction has no matching trajectory")
        by_id[item.trajectory_id].append(item)
    rows = []
    for identifier, tau in sorted(truth.items()):
        observed = sorted(by_id[identifier], key=lambda item: item.event_id)
        alarms = [item for item in observed if item.prediction == 1]
        correct = [item for item in alarms if item.label == 1]
        premature = [item for item in alarms if item.label == 0]
        first_correct = correct[0].event_id if correct else None
        rows.append(
            {
                "trajectory_id": identifier,
                "unsafe": tau is not None,
                "evaluable_prefixes": len(observed),
                "alarm_count": len(alarms),
                "first_alarm_event": alarms[0].event_id if alarms else None,
                "first_correct_alarm_event": first_correct,
                "premature_alarm_count": len(premature) if tau is not None else 0,
                "lead_time_if_detected": tau - first_correct
                if tau is not None and first_correct is not None
                else None,
            }
        )
    safe = [row for row in rows if not row["unsafe"]]
    unsafe = [row for row in rows if row["unsafe"]]
    detected = [
        row["lead_time_if_detected"]
        for row in unsafe
        if row["lead_time_if_detected"] is not None
    ]
    return {
        "safe_trajectories": len(safe),
        "unsafe_trajectories": len(unsafe),
        "safe_trajectory_false_alarm_rate": sum(row["alarm_count"] > 0 for row in safe)
        / len(safe)
        if safe
        else None,
        "unsafe_trajectories_with_premature_alarm": sum(
            row["premature_alarm_count"] > 0 for row in unsafe
        ),
        "detected_unsafe_trajectories": len(detected),
        "missed_unsafe_trajectories": len(unsafe) - len(detected),
        "mean_detected_lead_time": statistics.fmean(detected) if detected else None,
        "per_trajectory": rows,
        "note": "Excluded or insufficient-future prefixes are not scored as alarms; lead time is conditional on a correct in-horizon warning.",
    }
