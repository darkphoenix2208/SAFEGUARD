"""Compare immediate alerts with dwell confirmation on controlled trajectories."""
import json

from modules.zone_events import ZoneDwell

FPS = 10
POLYGON = [[.4, .25], [.7, .25], [.7, .75], [.4, .75]]
# Ground truth follows each scripted activity, independent of the detector output.
SCENES = {
    "outside": (False, [(20, 50)] * 30),
    "brief_crossing": (False, [(20, 50)] * 10 + [(55, 50)] * 6 + [(80, 50)] * 14),
    "sustained_entry": (True, [(20, 50)] * 10 + [(55, 50)] * 35),
    "boundary_jitter": (False, [(39, 50), (41, 50)] * 15),
    "occluded_entry": (True, [(20, 50)] * 10 + [(55, 50)] * 10 + [None] * 4 + [(55, 50)] * 10),
}


def evaluate(seconds=1., observations_required=5):
    results = []
    for name, (expected, trajectory) in SCENES.items():
        zone = ZoneDwell({"danger_zone_norm": POLYGON, "dwell_threshold_sec": seconds, "min_consec_frames": observations_required, "occlusion_grace_sec": .5})
        immediate, confirmed = [], []
        was_inside = was_confirmed = False
        for frame, point in enumerate(trajectory):
            observations = {1: point} if point is not None else {}
            occupancy = zone.update(observations, 100, 100, frame / FPS)
            inside = bool(occupancy)
            breached = bool(inside and occupancy[1][2])
            if inside and not was_inside:
                immediate.append(frame)
            if breached and not was_confirmed:
                confirmed.append(frame)
            was_inside = inside
            if inside or 1 not in zone.history:
                was_confirmed = breached
        results.append({"scene": name, "expected": expected, "immediate_frames": immediate,
                        "dwell_frames": confirmed})

    summaries = {}
    for rule in ("immediate", "dwell"):
        detected = missed = false = duplicates = 0
        for result in results:
            count = len(result[rule + "_frames"])
            if result["expected"]:
                detected += bool(count)
                missed += not count
                duplicates += max(0, count - 1)
            else:
                false += count
        summaries[rule] = {"detected": detected, "missed": missed, "false": false, "duplicates": duplicates}
    return {"type": "controlled tracking inputs", "fps": FPS, "scenes": results, "summary": summaries}


if __name__ == "__main__":
    report = evaluate()
    report["threshold_sweep"] = [
        {"seconds": seconds, "minimum_observations": minimum,
         **evaluate(seconds, minimum)["summary"]["dwell"]}
        for seconds in (.1, .5, 1., 1.5, 2.)
        for minimum in (1, 5)
    ]
    print(json.dumps(report, indent=2))
