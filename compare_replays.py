"""Compare event accuracy and performance for two Safeguard suite runs."""
import argparse
import json
from pathlib import Path


def compare(baseline, candidate):
    digest = baseline.get("manifest_sha256")
    if not digest or digest != candidate.get("manifest_sha256"):
        raise ValueError("Reports must use the same replay manifest")
    if not baseline.get("environment") or baseline["environment"] != candidate.get("environment"):
        raise ValueError("Reports must use the same recorded environment")

    def by_name(report):
        cases = {case["name"]: case for case in report["cases"]}
        if len(cases) != len(report["cases"]):
            raise ValueError("Replay names must be unique")
        return cases

    before, after = by_name(baseline), by_name(candidate)
    if before.keys() != after.keys():
        raise ValueError("Reports have different replay cases")

    def metrics(case):
        return {
            "missed_events": len(case["missed"]),
            "unexpected_alerts": len(case["unexpected"]),
            "processing_fps": case["processing_fps"],
            "frame_latency_p95_ms": case.get("frame_latency_p95_ms"),
        }

    rows = []
    for name, previous in before.items():
        current = after[name]
        if previous["frames"] != current["frames"]:
            raise ValueError(f"Frame counts differ for {name}")
        old, new = metrics(previous), metrics(current)
        rows.append({
            "name": name,
            "baseline": old,
            "candidate": new,
            "delta": {
                key: round(new[key] - value, 3)
                if value is not None and new[key] is not None else None
                for key, value in old.items()
            },
        })
    return {
        "manifest_sha256": digest, "environment": baseline["environment"],
        "baseline_configuration": baseline["configuration"],
        "candidate_configuration": candidate["configuration"], "cases": rows,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("baseline", type=Path)
    parser.add_argument("candidate", type=Path)
    args = parser.parse_args()
    try:
        report = compare(*(json.loads(path.read_text(encoding="utf-8"))
                           for path in (args.baseline, args.candidate)))
    except (OSError, ValueError, TypeError, KeyError) as error:
        parser.error(str(error))
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
