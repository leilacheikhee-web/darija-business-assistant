"""Fail the build when a change makes the assistant worse.

A gate file lists, for each metric, a minimum ("min") or a maximum ("max"). The metric names
are the ones tracking.flatten produces, such as "all/top1" or "all/answered_wrong".
"""
import json


def check(metrics, gate_path):
    gate = json.load(open(gate_path, encoding="utf-8"))
    failures = []
    for name, rule in gate["metrics"].items():
        value = metrics.get(name)
        if value is None:
            failures.append(f"{name}: missing")
        elif "min" in rule and value < rule["min"]:
            failures.append(f"{name}: {value} is below the minimum {rule['min']}")
        elif "max" in rule and value > rule["max"]:
            failures.append(f"{name}: {value} is above the maximum {rule['max']}")
    if failures:
        print("EVAL GATE FAILED")
        for f in failures:
            print("  " + f)
        return 1
    print(f"EVAL GATE PASSED ({len(gate['metrics'])} checks)")
    return 0
