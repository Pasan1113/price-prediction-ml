import json
from pathlib import Path
d=json.loads(Path(".retraining/decision.json").read_text())
print(f"**Decision:** {d['decision']}")
print(f"\nNew observed dates: {d['new_observed_dates']} | Dataset latest: {d['dataset_latest']} | Current model trained through: {d['incumbent_trained_through']}")
if "results" in d:
    print(f"\nQuality gate passed: {d['gate_passed']} | Normalized candidate MAE: {d['normalized_candidate_mae']:.4f} | Incumbent: {d['normalized_incumbent_mae']:.4f}")
    print("\n| Vegetable | Horizon | Candidate | Candidate MAE | Incumbent refit MAE | Baseline MAE | Passed |")
    print("|---|---:|---|---:|---:|---:|---|")
    for r in d["results"]:
        print(f"| {r['vegetable']} | {r['days']} | {r['method']} | {r['candidate_mae']:.2f} | {r['incumbent_mae']:.2f} | {r['baseline_mae']:.2f} | {r['passed']} |")
    print("\nRetrospective holdout (LKR/kg); incumbent configuration refitted on same pre-holdout data. Not an independent prospective guarantee.")
