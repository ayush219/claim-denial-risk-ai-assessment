from pathlib import Path
import json
import joblib
import pandas as pd

ROOT = Path(__file__).resolve().parent
bundle = joblib.load(ROOT / "models/denial_model.joblib")
metrics = json.loads((ROOT / "outputs/metrics.json").read_text())
pred = pd.read_csv(ROOT / "outputs/predictions_current_claims.csv")
assert bundle["selected_model"] == "rank_ensemble"
assert abs(sum(bundle["weights"].values()) - 1.0) < 1e-9
assert len(pred) == 500
assert pred["denial_probability"].between(0, 1).all()
assert pred["claim_id"].is_unique
assert metrics["test"]["capture_at_25"] >= 0.45
assert pred.nlargest(10, "denial_probability")["explanation"].str.len().gt(0).all()
print("Smoke tests passed.")
