from pathlib import Path
import json
import joblib
import pandas as pd
from src.features import engineer_features
from src.modeling import ensemble_probability
from src.explain import local_risk_factors, deterministic_explanation, low_risk_explanation

ROOT = Path(__file__).resolve().parents[1]
bundle = joblib.load(ROOT / "models/denial_model.joblib")
cfg = json.loads((ROOT / "outputs/metrics.json").read_text())
df = pd.read_csv(ROOT / "data/current_claims.csv")
X = engineer_features(df)
component_probs = {name: model.predict_proba(X)[:, 1] for name, model in bundle["models"].items()}
p = ensemble_probability(component_probs, bundle["weights"])

# Use the dominant interpretable component for local driver explanations.
explanation_model = bundle["models"]["logistic_regression"]
factors = local_risk_factors(explanation_model, X)
out = pd.DataFrame({"claim_id": df.claim_id, "denial_probability": p})
out["predicted_denial"] = (out.denial_probability >= cfg["threshold"]).astype(int)
out["risk_tier"] = pd.cut(out.denial_probability, [-1, .30, .60, 1.01], labels=["Low", "Medium", "High"])
out["top_risk_factors"] = ["; ".join(x) for x in factors]
out["explanation"] = [low_risk_explanation(prob) if prob < .30 else "" for prob in p]
for i in out.nlargest(10, "denial_probability").index:
    out.loc[i, "explanation"] = deterministic_explanation(out.loc[i, "denial_probability"], factors[i])
out = out.sort_values("denial_probability", ascending=False)
out.to_csv(ROOT / "outputs/predictions_current_claims.csv", index=False)
print(out.head(10).to_string(index=False))
