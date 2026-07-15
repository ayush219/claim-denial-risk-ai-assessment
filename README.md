# Claim Denial Risk Prediction + GenAI Explanations

GitHub-ready solution for the AI/ML hiring assessment. The project predicts denial risk, prioritizes the 25% of claims that can be manually reviewed, identifies local risk drivers, and creates grounded analyst-facing explanations.

## Verified final results

The final model is a validation-selected **rank ensemble** containing 95% Logistic Regression and 5% Random Forest ranking scores. The test split was used once after model and weight selection.

| Test metric | Result |
|---|---:|
| ROC-AUC | 0.707 |
| PR-AUC | 0.527 |
| Denial capture in top 25% | **50.0%** |
| Lift over random top-25% review | **2.00x** |
| Recall at selected threshold | 86.4% |
| Precision at selected threshold | 31.6% |
| F1 | 0.463 |
| Validation-selected threshold | 0.289 |

Compared with the first baseline submission, the enhanced version raises denial capture from 49.3% to 50.0%, PR-AUC from 0.524 to 0.527, and recall from 83.6% to 86.4%. The improvement is intentionally reported as modest because the dataset is small and model selection must not use the test set.

## Models evaluated

- Class-weighted Logistic Regression
- Random Forest
- Extra Trees
- XGBoost
- LightGBM
- Validation-selected rank ensemble

More complex models were retained in the comparison even though they did not outperform the ensemble. This is important evidence that model complexity alone does not guarantee better generalization on a small synthetic dataset.

## Business objective

The operations team can review only 25% of claims. The primary metric is therefore **denial capture at top 25%**: the percentage of all actual denials found in the highest-ranked quarter of claims. PR-AUC is also emphasized because denials are the minority class. A separate threshold is selected by maximizing validation F2, favoring recall over precision.

## Repository structure

```text
claim-denial-assessment/
├── data/
│   ├── claims_history.csv
│   └── current_claims.csv
├── models/
│   └── denial_model.joblib
├── outputs/
│   ├── predictions_current_claims.csv
│   ├── metrics.json
│   ├── model_comparison_validation.csv
│   └── eda_rates.csv
├── prompts/
│   └── explanation_prompt.txt
├── reports/
│   └── Claim_Denial_Assessment_Report.pdf
├── src/
│   ├── eda.py
│   ├── features.py
│   ├── modeling.py
│   ├── train.py
│   ├── tune.py
│   ├── explain.py
│   └── score.py
├── .env.example
├── .gitignore
├── main.py
├── requirements.txt
└── tests_smoke.py
```

## Run locally

```bash
python -m venv .venv
source .venv/bin/activate          # Windows: .venv\Scripts\activate
pip install -r requirements.txt
python main.py
python tests_smoke.py
```

Run stages individually:

```bash
python -m src.eda
python -m src.train
python -m src.score
python -m src.tune
```

## Leakage-safe feature engineering

The model excludes `claim_id`, `split`, `is_denied`, and `denial_reason`. The last two are outcomes unavailable at scoring time. Engineered predictors include:

- expected-payment-to-billed ratio
- missing prior-authorization gap
- missing referral gap
- submission over 30 days
- service year and month

Categorical features are one-hot encoded inside the fitted pipeline. Numeric features are median-imputed; Logistic Regression inputs are standardized.

## Model selection and tuning

All candidate models are fitted on `train` and compared on `validation`. Selection is ordered by:

1. denial capture at top 25%
2. PR-AUC
3. ROC-AUC

The ensemble weights are selected using validation predictions only. After selection, its component models are refitted on `train + validation`, and the untouched test split is evaluated once. Search spaces are documented in `src/tune.py`.

## Prediction output

`outputs/predictions_current_claims.csv` contains:

- `claim_id`
- `denial_probability`
- `predicted_denial`
- `risk_tier`
- `top_risk_factors`
- `explanation`

The ten highest-risk claims receive full explanations. Low-risk claims receive a conservative fallback message. The system never claims that denial is certain.

## GenAI design

The explanation prompt is grounded only in model probability, local feature contributions, and claim fields. It instructs the LLM to:

- use plain language
- avoid unsupported clinical or payer-policy claims
- provide one actionable pre-submission recommendation
- state that the prediction is probabilistic

A deterministic fallback is included, so the project runs without API credentials. Set credentials through environment variables only; never commit secrets.

## Upload to GitHub

```bash
git init
git add .
git commit -m "Complete claim denial prediction assessment"
git branch -M main
git remote add origin https://github.com/<YOUR_USERNAME>/<REPOSITORY_NAME>.git
git push -u origin main
```

Recommended repository name: `claim-denial-risk-ai-assessment`.

## Limitations

The dataset is synthetic, small, and temporally limited. Before production deployment, the solution would require probability calibration, payer and provider drift monitoring, fairness checks, cost-sensitive threshold validation, workflow A/B testing, and human review of generated explanations.
