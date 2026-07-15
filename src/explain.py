from __future__ import annotations
import os
import numpy as np
import pandas as pd
import shap

FRIENDLY={
'auth_gap':'required prior authorization is not on file','referral_gap':'a required referral is not on file',
'missing_documentation_flag':'supporting documentation appears incomplete','eligibility_verified':'insurance eligibility was not verified',
'is_in_network':'the provider is out of network','days_to_submit':'the claim was submitted later than typical',
'submission_over_30_days':'submission occurred more than 30 days after service','payment_to_billed_ratio':'the expected payment is low relative to billed charges',
'prior_auth_required':'prior authorization is required','has_prior_auth':'prior authorization status','referral_required':'a referral is required','referral_present':'referral status'}

def local_risk_factors(pipeline, X: pd.DataFrame, n=3):
    prep=pipeline.named_steps['preprocessor']; model=pipeline.named_steps['model']
    z=prep.transform(X); names=np.array(prep.get_feature_names_out())
    if hasattr(model, 'coef_'):
        vals = z * model.coef_[0]
    else:
        explainer=shap.TreeExplainer(model); vals=explainer.shap_values(z)
        if isinstance(vals,list): vals=vals[1]
    factors=[]
    for i,row in enumerate(vals):
        order=np.argsort(-row)
        chosen=[]
        for j in order:
            if row[j] <= 0: continue
            raw=names[j]
            base=raw
            for key in FRIENDLY:
                if raw==key or raw.startswith(key+'_'): base=key; break
            text=FRIENDLY.get(base, raw.replace('_',' '))
            if base=='eligibility_verified' and X.iloc[i].get(base,1)==1: continue
            if base=='is_in_network' and X.iloc[i].get(base,1)==1: continue
            if text not in chosen: chosen.append(text)
            if len(chosen)==n: break
        factors.append(chosen or ['the model identified a combination of claim characteristics'])
    return factors

def deterministic_explanation(prob, factors):
    joined=', '.join(factors[:-1])+(' and '+factors[-1] if len(factors)>1 else factors[0])
    action='Review the highlighted fields and correct or confirm them before submission.'
    return f"This claim has an estimated {prob:.0%} denial risk, mainly because {joined}. {action} This is a risk estimate, not a guarantee of denial."

def low_risk_explanation(prob):
    return f"This claim has a relatively low estimated denial risk ({prob:.0%}), and no major preventable issue stands out in the available fields. Proceed with normal checks; this is a risk estimate, not a guarantee of payment."
