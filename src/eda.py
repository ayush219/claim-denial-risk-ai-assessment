from pathlib import Path
import pandas as pd
ROOT=Path(__file__).resolve().parents[1]
df=pd.read_csv(ROOT/'data/claims_history.csv')
rows=[]
for col in ['missing_documentation_flag','eligibility_verified','is_in_network','prior_auth_required','referral_required']:
 for value,g in df.groupby(col): rows.append({'feature':col,'value':value,'claims':len(g),'denial_rate':g.is_denied.mean()})
pd.DataFrame(rows).to_csv(ROOT/'outputs/eda_rates.csv',index=False)
print(pd.DataFrame(rows).to_string(index=False))
