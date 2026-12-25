from pathlib import Path
import pandas as pd
import matplotlib.pyplot as plt
p=Path(__file__).parent
df=pd.read_json(p/'results.jsonl',lines=True)
metrics=['accuracy','macro_f1','seconds','input_tokens','output_tokens','total_tokens','requests','invalid','load_seconds']
s=df.groupby(['experiment','model','slot'])[metrics].agg(['mean','std']); s.columns=['_'.join(c) for c in s.columns]; s.to_csv(p/'summary.csv'); print(s.to_string())
for m in ['accuracy','seconds','total_tokens']:
    ax=s[m+'_mean'].plot.bar(figsize=(12,5),title=m); ax.set_ylabel(m); plt.tight_layout(); plt.savefig(p/(m+'.png')); plt.close()
