import json,time,requests,random
from pathlib import Path
import pandas as pd
from sklearn.metrics import accuracy_score,f1_score
root=Path(__file__).resolve().parent; rows=json.loads((root/'test.json').read_text()); gold=[r['label'] for r in rows]
EN='Classify the overall sentiment of each Russian movie review. P = positive, N = negative. Consider irony and contrast. Return labels in input order.'
RU='Определи итоговую тональность каждого отзыва о фильме. P — положительная, N — отрицательная. Учитывай иронию и противопоставление. Верни метки в исходном порядке.'
SHORT='Movie sentiment: P positive, N negative. Input order.'
def call(model,prompt,chunk,structured=True):
    n=len(chunk); payload={'model':model,'stream':False,'messages':[{'role':'system','content':prompt},{'role':'user','content':'\n'.join(f'{i+1}. {r["text"]}' for i,r in enumerate(chunk))}],'options':{'temperature':0,'seed':42,'num_predict':128,'num_ctx':2048},'keep_alive':'10m'}
    if structured: payload['format']={'type':'object','properties':{'labels':{'type':'array','items':{'type':'string','enum':['P','N']},'minItems':n,'maxItems':n}},'required':['labels'],'additionalProperties':False}
    else: payload['messages'][0]['content']+=' Return only space-separated P/N labels.'
    t=time.perf_counter(); response=requests.post('http://localhost:11434/api/chat',json=payload,timeout=120); response.raise_for_status(); d=response.json(); elapsed=time.perf_counter()-t
    try:
        if structured: y=json.loads(d['message']['content'])['labels']
        else:
            import re
            y=re.findall(r'\b[PN]\b',d['message']['content'].upper())
        if len(y)!=n or any(v not in ['P','N'] for v in y): raise ValueError()
    except (ValueError,KeyError,TypeError): y=['?']*n
    return y, [elapsed,d.get('prompt_eval_count',0),d.get('eval_count',0),1]
configs=[('ru_schema','qwen2.5:3b',RU,1,True),('en_schema','qwen2.5:3b',EN,1,True),('en_plain','qwen2.5:3b',EN,1,False),('short_schema','qwen2.5:3b',SHORT,1,True),('few_shot_schema','qwen2.5:3b',EN+' Examples: Красиво, но скучно -> N; Не ожидал, что понравится -> P.',1,True),('batch4','qwen2.5:3b',EN,4,True),('batch8','qwen2.5:3b',EN,8,True),('small_schema','qwen2.5:0.5b',EN,1,True),('medium_schema','qwen2.5:1.5b',EN,1,True)]
results=[]
for rep in range(3):
    order=configs.copy(); random.Random(42+rep).shuffle(order)
    for name,model,prompt,batch,structured in order:
        call(model,prompt,[{'text':'Хороший фильм'}],structured)
        pred=[]; totals=[0,0,0,0]
        for i in range(0,len(rows),batch):
            chunk=rows[i:i+batch]; y,s=call(model,prompt,chunk,structured); totals=[a+b for a,b in zip(totals,s)]
            if batch>1 and '?' in y:
                y=[]
                for r in chunk:
                    p,s=call(model,prompt,[r],structured); y+=p; totals=[a+b for a,b in zip(totals,s)]
            pred+=y
        result=dict(experiment=name,model=model,repeat=rep,accuracy=accuracy_score(gold,pred),macro_f1=f1_score(gold,pred,labels=['P','N'],average='macro',zero_division=0),seconds=totals[0],input_tokens=totals[1],output_tokens=totals[2],total_tokens=totals[1]+totals[2],requests=totals[3],invalid=pred.count('?'),predictions=pred)
        results.append(result); print(name,round(result['accuracy'],3),result['total_tokens'],round(result['seconds'],2),flush=True)
        pd.DataFrame(results).to_json(root/'improved_results.jsonl',orient='records',lines=True,force_ascii=False)
df=pd.DataFrame(results); summary=df.groupby('experiment')[['accuracy','macro_f1','seconds','input_tokens','output_tokens','total_tokens','requests','invalid']].mean().sort_values('accuracy',ascending=False); summary.to_csv(root/'improved_summary.csv'); print(summary.to_string())
