import argparse, json, time, random, re
from pathlib import Path
from datetime import datetime
import requests
ROOT=Path(__file__).parent
MODELS=['qwen2.5:0.5b','qwen2.5:1.5b','qwen2.5:3b']
RU='Определи итоговую тональность каждого отзыва. P — положительная, N — отрицательная. Верни только метки через пробел в исходном порядке.'
EN='Classify the overall sentiment of each review. P means positive, N means negative. Return only space-separated labels in input order.'
SHORT='Movie sentiment: P positive, N negative. Labels only, in order.'
FEW=EN+' Examples: Красиво, но скучно -> N; Не ожидал, что понравится -> P.'
def load(name): return json.loads((ROOT/(name+'.json')).read_text(encoding='utf-8'))
def call(model,prompt,rows,raw=False):
    user='\n'.join(f'{i+1}. {r["text"]}' for i,r in enumerate(rows))
    start=time.perf_counter()
    payload={'model':model,'stream':False,'options':{'temperature':0,'seed':42,'num_predict':max(8,len(rows)*4),'num_ctx':2048},'keep_alive':'10m'}
    if raw:
        payload.update(prompt=prompt+'\n'+user+'\nLabels:',raw=True)
        endpoint='generate'
    else:
        payload['messages']=[{'role':'system','content':prompt},{'role':'user','content':user}]; endpoint='chat'
    r=requests.post('http://localhost:11434/api/'+endpoint,json=payload,timeout=300); r.raise_for_status(); d=r.json()
    output=d['response'] if raw else d['message']['content']
    labels=re.findall(r'\b[PN]\b',output.upper())
    if len(labels)!=len(rows): labels=['?']*len(rows)
    return labels, {'seconds':time.perf_counter()-start,'input_tokens':d['prompt_eval_count'],'output_tokens':d['eval_count'],'load_seconds':d.get('load_duration',0)/1e9,'requests':1}
def evaluate(model,prompt,rows,batch=1,raw=False,cascade=None):
    totals={k:0 for k in ['seconds','input_tokens','output_tokens','load_seconds','requests']}; pred=[]
    def run(m,p,r,raw=False):
        y,s=call(m,p,r,raw)
        for k,v in s.items(): totals[k]+=v
        return y
    for i in range(0,len(rows),batch):
        chunk=rows[i:i+batch]; y=run(model,prompt,chunk,raw)
        if cascade:
            for j,r in enumerate(chunk):
                if y[j]=='?' or any(w in r['text'].lower() for w in ['но','зато','хотя','лучшие']): y[j]=run(cascade,EN,[r])[0]
        pred.extend(y)
    gold=[r['label'] for r in rows]; f=[]
    for c in ['P','N']:
        tp=sum(a==b==c for a,b in zip(pred,gold)); fp=sum(a==c and b!=c for a,b in zip(pred,gold)); fn=sum(a!=c and b==c for a,b in zip(pred,gold)); f.append(2*tp/max(1,2*tp+fp+fn))
    return dict(**totals,accuracy=sum(a==b for a,b in zip(pred,gold))/len(gold),macro_f1=sum(f)/2,total_tokens=totals['input_tokens']+totals['output_tokens'],invalid=pred.count('?'),predictions=pred,n=len(gold))
def gepa(model,teacher):
    import dspy
    lm=dspy.LM('openai/'+model,api_base='http://localhost:11434/v1',api_key='ollama',cache=False,temperature=0,max_tokens=64)
    reflection=dspy.LM('openai/'+teacher,api_base='http://localhost:11434/v1',api_key='ollama',cache=False,temperature=0.7,max_tokens=512)
    dspy.configure(lm=lm)
    class Sentiment(dspy.Signature):
        '''Classify Russian movie sentiment as P (positive) or N (negative).'''
        review:str=dspy.InputField()
        label:str=dspy.OutputField()
    def metric(gold,pred,trace=None,pred_name=None,pred_trace=None):
        ok=str(pred.label).strip().upper()==gold.label
        return dspy.Prediction(score=float(ok),feedback='Correct' if ok else f'Expected {gold.label}; judge overall sentiment, including irony and contrast.')
    def examples(name): return [dspy.Example(review=r['text'],label=r['label']).with_inputs('review') for r in load(name)]
    start=time.perf_counter(); opt=dspy.GEPA(metric=metric,reflection_lm=reflection,max_metric_calls=60,num_threads=1,seed=42,track_stats=True)
    program=opt.compile(dspy.Predict(Sentiment),trainset=examples('train'),valset=examples('dev'))
    history=lm.history+reflection.history; usages=[h.get('usage') or {} for h in history]
    stats={'seconds':time.perf_counter()-start,'requests':len(history),'input_tokens':sum(u.get('prompt_tokens',0) or 0 for u in usages),'output_tokens':sum(u.get('completion_tokens',0) or 0 for u in usages),'usage_records':sum(bool(u) for u in usages)}
    (ROOT/'gepa_training.json').write_text(json.dumps(stats,indent=2)); prompt=program.signature.instructions
    (ROOT/'gepa_prompt.txt').write_text(prompt,encoding='utf-8'); return prompt

def main():
    p=argparse.ArgumentParser(); p.add_argument('--repeat',type=int,default=3); p.add_argument('--gepa',action='store_true'); p.add_argument('--time-only',action='store_true'); p.add_argument('--slot',default='normal'); a=p.parse_args()
    m=MODELS[0]; rows=load('test'); configs=[('baseline_ru',m,RU,1,False,None),('english',m,EN,1,False,None),('short',m,SHORT,1,False,None),('raw_wrapper',m,SHORT,1,True,None),('few_shot',m,FEW,1,False,None),('batch',m,EN,8,False,None),('cascade',m,EN,1,False,MODELS[-1])]+[('model_'+x,x,EN,1,False,None) for x in MODELS[1:]]
    if a.time_only: configs=[('time_control',m,EN,1,False,None)]
    elif a.gepa: configs.append(('gepa',m,gepa(m,MODELS[-1])+'\n'+SHORT,1,False,None))
    for rep in range(a.repeat):
        random.Random(42+rep).shuffle(configs)
        for name,model,prompt,batch,raw,cascade in configs:
            call(model,SHORT,[{'text':'Хороший фильм'}]) # warm-up excluded
            r=evaluate(model,prompt,rows,batch,raw,cascade); r.update(experiment=name,model=model,repeat=rep,slot=a.slot,timestamp=datetime.now().astimezone().isoformat())
            with (ROOT/'results.jsonl').open('a',encoding='utf-8') as f: f.write(json.dumps(r,ensure_ascii=False)+'\n')
            print(name,r['accuracy'],r['total_tokens'],round(r['seconds'],2),flush=True)
if __name__=='__main__': main()
