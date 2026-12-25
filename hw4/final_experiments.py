import json, time, subprocess, traceback
from pathlib import Path
from datetime import datetime, timezone
import requests, pandas as pd
from sklearn.metrics import accuracy_score, f1_score
import matplotlib.pyplot as plt
import dspy

ROOT=Path(__file__).resolve().parent
MODEL='qwen2.5:3b'
URL="http://localhost:11434"
DSPY_URL=URL+"/v1"
OUT=ROOT/'final_results.jsonl'
rows=json.loads((ROOT/'test.json').read_text())
gold=[r['label'] for r in rows]
PROMPT='Movie sentiment: P positive, N negative. Input order.'

def save(name,data):
    (ROOT/name).write_text(json.dumps(data,ensure_ascii=False,indent=2),encoding='utf-8')

def record(name,pred,stats,rep):
    result=dict(experiment=name,repeat=rep,accuracy=accuracy_score(gold,pred),macro_f1=f1_score(gold,pred,labels=['P','N'],average='macro',zero_division=0),invalid=pred.count('?'),predictions=pred,timestamp=datetime.now(timezone.utc).isoformat(),**stats)
    with OUT.open('a') as f: f.write(json.dumps(result,ensure_ascii=False)+'\n')
    print(name,result['accuracy'],stats,flush=True)

def chat(model,text,keep='10m'):
    t=time.perf_counter()
    r=requests.post(URL+'/api/chat',json={'model':model,'stream':False,'messages':[{'role':'system','content':PROMPT},{'role':'user','content':'1. '+text}], 'format':{'type':'object','properties':{'labels':{'type':'array','items':{'type':'string','enum':['P','N']},'minItems':1,'maxItems':1}},'required':['labels'],'additionalProperties':False},'options':{'temperature':0,'seed':42,'num_predict':128,'num_ctx':2048},'keep_alive':keep},timeout=120)
    r.raise_for_status(); d=r.json(); elapsed=time.perf_counter()-t
    try:
        y=json.loads(d['message']['content'])['labels']; label=y[0] if len(y)==1 and y[0] in ('P','N') else '?'
    except (ValueError,KeyError,TypeError,IndexError): label='?'
    return label,dict(seconds=elapsed,input_tokens=d.get('prompt_eval_count',0),output_tokens=d.get('eval_count',0),load_seconds=d.get('load_duration',0)/1e9)

def unload(model):
    r=requests.post(URL+'/api/generate',json={'model':model,'keep_alive':0},timeout=120); r.raise_for_status()

def run_quant(model,name,rep):
    chat(model,'Хороший фильм'); pred=[]; totals={k:0 for k in ('seconds','input_tokens','output_tokens','load_seconds')}
    for row in rows:
        y,s=chat(model,row['text']); pred.append(y)
        for k in totals: totals[k]+=s[k]
    totals['total_tokens']=totals['input_tokens']+totals['output_tokens']; record(name,pred,totals,rep)

def usage(lm):
    ins=outs=missing=0
    for h in lm.history:
        u=h.get('usage')
        if not u:
            response=h.get('response'); u=getattr(response,'usage',None)
        def get(k): return u.get(k) if isinstance(u,dict) else getattr(u,k,None)
        a,b=get('prompt_tokens'),get('completion_tokens')
        if a is None or b is None: missing+=1
        else: ins+=a; outs+=b
    return dict(requests=len(lm.history),missing_usage=missing,input_tokens=ins if not missing else None,output_tokens=outs if not missing else None,total_tokens=ins+outs if not missing else None)

def gepa_run():
    lm=dspy.LM('openai/'+MODEL,api_base=DSPY_URL,api_key='ollama',cache=False,temperature=0,max_tokens=128,timeout=90,num_retries=0)
    teacher=dspy.LM('openai/'+MODEL,api_base=DSPY_URL,api_key='ollama',cache=False,temperature=0.7,max_tokens=512,timeout=90,num_retries=0)
    dspy.configure(lm=lm)
    class Sentiment(dspy.Signature):
        '''Classify Russian movie sentiment as P (positive) or N (negative).'''
        review:str=dspy.InputField()
        label:str=dspy.OutputField(desc='Exactly P or N')
    def norm(p):
        y=str(p.label).strip().upper(); return y if y in ('P','N') else '?'
    def metric(gold,pred,trace=None,pred_name=None,pred_trace=None):
        ok=norm(pred)==gold.label
        return dspy.Prediction(score=float(ok),feedback='Correct' if ok else f'Expected {gold.label}; assess overall sentiment, contrast and irony.')
    def examples(name):
        return [dspy.Example(review=r['text'],label=r['label']).with_inputs('review') for r in json.loads((ROOT/(name+'.json')).read_text())]
    baseline=dspy.Predict(Sentiment)
    def evaluate(program,name,rep):
        program(review='Хороший фильм'); lm.history.clear(); t=time.perf_counter(); pred=[]
        for row in rows:
            try: pred.append(norm(program(review=row['text'])))
            except Exception as e: print('Prediction error:',str(e)[:200],flush=True); pred.append('?')
        record(name,pred,dict(seconds=time.perf_counter()-t,**usage(lm)),rep)
    for rep in range(3): evaluate(baseline,'dspy_before',rep)
    lm.history.clear(); teacher.history.clear(); t=time.perf_counter()
    opt=dspy.GEPA(metric=metric,reflection_lm=teacher,max_metric_calls=30,num_threads=1,seed=42,track_stats=True)
    try:
        program=opt.compile(dspy.Predict(Sentiment),trainset=examples('train'),valset=examples('dev'))
    finally:
        save('final_gepa_training.json',dict(seconds=time.perf_counter()-t,student=usage(lm),teacher=usage(teacher)))
    save('final_gepa_prompts.json',dict(before=baseline.signature.instructions,after=program.signature.instructions))
    program.save(str(ROOT/'final_gepa_program.json'))
    for rep in range(3): evaluate(program,'dspy_after',rep)

def main():
    errors={}; OUT.write_text(''); timings=[]
    for rep in range(3):
        unload(MODEL)
        for state in ('cold','warm'):
            y,s=chat(MODEL,'Хороший фильм, хочется пересмотреть.')
            timings.append(dict(state=state,repeat=rep,label=y,**s))
    pd.DataFrame(timings).to_csv(ROOT/'cold_warm.csv',index=False)
    print(pd.DataFrame(timings).groupby('state').mean(numeric_only=True),flush=True)
    try:
        q8='qwen2.5:3b-instruct-q8_0'
        subprocess.run(['ollama','pull',q8],check=True,timeout=900)
        for m in (MODEL,q8):
            r=requests.post(URL+'/api/show',json={'model':m},timeout=30); r.raise_for_status(); save('model_'+m.replace(':','_')+'.json',r.json().get('details',{}))
        for rep in range(3):
            for m,name in ([(MODEL,'quant_default'),(q8,'quant_q8')] if rep%2==0 else [(q8,'quant_q8'),(MODEL,'quant_default')]):
                run_quant(m,name,rep); unload(m)
    except Exception: errors['quantization']=traceback.format_exc(); print(errors['quantization'],flush=True)
    try: gepa_run()
    except Exception: errors['gepa']=traceback.format_exc(); print(errors['gepa'],flush=True)
    save('final_errors.json',errors)
    if OUT.stat().st_size:
        df=pd.read_json(OUT,lines=True); summary=df.groupby('experiment')[['accuracy','macro_f1','seconds','input_tokens','output_tokens','total_tokens','invalid']].mean(); summary.to_csv(ROOT/'final_summary.csv'); print(summary.to_string())
        for col in ('accuracy','seconds','total_tokens'):
            ax=summary[col].dropna().plot.bar(title=col); ax.figure.tight_layout(); ax.figure.savefig(ROOT/f'final_{col}.png',dpi=150); plt.close(ax.figure)
    print('Finished. Missing usage is recorded as null, not zero. See final_errors.json.',flush=True)
if __name__=='__main__': main()
