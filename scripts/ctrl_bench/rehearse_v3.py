#!/usr/bin/env python3
"""Model-based rehearsal of protocol v3: how much the arms can differ if the copy-mode model were true.

The plant is the switched model fitted on every fit prompt; controllers are
cross-fitted as in run_v3.py. It says nothing about the real LLM. Usage: <script> TAG SEED
"""
import sys,json,pathlib,collections,numpy as np
sys.path[:0]=[str(pathlib.Path(__file__).resolve().parent),str(pathlib.Path(__file__).resolve().parents[2]/'src')]
import run_v3 as V, common as C
from run import group_of
seed=int(sys.argv[2]); tag=sys.argv[1]
items=[it for it in C.load_items(C.REPO/'datasets/ctrl_bench/v1/items.jsonl',None,None) if it['split']=='fit']
aimed,models,fo=V.prepare(items,seed,tag); aimed=[a for a in aimed if a['column']!='collie_Para']
ex=[json.loads(x) for x in (C.run_dir(C.OUT_ROOT,tag,'excite',seed%3)/'rows.jsonl').open()]
plant=V.fit_switched(V.switched_rows(ex)); first={r['item_id']:r['y'] for r in ex if r['turn']==1}
out={}
for arm in V.ARMS:
    res=collections.defaultdict(list); nt=0
    for it in aimed:
        s=C.scale(it); past=[dict(y=first[it['item_id']],command=it['reference'],text='0')]
        rng=np.random.default_rng(C.request_seed(seed,it['item_id'],'plant'))
        for turn in range(2,6):
            if V.gap(it,past[-1]['y'])==0: break
            c,_=V.choose(it,arm,seed,turn,past,models[fo[it['prompt_key']]]); P=plant[group_of(it)]
            mode=len(past)>1 and past[-1]['text']==past[-2]['text']
            y=past[-1]['y']/s; y0=past[-2]['y']/s if len(past)>1 else y
            u=rng.random(4); 
            if u[turn-2]<P.p_copy(c/s,past[-1]['command']/s,y,mode,turn==2): past.append(dict(y=past[-1]['y'],command=c,text=past[-1]['text']))
            else:
                e=P.residuals[int(rng.random()*len(P.residuals))]
                past.append(dict(y=max(0,round((P.rewrite_mean(y,y0,c/s)+e)*s)),command=c,text=str(turn)))
            nt+=1
        res[it['column']].append(min(V.gap(it,r['y']) for r in past)==0)
    print(tag,seed,'%-13s hit %.3f  gens %d'%(arm,np.mean([np.mean(v) for v in res.values()]),nt),flush=True)
