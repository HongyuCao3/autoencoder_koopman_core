#!/usr/bin/env python3
"""Post hoc: hit rate after a changed vs repeated command, and delivering the best-read turn. Usage: <script> qwen3_4b|qwen3_8b (read-only)"""
import json,collections,numpy as np,sys
O='persona_drift_control/outputs/'; m=sys.argv[1]
it={}
for l in open('datasets/ctrl_bench/v1/items.jsonl'):
    d=json.loads(l); it[d['item_id']]=d
def gap(i,y):
    lo,hi=it[i]['allowed']; return max(lo-y,0,(y-hi) if hi is not None else 0)
rng=np.random.default_rng(0)
def load(a):
    T=collections.defaultdict(dict)
    for s in range(3):
        for l in open(f'{O}ctrl_bench_{m}_{a}_s{s}/rows.jsonl'):
            r=json.loads(l); T[(s,r['item_id'])][r['turn']]=r
    return T
A={a:load(a) for a in ['base','fixed_target','calibrated','greedy_h1','kompas','random','excite']}
def out(name,rows):  # rows (key, value)
    by=collections.defaultdict(list)
    for k,v in rows: by[k].append(v)
    S=np.array([[sum(v),len(v)] for v in by.values()],float)
    b=[(lambda x:x[0]/x[1])(S[rng.integers(0,len(S),len(S))].sum(0)) for _ in range(1000)]
    print('  %-62s %.3f [%.3f, %.3f] n=%d prompts=%d'%(name,S[:,0].sum()/S[:,1].sum(),*np.percentile(b,[2.5,97.5]),len(rows),len(S)))
print('=====',m,'(A) from a count miss at turn>=2: hit rate next turn, random-command arms, collie_Para excluded')
for kind in ['exact','slack']:
    R=[]
    for a in ['random','excite']:
        for (s,i),t in A[a].items():
            lo,hi=it[i]['allowed']
            if (lo==hi)!=(kind=='exact') or t[1]['column']=='collie_Para': continue
            for k in range(2,5):
                p,q=t[k],t[k+1]
                if gap(i,p['y'])==0 or q['command']==p['y']: continue
                R.append((p['prompt_key'],gap(i,q['y'])==0,q['command']==p['command'],gap(i,q['command'])==0))
    print(' ',kind)
    for nm,rep,adm in [('same command, command itself admissible',1,1),('changed command, admissible',0,1),('changed command, inadmissible',0,0)]:
        x=[(k,h) for k,h,r,ad in R if r==rep and ad==adm]
        if x: out(nm,x)
# (B) deliver best observed reading (no checker): stratified paired bootstrap on column mean
def best(i,t): return max(t.values(),key=lambda x:(-gap(i,x['y']),x['turn']))['passed']
def last(i,t): return t[max(t)]['passed']
V={(a,n):{k:float(f(k[1],t)) for k,t in A[a].items()} for a in ['fixed_target','calibrated','greedy_h1','kompas','base'] for n,f in [('last',last),('best',best)]}
cols=collections.defaultdict(lambda:collections.defaultdict(list))
for (s,i),t in A['base'].items(): cols[t[1]['column']][t[1]['prompt_key']].append((s,i))
def diff(x,y):
    P=[np.array([[sum(V[x][k]-V[y][k] for k in ks),len(ks)] for ks in c.values()]) for c in cols.values()]
    est=np.mean([p[:,0].sum()/p[:,1].sum() for p in P]); b=np.zeros(2000)
    for p in P:
        z=p[rng.integers(0,len(p),(2000,len(p)))].sum(1); b+=z[:,0]/z[:,1]/len(P)
    return '%+.3f [%+.3f, %+.3f]'%(est,*np.percentile(b,[2.5,97.5]))
print(' (B) Avg pass, post hoc')
for x,y in [(('kompas','best'),('kompas','last')),(('kompas','best'),('fixed_target','best')),(('greedy_h1','best'),('fixed_target','best')),(('kompas','best'),('fixed_target','last')),(('fixed_target','best'),('fixed_target','last'))]:
    print('  %s - %s: %s'%('+'.join(x),'+'.join(y),diff(x,y)))
