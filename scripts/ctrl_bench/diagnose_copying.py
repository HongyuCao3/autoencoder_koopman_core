#!/usr/bin/env python3
"""Do replies repeat the previous reply verbatim, and does repeating the command cause it? (random-command arms; read-only)"""
import json,collections,numpy as np
O='persona_drift_control/outputs/'
it={}
for l in open('datasets/ctrl_bench/v1/items.jsonl'):
    d=json.loads(l); it[d['item_id']]=d
def gap(i,y):
    lo,hi=it[i]['allowed']; return max(lo-y,0,(y-hi) if hi is not None else 0)
rng=np.random.default_rng(0)
def ci(rows,f):
    by=collections.defaultdict(list)
    for r in rows: by[r['key']].append(r)
    K=list(by); est=f(rows); bs=[]
    for _ in range(1000):
        x=[r for k in rng.choice(len(K),len(K)) for r in by[K[k]]]
        try: bs.append(f(x))
        except Exception: pass
    return '%.3f [%.3f, %.3f] n=%d'%(est,*np.nanpercentile(bs,[2.5,97.5]),len(rows))
for m in ['qwen3_4b','qwen3_8b']:
    R=[]
    for a in ['random','excite']:
        T=collections.defaultdict(dict)
        for s in range(3):
            for l in open(f'{O}ctrl_bench_{m}_{a}_s{s}/rows.jsonl'):
                r=json.loads(l); T[(s,r['item_id'])][r['turn']]=r
        for (s,i),t in T.items():
            for k in range(2,5):
                p,q=t[k],t[k+1]; sc=max(p['reference'],1)
                if p['column']=='collie_Para' : continue
                if q['command']==p['y']: continue
                R.append(dict(key=p['prompt_key'],col=p['column'],turn=k+1,same=p['text']==q['text'],rep=q['command']==p['command'],
                  dc=abs(q['command']-p['command'])/sc,dy=abs(q['command']-p['y'])/sc,prevcopy=t[k-1]['text']==p['text'],
                  hitcmd=q['y']==q['command'],err=abs(q['y']-q['command'])/sc))
    print('=====',m,'random+excite, turns 3-5, command != last reading')
    v=lambda x:np.mean([r['same'] for r in x])
    for rep in [True,False]: print(' P(verbatim | same command=%s)'%rep,ci([r for r in R if r['rep']==rep],v))
    print(' diff',ci(R,lambda x:v([r for r in x if r['rep']])-v([r for r in x if not r['rep']])))
    # stratified by column x prevcopy
    def strat(x):
        g=collections.defaultdict(lambda:([],[]))
        for r in x: g[(r['col'],r['prevcopy'])][0 if r['rep'] else 1].append(r['same'])
        w=[(len(a),np.mean(a)-np.mean(b)) for a,b in g.values() if a and b]
        return sum(n*d for n,d in w)/sum(n for n,_ in w)
    print(' diff, stratified by column x previous copy',ci(R,strat))
    for lo,hi in [(0,1e-9),(1e-9,.11),(.11,.21),(.21,.41),(.41,9)]:
        x=[r for r in R if lo<=r['dc']<hi]
        if x: print('  |c-c_prev|/r in [%.2f,%.2f): %s'%(lo,hi,ci(x,v)))
    for lo,hi in [(0,.1),(.1,.2),(.2,.4),(.4,.8),(.8,99)]:
        x=[r for r in R if not r['rep'] and lo<=r['dy']<hi]
        if x: print('  changed command, |c-y|/r in [%.1f,%.1f): %s'%(lo,hi,ci(x,v)))
    for pc in [True,False]: print('  changed command, previous step a copy=%s'%pc,ci([r for r in R if not r['rep'] and r['prevcopy']==pc],v))
    # same command split by turn-of-text: are copies hits?
    for c in sorted({r['col'] for r in R}):
        x=[r for r in R if r['col']==c]; print('  %-12s same %.2f (n=%d) changed %.2f (n=%d)'%(c,v([r for r in x if r['rep']]),sum(r['rep'] for r in x),v([r for r in x if not r['rep']]),sum(not r['rep'] for r in x)))
