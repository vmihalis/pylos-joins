"""Map repeat decisions to the original row and letter before comparing."""
import json,hashlib
try:from . import score as pilot
except ImportError:import score as pilot
D=pilot.HERE/'repeat'
def load(n):return json.loads((D/(n+'.json')).read_text())
def report():
    a=pilot.report()
    lock=load('lock')
    assert lock['pilot_lock']==hashlib.sha256((pilot.HERE/'lock.json').read_bytes()).hexdigest()
    for name,h in lock['sha256'].items():
        if name.endswith('.png'):continue
        f=(pilot.HERE if name.endswith('.py') else D)/name
        assert hashlib.sha256(f.read_bytes()).hexdigest()==h
    rows=load('permutation');keys=pilot.load('keys')
    assert set(rows)==set(keys)==set(r['old'] for r in rows.values())
    methods={'opencv':{k:v['pick'] for k,v in load('opencv').items()}}
    for m,raw in load('answers').items():
        methods[m]={}
        for p,n in [('P',10),('E',24)]:
            s=raw[p]
            for i in range(n):methods[m][p+str(i+1).zfill(2)]=s[i] if len(s)==n else '?'
    pred={m:{} for m in methods}
    for key,row in rows.items():
        assert sorted(row['order'])==list('ABCD') and row['old'][0]==key[0]
        decode=dict(zip('ABCDN',row['order']+'N'))
        for m,v in methods.items():pred[m][row['old']]=decode.get(v[key],'?')
    out={}
    for p in ['P','E']:
        x=pilot.score(p,keys,pred)
        x['stable']={m:sum(a[p]['cases'][k][m]==r[m] for k,r in x['cases'].items()) for m in pred}
        out[p]=x
    return out
if __name__=='__main__':print(json.dumps(report(),sort_keys=True,indent=2))
