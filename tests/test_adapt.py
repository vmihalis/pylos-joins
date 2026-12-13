import copy
import json
import pytest
from adapt import learner,generate,study
from loop import policy

def test_disjoint():
    configs=study.plan()['panels']
    assert len({p['seed'] for p in configs.values()})==6
    assert not {p['seed'] for p in configs.values()} & {p['seed'] for p in study.plan(smoke=True)['panels'].values()}

def test_fixed_diagnosis():
    d=study.diagnose()
    assert d['recovered']==0 and d['available']==12

def test_simulation():
    q,y=generate.make_panel(92831,20,6,'shift')
    assert (q,y)==generate.make_panel(92831,20,6,'shift')
    assert len(y)==20 and sum(bool(t['partner']) for t in y.values())==10
    assert all(set(r)=={'id','edge','candidates'} for r in q)

def test_abstains_on_tied_top():
    row=[dict(id=i,loss=1.,matrix=[[1,0,0],[0,1,0]]) for i in ['one','two']]
    raw={k:{'q':row} for k in learner.BASES}
    trial=learner.predict(raw,dict(mean=[0]*12,sd=[1]*12,coef=[0]*13))
    assert policy.decisions(trial,0)['q']['decision']=='abstain'

def test_single_cycle_and_seal(tmp_path):
    d=tmp_path/'sealed'
    def go(**kw):return study.run(d,smoke=True,quiet=True,**kw)
    partial=go(before_test=True)
    assert len(list(d.glob('*.json')))==20 and not (d/'complete.json').exists()
    res=go()
    assert partial['freeze']==res['summary']['freeze']
    assert res==go()==go(replay=True)
    assert res['events']==31
    assert not res['summary']['verdict']['archaeological_claim']
    with pytest.raises(ValueError):go(seed=1)
    p=d/'0019.json'
    p.write_bytes(p.read_bytes()+b' ')
    with pytest.raises(ValueError):go()

def test_gate_blocks_tradeoff():
    m=dict(correct=0,matched=3,unmatched=1,pose_correct=0,wrong_partner=0,correct_absent=1,
           false_join=0,failures=0,utility=.25)
    a=dict(metrics=m,severity={'heavy':m})
    b=copy.deepcopy(a)
    b['metrics'].update(correct=3,pose_correct=3,false_join=1,correct_absent=0,utility=.5)
    verdict=study.decide({'test':dict(incumbent=a,proposal=b,utility_changes={'a':1,'b':1,'c':1,'d':-2})})
    assert verdict['gates']['heavy'] and verdict['gates']['improved']
    assert not verdict['gates']['false_join'] and not verdict['promote_for_development']
