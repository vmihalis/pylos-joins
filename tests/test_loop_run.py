import json
from pathlib import Path
import pytest
from loop import policy,run
from loop.journal import Journal,digest

def loss(i,v):
    return {'id':i,'matrix':[[1.,0.,0.],[0.,1.,0.]],'loss':v}

@pytest.mark.parametrize('x,y',[(0.,0.),(0.,1e-15),(.12,.12),(.001,.0010000000001)])
def test_ties(x,y):
    assert policy.decisions({'q':[loss('x',x),loss('y',y)]},0)['q']['decision']=='abstain'

@pytest.mark.parametrize('bad',['nan','negative','reflection','duplicate','missing'])
def test_raw_guard(bad):
    a,b=loss('a',0.),loss('b',1.)
    c=[a,b]
    if bad=='nan':a['loss']=float('nan')
    if bad=='negative':a['loss']=-1.
    if bad=='reflection':b['matrix'][0][0]=-1.
    if bad=='duplicate':a['id']='b'
    if bad=='missing':c.pop()
    with pytest.raises(ValueError):policy.checked(c,[{'id':'a'},{'id':'b'}])

def test_choice_feedback():
    def h(u):return {'family':'baseline','metrics':{'utility':u}}
    other={'c':{'family':'curvature','metrics':{'utility':.6}},'r':{'family':'robust','metrics':{'utility':.3}}}
    assert policy.choose({**other,'b':h(.8)})[:2]==('baseline',1)
    assert policy.choose({**other,'b':h(.2)})[:2]==('curvature',1)

def test_no_seed_collision():
    ids=[p['seed'] for smoke in [True,False] for p in run.plan(20261213,smoke)['panels'].values()]
    assert len(set(ids))==10
    assert not set(ids)&{int(digest([20261213,name])[:15],16) for name in run.plan(20261213)['panels']}

def test_journal_exception_and_lock(tmp_path):
    with Journal(tmp_path,quiet=True) as j:
        with pytest.raises(BlockingIOError):
            with Journal(tmp_path):pass
        with pytest.raises(ZeroDivisionError):j.event('oops',{},lambda:1/0)
        assert j.seq==0 and not list(tmp_path.glob('*.json'))
        j.event('ok',{},lambda:34)
    (tmp_path/'0000.json').write_text('{}')
    with Journal(tmp_path,quiet=True) as j:
        with pytest.raises(ValueError):j.event('ok',{},lambda:34)

def test_interruption_resume_and_replay(tmp_path,monkeypatch):
    out=tmp_path/'trial'
    def trial(**kw):return run.run(out,seed=711,smoke=True,quiet=True,**kw)
    origin=run.synthetic.make_panel
    seen=[]
    def track(**kw):
        seen.append(kw['regime'])
        return origin(**kw)
    monkeypatch.setattr(run.synthetic,'make_panel',track)
    assert trial(limit=6) is None
    assert list(out.glob('*.json')) and len(list(out.glob('*.json')))==6
    with pytest.raises(ValueError,match='drift'):run.run(out,seed=712,smoke=True)
    assert trial(before_test=True) is None
    assert 'shift' not in seen
    stages=lambda:[json.loads(p.read_text())['data']['stage'] for p in sorted(out.glob('[0-9]*.json'))]
    assert stages()[-1]=='freeze'
    before={p.name:p.read_bytes() for p in out.glob('*.json')}
    a=trial()
    assert all((out/n).read_bytes()==b for n,b in before.items())
    assert 'shift' in seen and stages().count('evaluation_open')==1
    assert len(a['summary']['dev'])==11 and set(a['summary']['tests'])=={'mixed','shift'}
    assert trial(replay=True)==trial()==a
    b=run.run(tmp_path/'second',seed=711,smoke=True,quiet=True)
    assert b['summary']==a['summary']
    (out/'complete.json').write_text('{}')
    with pytest.raises(ValueError,match='summary'):trial()
    (out/'0003.json').unlink()
    with pytest.raises(ValueError,match='sequence'):trial()

def test_error_per_query():
    class Broken:
        @staticmethod
        def match(*args):raise RuntimeError('test')
    q,y=run.synthetic.make_panel(115,4,4,'clean')
    raw=policy.measure(q,Broken,{})
    m=policy.describe(q,y,raw,.3)['metrics']
    assert m['failures']==4 and m['utility']==-1.

def test_fusion_uses_leader_pose():
    ref=loss('a',.05)
    alt=loss('a',.08)
    alt['matrix'][0][2]=.3
    output=policy.fuse({'q':[ref,loss('b',.4)]},{'q':[alt,loss('b',.2)]},.5)
    assert output['q'][0]['matrix']==ref['matrix']
