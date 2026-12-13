"""Fictional toy panels only. Never loads generated experiment data."""
from copy import deepcopy
import json

import pytest

from loop.metrics import evaluate


def toy():
    matrix = [[0, -1, 1], [1, 0, 2]]
    qs, truth, guesses = [], {}, {}
    for i in range(2):
        qid = f'q{i}'
        pool = [dict(id=f'c{i}-{j}', edge=[[0, 0], [1, j]]) for j in range(6)]
        qs.append(dict(id=qid, edge=[[1,3],[1,2]], candidates=pool))
        ids = [c['id'] for c in pool]
        truth[qid] = dict(partner=None if i else ids[0],
                          matrix=None if i else deepcopy(matrix), severity='toy')
        guesses[qid] = dict(decision='abstain' if i else 'accept', rank=ids,
                            matrix=None if i else deepcopy(matrix))
    return qs, truth, guesses


def checked(q,t,p):
    pristine = deepcopy((q,t,p))
    m = evaluate(q,t,p)
    assert pristine == (q,t,p)
    assert json.loads(json.dumps(m,allow_nan=False)) == m
    assert m['matched'] == m['correct'] + m['wrong_partner'] + m['missed'] + m['failed_matched']
    assert m['unmatched'] == m['correct_absent'] + m['false_join'] + m['failed_unmatched']
    assert m['accepted'] + m['abstain'] + m['failures'] == len(q)
    assert m['missing'] + m['invalid'] + m['timeout'] == m['failures']
    assert m['pose_correct'] <= m['correct'] <= m['top5'] <= m['matched']
    assert -1 <= m['utility'] <= 1
    return m


def test_correct_and_absent():
    m = checked(*toy())
    assert m['correct_absent'] == m['correct'] == m['pose_correct'] == m['utility'] == 1


def test_wrong_and_false():
    q,t,p = toy()
    p['q0']['rank'].reverse()
    p['q1'].update(decision='accept',matrix=p['q0']['matrix'])
    m = checked(q,t,p)
    assert m['wrong_partner'] == m['false_join'] == 1
    assert m['utility'] == -1 and m['top5'] == m['pose_correct'] == 0


def test_abstention_review():
    q,t,p = toy()
    r = p['q0']['rank']
    r.insert(4,r.pop(0))
    p['q0'].update(decision='abstain',matrix=None)
    m = checked(q,t,p)
    assert m['abstain']==2 and m['missed']==m['top5']==1 and m['utility']==.5


@pytest.mark.parametrize('when',['accept','abstain'])
@pytest.mark.parametrize('issue',['missing','timeout','malformed','unknown','incomplete','duplicate','extra','unhashable','bad_action','key_absent','empty'])
def test_bad_submission(when,issue):
    q,t,p = toy()
    k = 'q0' if when=='accept' else 'q1'
    a = p[k]
    if issue=='missing':del p[k]
    if issue=='timeout':a['decision']='timeout'
    if issue=='malformed':p[k]=None
    if issue=='unknown':a['rank'][0]='z'
    if issue=='incomplete':a['rank'].pop()
    if issue=='duplicate':a['rank'][0]=a['rank'][1]
    if issue=='extra':a['rank'].append('z')
    if issue=='unhashable':a['rank'][0]=[]
    if issue=='bad_action':a['decision']={}
    if issue=='key_absent':del a['matrix']
    if issue=='empty':a['rank']=[]
    m = checked(q,t,p)
    assert m['failures']==1 and m['utility']==0
    assert m['top5']==int(when=='abstain')
    assert m['correct_absent']==int(when=='accept')


@pytest.mark.parametrize('matrix',[
    [[1,0,0],[0,-1,0]], [[1,.1,0],[0,1,0]], [[2,0,0],[0,2,0]],
    [[True,0,0],[0,1,0]], [[1,0,'1'],[0,1,0]], [[1,0,float('nan')],[0,1,0]],
    [[1,0,float('inf')],[0,1,0]], [[1,0,10**500],[0,1,0]], [[1],[]], 2, [], [1,2]])
def test_invalid_pose(matrix):
    q,t,p = toy()
    for d in p.values():d['matrix']=matrix
    m = checked(q,t,p)
    assert m['invalid']==2 and m['utility']==-1


def test_null_accepted_pose_fails():
    q,t,p = toy()
    p['q0']['matrix']=None
    assert checked(q,t,p)['invalid']==1


@pytest.mark.parametrize('dx,dy,expected',[(.01,.01,1),(.015,.015,0),(.02,0,1),(.0201,0,0),(0,0,1)])
def test_euclidean_threshold(dx,dy,expected):
    q,t,p = toy()
    p['q0']['matrix'][0][2]+=dx
    p['q0']['matrix'][1][2]+=dy
    m=checked(q,t,p)
    assert m['pose_correct']==expected and m['utility']==1


def test_rotation_rms_on_candidate_not_query():
    import math
    q,t,p=toy()
    # Two candidate points at radii 0 and 1. RMS error below 0.02
    # although maximum displacement exceeds 0.02.
    s,c=math.sin(.026),math.cos(.026)
    p['q0']['matrix']=[[-s,-c,1],[c,-s,2]]
    assert checked(q,t,p)['pose_correct']==1


@pytest.mark.parametrize('issue',['duplicates','extra','bad_curve','not_rigid','wrong_partner','absent_pose','pool','self','malformed','missing','empty'])
def test_bad_panel(issue):
    q,t,p=toy()
    if issue=='duplicates':q.append(q[0])
    if issue=='extra':p['other']={}
    if issue=='bad_curve':q[0]['edge'][0][1]=float('nan')
    if issue=='not_rigid':t['q0']['matrix'][0][1]=1
    if issue=='wrong_partner':t['q0']['partner']='d'
    if issue=='absent_pose':t['q1']['matrix']=t['q0']['matrix']
    if issue=='pool':q[0]['candidates'].append(q[0]['candidates'][0])
    if issue=='self':q[1]['candidates'][0]['id']='q1'
    if issue=='malformed':q[0]['candidates'][0]['edge']=[[0,0],[1,True]]
    if issue=='missing':del t['q1']
    if issue=='empty':q,t,p=[],{},{}
    with pytest.raises(ValueError): evaluate(q,t,p)
