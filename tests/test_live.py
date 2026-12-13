import hashlib,json,csv,sys
from pathlib import Path
import pytest
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from live.pilot import score,rescore
HERE=Path(__file__).resolve().parents[1]/'live'
sys.path.insert(0,str(HERE))
import pairs,stream

def test_original_recounts():
    res=score.report()
    assert res==score.load('result')
    assert [res['E']['totals'][m]['correct'] for m in ['opencv','pixels','assisted']]==[16,10,12]
    assert all(r['correct']==10 for r in res['P']['totals'].values())
    for x in res.values():
        for r in x['totals'].values():
            assert r['positive_hit']+r['wrong_positive']+r['rejected_positive']==x['n']//2
            assert r['false_accept']+r['correct_absent']==x['n']//2
            assert not r['invalid']

def test_permuted_repeat():
    res=rescore.report()
    assert res==rescore.load('result')
    assert res['E']['stable']==dict(opencv=24,pixels=22,assisted=21)
    assert all(r['correct']==10 for r in res['P']['totals'].values())
    assert [res['E']['totals'][m]['correct'] for m in ['opencv','pixels','assisted']]==[16,12,15]
    old=score.load('opencv')
    for k,row in rescore.load('permutation').items():
        assert rescore.load('opencv')[k]['stats']==[old[row['old']]['stats']['ABCD'.index(i)] for i in row['order']]

def test_no_pair_repeats():
    for n in [1,2,23,41]:
        all_pairs=[(i,j) for i,cols in pairs.batches(n,set()) for j in cols]
        assert len(all_pairs)==len(set(all_pairs))==n*(n-1)//2
        assert all(i<j for i,j in all_pairs)
        assert set(i for i,_ in pairs.batches(n,{0,1}))==set(range(2,n-1))

