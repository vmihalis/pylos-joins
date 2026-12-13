"""Recompute full display rows with the original unfiltered routine from both sides of the handover."""
import csv,json,sqlite3,sys
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor
from stream import compare,feature,flag,sha,HERE
import resume_display as r,fitz,fast_match as screen
def test(pdfs,root):
    db=sqlite3.connect((root/'revision/revision.db').resolve().as_uri()+'?mode=ro',uri=True)
    assert db.execute('select value from version').fetchone()[0]==r.version()
    refs=list(csv.DictReader((HERE.parent/'research/scans/plates.csv').open()))
    docs={i:fitz.open(pdfs/('vol'+i+'.pdf')) for i in ('1','2')}
    screen.build()
    chips=r.get_regions(root)
    indices=[207,750,751,800,894]
    with ThreadPoolExecutor(4) as pool:
        for idx in indices:
            row=refs[idx];b=docs[row['volume']].extract_image(int(row['xref']))['image']
            assert sha(b)==row['sha256']
            a=feature(b,1050,850)
            p=screen.prepare(a)
            def one(args):
                name,box,z=args
                full=compare(a,z)
                if z is not None and screen.suitable(z[1]):
                    assert full==screen.fast(a,z,p),(idx,name,box)
                c,m,u,v=full
                return name,(flag(*full),c,u,v,m,box)
            top={}
            for name,x in pool.map(one,chips):
                if name not in top or x>top[name]:top[name]=x
            saved={n:(flag(c,m,u,v),c,u,v,m,tuple(json.loads(box))) for n,box,c,m,u,v in db.execute('select name,box,c,m,p,q from scores where idx=?',(idx,))}
            assert top==saved,(idx,top,saved)
    return dict(indices=indices,group_photos=len(r.NAMES),windows_per_group=34,comparisons=len(indices)*len(chips),window_disagreements=0,stored_row_disagreements=0)
if __name__=='__main__':print(json.dumps(test(*map(Path,sys.argv[1:])),indent=2))
