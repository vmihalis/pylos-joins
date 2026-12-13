"""Resume with a changed source in a new database. Preserve all earlier measurements.
Use the original feature extractor and compare function. Redo changed photos on every plate.
"""
import csv,json,sqlite3,fcntl,os,sys
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor
import display as old
from stream import feature,compare,flag,sha,HERE
from display import cv,np,fitz
OLD='Clutario_2008_case_1280.jpg'
NEW='Clutario_2008_case_1280_v2.jpg'
HASH='cd187d4e323b4543991bb147780276fcf6301d9421690b245ca35ba0689d135f'
NAMES=[NEW if s==OLD else s for s in old.SOURCES]
def version():
    return sha(Path(__file__).read_bytes()+old.digest().encode())
def get_regions(root):
    entries={r['file']:r for r in csv.DictReader((HERE/'photos.csv').open())}
    entries[NEW]=dict(inbox='revision',sha256=HASH)
    crops=[]
    for name in NAMES:
        row=entries[name];b=(root/row['inbox']/name).read_bytes()
        if sha(b)!=row['sha256']:raise ValueError('source changed '+name)
        a=cv.imdecode(np.frombuffer(b,np.uint8),cv.IMREAD_GRAYSCALE|cv.IMREAD_IGNORE_ORIENTATION)
        h,w=a.shape
        for box in old.windows(w,h):
            x,y,u,v=box
            buf=cv.imencode('.png',a[y:v,x:u])[1]
            crops.append((name,box,feature(buf,1050,650)))
    assert len(crops)==204
    return crops

def start(db,root):
    db.executescript('''PRAGMA journal_mode=WAL;PRAGMA synchronous=FULL;
    CREATE TABLE IF NOT EXISTS version(value TEXT PRIMARY KEY);
    CREATE TABLE IF NOT EXISTS done(idx INTEGER PRIMARY KEY);
    CREATE TABLE IF NOT EXISTS scores(idx INTEGER,name TEXT,box TEXT,c INTEGER,m INTEGER,p REAL,q REAL,PRIMARY KEY(idx,name));''')
    v=version()
    saved=db.execute('select value from version').fetchone()
    if saved:
        if saved[0]!=v:raise ValueError('version mismatch')
        return
    prev=sqlite3.connect((root/'display/display.db').resolve().as_uri()+'?mode=ro',uri=True)
    if prev.execute('select value from version').fetchone()[0]!=old.digest():raise ValueError('prior code mismatch')
    keep=prev.execute('select * from scores where name!=?',(OLD,)).fetchall()
    assert len(keep)==5*prev.execute('select count(*) from done').fetchone()[0]
    with db:
        db.execute('insert into version values(?)',(v,))
        db.executemany('insert into scores values(?,?,?,?,?,?,?)',keep)
    prev.close()

def status(db,d,phase):
    ns,leads=db.execute('select count(*),coalesce(sum(c>=12 and p>=.05 and q>=.02),0) from scores').fetchone()
    result=dict(phase=phase,source_pairs=ns,comparisons=ns*34,planned=235824,review_count=leads,complete_plates=db.execute('select count(*) from done').fetchone()[0])
    tmp=d/'summary.tmp';tmp.write_text(json.dumps(result,indent=2)+'\n');os.replace(tmp,d/'summary.json')
def run(pdfs,root,jobs):
    d=root/'revision';d.mkdir(exist_ok=True)
    lock=(d/'writer.lock').open('a');fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
    db=sqlite3.connect(d/'revision.db')
    start(db,root)
    refs=list(csv.DictReader((HERE.parent/'research/scans/plates.csv').open()))
    done={i for i, in db.execute('select idx from done')}
    if len(done)==len(refs):return status(db,d,'complete')
    status(db,d,'indexing')
    crops=get_regions(root)
    docs={i:fitz.open(pdfs/('vol'+i+'.pdf')) for i in ('1','2')}
    with ThreadPoolExecutor(jobs) as pool:
        for i,r in enumerate(refs):
            if i in done:continue
            if (d/'STOP').exists():return status(db,d,'paused')
            skip={s for s, in db.execute('select name from scores where idx=?',(i,))}
            b=docs[r['volume']].extract_image(int(r['xref']))['image']
            if sha(b)!=r['sha256']:raise ValueError('wrong plate')
            plate=feature(b,1050,850)
            def one(chip):
                name,box,v=chip
                c,m,p,q=compare(plate,v)
                return name,(flag(c,m,p,q),c,p,q,m,box)
            best={}
            for name,t in pool.map(one,[z for z in crops if z[0] not in skip]):
                if name not in best or t>best[name]:best[name]=t
            assert set(best)|skip==set(NAMES)
            with db:
                db.executemany('insert into scores values(?,?,?,?,?,?,?)',[(i,name,json.dumps(box),c,m,p,q) for name,(_,c,p,q,m,box) in best.items()])
                db.execute('insert into done values(?)',(i,))
            status(db,d,'comparing')
    status(db,d,'complete')
if __name__=='__main__':run(Path(sys.argv[1]),Path(sys.argv[2]),int(sys.argv[3]))
