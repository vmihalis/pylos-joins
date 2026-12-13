"""Self-overlap screen for leakage and repeated views in PON IV. No contact inference.
Every unordered pair once. Per-row durable progress, resumable with a source lock.
"""
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor
import os,csv,sys,fcntl,sqlite3,json,argparse
import fitz,cv2 as cv
from stream import HERE,compare,feature,sha
def index_key():
    r=HERE.parent/'research/scans'
    return sha(b''.join(f.read_bytes() for f in [Path(__file__),HERE/'stream.py',r/'plates.csv',r/'retrieve.py'])+cv.__version__.encode()+fitz.VersionBind.encode())
def batches(n,done):
    # Interleave queries from the two parts, avoid an expensive tail of near-empty batches.
    for i in sorted(range(n-1),key=lambda j:(j*541)%n):
        if i not in done:yield i,range(i+1,n)
def save(db,refs,folder,state):
    n=len(refs);done,k=db.execute('select count(*),coalesce(sum(k),0) from batches').fetchone()
    def key(i):return [refs[i][x] for x in ['volume','pdf_page','xref']]
    flags=[dict(left=key(i),right=key(j),inliers=c,mutual=m,left_area=u,right_area=v) for i,j,c,m,u,v in db.execute('select * from hits order by c desc,i,j')]
    payload=dict(state=state,scope='Same-face reuse triage only. Keys are volume, PDF page, xref.',completed_rows=done,pairs=k,expected=n*(n-1)//2,
                 digest=db.execute('select value from version').fetchone()[0],flags=flags)
    tmp=folder/'summary.tmp'
    tmp.write_text(json.dumps(payload,indent=2,sort_keys=True)+'\n')
    os.replace(tmp,folder/'summary.json')
def run(pdfs,folder,jobs):
    folder.mkdir(exist_ok=True,parents=True)
    lock=(folder/'writer.lock').open('a');fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
    with (HERE.parent/'research/scans/plates.csv').open() as f:refs=list(csv.DictReader(f))
    db=sqlite3.connect(folder/'pairs.db')
    db.executescript('''PRAGMA journal_mode=WAL;PRAGMA synchronous=FULL;
        CREATE TABLE IF NOT EXISTS version(value TEXT PRIMARY KEY);
        CREATE TABLE IF NOT EXISTS batches(i INTEGER PRIMARY KEY,k INTEGER,max_n INTEGER);
        CREATE TABLE IF NOT EXISTS hits(i INTEGER,j INTEGER,c INTEGER,m INTEGER,u REAL,v REAL,PRIMARY KEY(i,j));''')
    key=index_key()
    with db:
        if db.execute('select count(*) from version').fetchone()[0]==0:db.execute('insert into version values(?)',(key,))
        if db.execute('select value from version').fetchone()[0]!=key:raise ValueError('source drift')
    done={i for i, in db.execute('select i from batches')}
    n=len(refs)
    if len(done)==n-1:return save(db,refs,folder,'complete')
    save(db,refs,folder,'indexing')
    docs={i:fitz.open(pdfs/('vol'+i+'.pdf')) for i in ('1','2')}
    def load(r):
        b=docs[r['volume']].extract_image(int(r['xref']))['image']
        if sha(b)!=r['sha256']:raise ValueError('source mismatch')
        return b
    def extract(b):return feature(b,680,400)
    with ThreadPoolExecutor(jobs) as pool:
        data=[]
        for i in range(0,n,40):
            if (folder/'STOP').exists():return save(db,refs,folder,'paused')
            data.extend(pool.map(extract,[load(r) for r in refs[i:i+40]]))
        for d in docs.values():d.close()
        # A missing feature set produces zero matches and no claim of dissimilarity.
        def check(j):return (i,j,*compare(data[i],data[j]))
        for i,others in batches(n,done):
            if (folder/'STOP').exists():return save(db,refs,folder,'paused')
            scores=list(pool.map(check,others))
            with db:
                db.executemany('insert into hits values(?,?,?,?,?,?)',[a for a in scores if a[2]>=8 and min(a[4],a[5])>=.015])
                db.execute('insert into batches values(?,?,?)',(i,len(scores),max(a[2] for a in scores)))
            save(db,refs,folder,'comparing')
        save(db,refs,folder,'complete')
if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('pdfs',type=Path);p.add_argument('folder',type=Path);p.add_argument('--jobs',type=int,choices=range(1,9),default=3)
    run(**vars(p.parse_args()))
