"""Continuous local, event-driven catalogue matching. No network, model calls or timer.
Pass directories containing only authorized local images. Stage files under temporary
names before moving to an inbox. Delete neither a running database nor its lock.
"""
from pathlib import Path
import argparse,csv,ctypes,fcntl,hashlib,json,os,select,sqlite3,sys,time
from concurrent.futures import ThreadPoolExecutor
import fitz,numpy as np,cv2 as cv
HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE.parent/'research/scans'))
from retrieve import compare
cv.setNumThreads(1);cv.ocl.setUseOpenCL(False)
def sha(b):return hashlib.sha256(b).hexdigest()
def feature(b,outsize,limit):
    m=cv.imdecode(np.frombuffer(b,np.uint8),cv.IMREAD_GRAYSCALE|cv.IMREAD_IGNORE_ORIENTATION)
    if m is None:raise ValueError('undecodable image')
    s=min(1,outsize/max(m.shape))
    if s<1:m=cv.resize(m,None,fx=s,fy=s,interpolation=cv.INTER_AREA)
    f=cv.createCLAHE(clipLimit=2.,tileGridSize=(10,10)).apply(m)
    pts,d=cv.SIFT_create(nfeatures=limit,contrastThreshold=.02).detectAndCompute(f,None)
    if d is None or len(d)<6:return None
    return np.float32([k.pt for k in pts]),np.sqrt(d/np.maximum(d.sum(1)[:,None],1)),float(m.size)
def flag(n,reciprocal,plate,query):
    return bool(n>=12 and plate>=.05 and query>=.02)
def watcher(dirs):
    libc=ctypes.CDLL(None,use_errno=True)
    fd=libc.inotify_init1(os.O_NONBLOCK|os.O_CLOEXEC)
    if fd<0:raise OSError(ctypes.get_errno(),'inotify unavailable')
    for path in dirs:
        if libc.inotify_add_watch(fd,os.fsencode(path),0x00000008|0x00000080)<0:raise OSError(ctypes.get_errno(),'watch failed')
    return fd
def open_db(path):
    db=sqlite3.connect(path,timeout=20)
    db.executescript('''PRAGMA journal_mode=WAL; PRAGMA synchronous=FULL;
    CREATE TABLE IF NOT EXISTS items (sha TEXT PRIMARY KEY, name TEXT, error TEXT);
    CREATE TABLE IF NOT EXISTS results (sha TEXT, idx INT, n INT, reciprocal INT, plate REAL, query REAL, PRIMARY KEY(sha,idx));
    CREATE TABLE IF NOT EXISTS version (digest TEXT PRIMARY KEY);
    ''')
    return db
def summary(db,refs):
    out=[]
    for h,name,error in db.execute('select * from items order by rowid'):
        n=db.execute('select count(*) from results where sha=?',(h,)).fetchone()[0]
        top=[]
        for idx,c,m,a,b in db.execute('select idx,n,reciprocal,plate,query from results where sha=? order by n desc,plate desc,idx limit 5',(h,)):
            r=refs[idx]
            top.append(dict(part=r['volume'],page=r['pdf_page'],xref=r['xref'],inliers=c,mutual=m,plate_fraction=a,query_fraction=b,review=flag(c,m,a,b)))
        out.append(dict(source=name,sha256=h,screened=n,complete=(n==len(refs)),error=error,top=top))
    return out
def snap(db,refs,d,status):
    rec=dict(state=status,pid=os.getpid(),updated_utc=time.strftime('%Y-%m-%dT%H:%M:%SZ',time.gmtime()),
        capacity=len(refs),source_hash=db.execute('select digest from version').fetchone()[0],images=summary(db,refs))
    temp=d/'snapshot.tmp'
    temp.write_text(json.dumps(rec,indent=2,sort_keys=True)+'\n')
    os.replace(temp,d/'snapshot.json')
def enqueue(inboxes,db,images):
    for inbox in inboxes:
        for p in sorted(inbox.iterdir()):
            if p.suffix.lower() not in ('.jpg','.jpeg','.png','.webp') or p.is_symlink() or not p.is_file():continue
            if p.stat().st_size>80_000_000:continue
            try:b=p.read_bytes()
            except FileNotFoundError:continue
            h=sha(b)
            if h in images or db.execute('select 1 from items where sha=? and error is not null',(h,)).fetchone():continue
            try:
                x=feature(b,1450,1800)
                if x is None:raise ValueError('too few keypoints')
                images[h]=x;error=None
            except Exception as exc:error=str(exc)[:200]
            with db:db.execute('insert or ignore into items values(?,?,?)',(h,p.name,error))
def perform(pdfs,inboxes,work,watch=True,jobs=4):
    work.mkdir(exist_ok=True,parents=True)
    with (work/'writer.lock').open('a') as gate:
        fcntl.flock(gate,fcntl.LOCK_EX|fcntl.LOCK_NB)
        index=HERE.parent/'research/scans/plates.csv'
        with index.open() as f:refs=list(csv.DictReader(f))
        db=open_db(work/'progress.db')
        version=sha(Path(__file__).read_bytes()+index.read_bytes()+(index.parent/'retrieve.py').read_bytes()+cv.__version__.encode())
        with db:db.execute('insert or ignore into version values(?)',(version,))
        if db.execute('select count(*) from version').fetchone()[0]!=1:raise ValueError('source drift, use a new output directory')
        docs={i:fitz.open(pdfs/('vol'+i+'.pdf')) for i in ('1','2')}
        if watch:fd=watcher([*inboxes,work])
        images={};cache={}
        def task(pair):
            h,idx=pair
            return h,idx,*compare(cache[idx],images[h])
        with ThreadPoolExecutor(jobs) as pool:
            fresh=True
            while True:
                if (work/'STOP').exists():
                    snap(db,refs,work,'stopped');return
                if fresh:
                    enqueue(inboxes,db,images);fresh=False
                    todo={h:[i for i in range(len(refs)) if i not in known] for h in images
                          for known in [set(r[0] for r in db.execute('select idx from results where sha=?',(h,)))]}
                queue=[(h,i) for h,l in todo.items() for i in l[:12]]
                if queue:
                    for _,idx in queue:
                        if idx in cache:continue
                        r=refs[idx];b=docs[r['volume']].extract_image(int(r['xref']))['image']
                        if sha(b)!=r['sha256']:raise ValueError('wrong source edition')
                        cache[idx]=feature(b,1100,850)
                    with db:db.executemany('insert into results values(?,?,?,?,?,?)',pool.map(task,queue))
                    for h in todo:todo[h]=todo[h][12:]
                    snap(db,refs,work,'matching')
                else:
                    snap(db,refs,work,'listening' if watch else 'drained')
                    if not watch:return
                # Consume only inbox activity or an explicit stop signal. The
                # snapshot writes themselves must never start a new search.
                import struct
                event=False
                while select.select([fd],[],[],0 if queue or event else None)[0]:
                    data=os.read(fd,65536)
                    i=0
                    while i<len(data):
                        wd,mask,cookie,n=struct.unpack_from('iIII',data,i)
                        name=os.fsdecode(data[i+16:i+16+n].split(b'\0',1)[0])
                        if name=='STOP' or not name or Path(name).suffix.lower() in ('.jpg','.jpeg','.webp','.png'):event=True
                        i+=16+n
                    if not queue and not event:continue
                fresh=event
if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('pdfs',type=Path);p.add_argument('work',type=Path)
    p.add_argument('inboxes',nargs='+',type=Path);p.add_argument('--once',action='store_true')
    p.add_argument('--jobs',type=int,choices=range(1,9),default=4)
    a=p.parse_args();perform(a.pdfs,a.inboxes,a.work,not a.once,a.jobs)
