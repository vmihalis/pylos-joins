"""Look for small tablets inside group photographs. Keep features in RAM only.
The unit of review is the catalogue reference plus source, never the individual window.
"""
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor
import argparse,os,fcntl,sqlite3,sys,csv,json
import fitz,numpy as np,cv2 as cv
from stream import HERE,compare,feature,sha,flag
SOURCES=['Z191136_3840.jpg','Frank54434528289_b.jpg','Frank54434585698_b.jpg',
    'HerrGutmannsWiki_2025_case_1280.jpg','Clutario_2008_case_1280.jpg','Todd28178236870.jpg']
def windows(w,h):
    for divisor in (2,3):
        for y in range(2*divisor-1):
            for x in range(2*divisor-1):
                yield (round(w*x/(2*divisor)),round(h*y/(2*divisor)),
                    round(w*(x+2)/(2*divisor)),round(h*(y+2)/(2*divisor)))
def digest():
    base=HERE.parent/'research/scans'
    return sha(b''.join(p.read_bytes() for p in (Path(__file__),HERE/'stream.py',HERE/'photos.csv',base/'plates.csv',base/'retrieve.py'))+
               cv.__version__.encode()+fitz.VersionBind.encode())
def regions(root):
    items={r['file']:r for r in csv.DictReader((HERE/'photos.csv').open())}
    data=[]
    for name in SOURCES:
        item=items[name];b=(root/item['inbox']/name).read_bytes()
        if sha(b)!=item['sha256']:raise ValueError('wrong source '+name)
        a=cv.imdecode(np.frombuffer(b,np.uint8),cv.IMREAD_GRAYSCALE|cv.IMREAD_IGNORE_ORIENTATION)
        h,w=a.shape
        for box in windows(w,h):
            x,y,u,v=box
            # Preserve raster pixels, avoid an extra JPEG encoding, keep all windows private.
            buf=cv.imencode('.png',a[y:v,x:u])[1]
            data.append((name,box,feature(buf,1050,650)))
    return data
def summary(db,refs,work,stage):
    n=db.execute('select count(*) from done').fetchone()[0]
    count=34*len(SOURCES)
    leads=[]
    for row in db.execute('select idx,name,box,c,m,p,q from scores where c>=12 and p>=.05 and q>=.02 order by c desc,idx,name'):
        idx,name,box,c,m,p,q=row;r=refs[idx]
        leads.append(dict(volume=r['volume'],page=r['pdf_page'],xref=r['xref'],source=name,box=json.loads(box),inliers=c,mutual=m,plate_share=p,region_share=q))
    report=dict(state=stage,plates_done=n,plates_total=len(refs),comparisons=n*count,planned=len(refs)*count,leads=leads)
    tmp=work/'summary.tmp';tmp.write_text(json.dumps(report,indent=2)+'\n');os.replace(tmp,work/'summary.json')
def run(pdfs,root,jobs=3):
    d=root/'display';d.mkdir(parents=True,exist_ok=True)
    lock=(d/'writer.lock').open('a');fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
    db=sqlite3.connect(d/'display.db')
    db.executescript('''PRAGMA journal_mode=WAL;PRAGMA synchronous=FULL;
    CREATE TABLE IF NOT EXISTS version(value TEXT PRIMARY KEY);
    CREATE TABLE IF NOT EXISTS done(idx INTEGER PRIMARY KEY);
    CREATE TABLE IF NOT EXISTS scores(idx INTEGER,name TEXT,box TEXT,c INTEGER,m INTEGER,p REAL,q REAL,PRIMARY KEY(idx,name));''')
    with db:
        code=digest()
        if not db.execute('select count(*) from version').fetchone()[0]:db.execute('insert into version values(?)',(code,))
        if db.execute('select value from version').fetchone()[0]!=code:raise ValueError('source drift')
    refs=list(csv.DictReader((HERE.parent/'research/scans/plates.csv').open()))
    done={r[0] for r in db.execute('select idx from done')}
    if len(done)==len(refs):return summary(db,refs,d,'complete')
    summary(db,refs,d,'indexing')
    chips=regions(root);assert len(chips)==204
    docs={i:fitz.open(pdfs/('vol'+i+'.pdf')) for i in ('1','2')}
    # Test pre-existing control plates first. This is intentionally exploratory.
    priority=[('1','809'),('2','382'),('2','1604'),('2','146'),('2','366'),('2','416')]
    def rank(i):
        r=refs[i];k=(r['volume'],r['xref'])
        return priority.index(k) if k in priority else len(priority)+i
    with ThreadPoolExecutor(jobs) as pool:
        for i in sorted(range(len(refs)),key=rank):
            if i in done:continue
            if (d/'STOP').exists():return summary(db,refs,d,'paused')
            r=refs[i];b=docs[r['volume']].extract_image(int(r['xref']))['image']
            if sha(b)!=r['sha256']:raise ValueError('wrong plate')
            plate=feature(b,1050,850)
            def one(chip):
                name,box,v=chip
                c,m,p,q=compare(plate,v)
                return name,(flag(c,m,p,q),c,p,q,m,box)
            best={}
            for name,t in pool.map(one,chips):
                if name not in best or t>best[name]:best[name]=t
            with db:
                db.executemany('insert into scores values(?,?,?,?,?,?,?)',[(i,name,json.dumps(box),c,m,p,q) for name,(_,c,p,q,m,box) in best.items()])
                db.execute('insert into done values(?)',(i,))
            summary(db,refs,d,'comparing')
    summary(db,refs,d,'complete')
if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('pdfs',type=Path);p.add_argument('root',type=Path)
    p.add_argument('--jobs',type=int,choices=range(1,9),default=3)
    run(**vars(p.parse_args()))
