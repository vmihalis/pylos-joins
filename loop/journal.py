"""Content-checked, one-writer, atomic event log on local POSIX disks."""
import fcntl, hashlib, json, os, tempfile, time
from pathlib import Path

def encode(x):
    return (json.dumps(x, allow_nan=False, sort_keys=True, separators=(',',':'))+'\n').encode()

def digest(x):
    return hashlib.sha256(encode(x)).hexdigest()

def require(ok,why):
    if not ok: raise ValueError(why)

def store(path,value):
    raw=encode(value)
    with tempfile.NamedTemporaryFile(dir=path.parent, prefix='.part-', delete=False) as f:
        f.write(raw)
        f.flush()
        os.fsync(f.fileno())
    try:
        # Link rather than replace, even after an interrupted process.
        os.link(f.name,path)
    finally:
        os.unlink(f.name)
    sync=os.open(path.parent,os.O_RDONLY)
    try: os.fsync(sync)
    finally: os.close(sync)

class Paused(Exception): pass

class Journal:
    def __init__(self,path,limit=None,replay=False,quiet=False):
        self.path=Path(path)
        self.limit=limit
        self.replay=replay
        self.quiet=quiet
        self.seq=0
        self.prev='0'*64

    def __enter__(self):
        if self.replay:require(self.path.is_dir(),'missing run')
        self.path.mkdir(parents=True,exist_ok=True)
        self.fd=os.open(self.path,os.O_RDONLY)
        try:
            fcntl.flock(self.fd,fcntl.LOCK_EX|fcntl.LOCK_NB)
            visible={p.name for p in self.path.iterdir() if not p.name.startswith('.part-')}
            self.sealed='complete.json' in visible
            visible.discard('complete.json')
            self.count=len(visible)
            require(visible=={f'{n:04}.json' for n in range(self.count)},'foreign file or broken event sequence')
            require(not self.replay or self.sealed, 'replay requires complete run')
            return self
        except BaseException:
            os.close(self.fd)
            raise

    def __exit__(self,*_):
        os.close(self.fd)

    def event(self,tag,request,compute):
        i=self.seq
        path=self.path/f'{i:04}.json'
        base=dict(seq=i,stage=tag,previous=self.prev,request=request)
        if i<self.count:
            raw=path.read_bytes()
            obj=json.loads(raw)
            require(raw==encode(obj),'non-canonical event')
            data=obj['data']
            require(digest(data)==obj['sha256'],f'damaged record {i}')
            require(all(encode(data[k])==encode(v) for k,v in base.items()),f'drift at record {i}: {tag}')
            if self.replay:
                require(digest(compute())==digest(data['result']),f'replay differed at {i}: {tag}')
        else:
            require(not self.sealed and not self.replay,'sealed run missing an event')
            if self.limit is not None and i>=self.limit: raise Paused
            start=time.perf_counter()
            cpu=time.process_time()
            result=compute()
            data=dict(**base,result=result,wall_s=round(time.perf_counter()-start,6),
                      cpu_s=round(time.process_time()-cpu,6))
            obj=dict(data=data,sha256=digest(data))
            store(path,obj)
            if not self.quiet:print(f"{i:02}  {tag:15}  {request.get('name','')}  {data['wall_s']:.3f}s",flush=True)
        self.seq+=1
        self.prev=obj['sha256']
        # Always normalize keys/types identically for fresh execution and recovery.
        return json.loads(encode(data['result']))

    def finish(self,summary):
        require(self.seq>=self.count,'unexpected trailing records')
        report=dict(events=self.seq,head=self.prev,summary=summary)
        target=self.path/'complete.json'
        if self.sealed:
            require(target.read_bytes()==encode(report),'summary does not agree with events')
        else: store(target,report)
        return report
