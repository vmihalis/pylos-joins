"""Revisit three already identified display regions. This is a check of known examples."""
import sys,json,csv,hashlib
from pathlib import Path
import numpy as np,cv2 as cv,fitz
from stream import HERE,feature,compare,flag
sys.path.insert(0,str(HERE.parent/'next/control'))
import register
def replay(work,pdfs,photos):
    files={r['file']:r for r in csv.DictReader((HERE/'photos.csv').open())}
    refs=list(csv.DictReader((HERE.parent/'research/scans/plates.csv').open()))
    def read(name):
        f=files[name];b=(work/f['inbox']/name).read_bytes()
        assert hashlib.sha256(b).hexdigest()==f['sha256']
        return cv.imdecode(np.frombuffer(b,np.uint8),cv.IMREAD_GRAYSCALE | cv.IMREAD_IGNORE_ORIENTATION)
    scores={(i,name):row for i,name,box,*row in json.loads((HERE/'recovery/revision.json').read_text())['scores']}
    controls=register.load(photos);tc=read('Todd28382730071.jpg')
    out=[]
    for name,idx,box,bridge,side in [
        ('Z191136_3840.jpg',207,(683,570,950,990),'T1',320),
        ('Z191136_3840.jpg',525,(1530,1440,1895,1575),'Todd28382730071',520),
        ('Frank54434528289_b.jpg',525,(30,201,284,294),'Todd28382730071',520)]:
        a,b,c,d=box; im=read(name)[b:d,a:c];r=refs[idx]
        with fitz.open(pdfs/('vol'+r['volume']+'.pdf')) as doc:
            jpeg=doc.extract_image(int(r['xref']))['image']
        assert hashlib.sha256(jpeg).hexdigest()==r['sha256']
        best=scores[idx,name]
        direct=compare(feature(jpeg,1050,850),feature(cv.imencode('.png',im)[1],1050,650))
        check=register.pair(register.extract(im,side),register.extract(controls['T1'] if bridge=='T1' else tc,side))
        out.append(dict(source=name,box=box,reference=[r['volume'],r['pdf_page'],r['xref']],best_window=best,
            screen_hit=flag(*best),direct_tight_crop=direct,tight_hit=flag(*direct),intermediate=bridge,long_side=side,check=check))
    return out
if __name__=='__main__':print(json.dumps(replay(*map(Path,sys.argv[1:])),indent=2))
