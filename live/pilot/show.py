"""Generate the standalone results explorer. Synthetic profiles only, no museum images."""
from pathlib import Path
from base64 import b64encode
import json,sys
import bench,score,rescore
def export(dst):
    a=score.report();b=rescore.report()
    assert a==score.load('result') and b==rescore.load('result')
    images={};keys=score.load('keys')
    for k,t,y,ctx in bench.edge_cases():
        assert [bench.sha(im.tobytes()) for im in t]==keys[k]['pixels']
        images[k]=[b64encode(bench.cv.imencode('.png',im)[1]).decode() for im in t]
    data=dict(runs=[a,b],images=images,cv=score.load('opencv'),keys={k:v['context'] for k,v in keys.items()})
    dst.write_text((score.HERE/'page.html').read_text().replace('/*DATA*/null',json.dumps(data,separators=(',',':'))))
if __name__=='__main__':export(Path(sys.argv[1]))
