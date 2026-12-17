"""exp21 - svitovyd find, the same ranking as query.find_files but with the map read once (checked equal), and RRF."""
import re,math,collections as C
from svitovyd.query import parse_map,find_files
from svitovyd.graph import _COMMON
class Fast:
    def __init__(s,mp):
        d,l=parse_map(mp); s.n=len(d); s.files=list(d); s.defs=C.defaultdict(set); s.uses=C.defaultdict(set)
        for f,v in d.items():
            for n in v: s.defs[n.lower()].add(f)
        for f,x in l.items():
            for r in x.values():
                for n,k in r.items():
                    if k!='expr': s.uses[n.lower()].add(f)
        s.path={f:f.replace('\\','/').lower() for f in d}; s.cache={}
    def level(s,w):
        if w in s.cache: return s.cache[w]
        b=C.defaultdict(float); u=C.defaultdict(float)
        for n,fs in s.defs.items():
            if w in n:
                v=4.0 if w==n else 1+2*len(w)/len(n)
                for f in fs: b[f]=max(b[f],v)
        for n,fs in s.uses.items():
            if w in n:
                v=1.0 if w==n else .5*len(w)/len(n)
                for f in fs: u[f]=max(u[f],v)
        for f,p in s.path.items():
            if w not in p: continue
            st=p.rsplit('/',1)[-1].split('.')[0]
            if w==st: b[f]+=3
            elif w in st: b[f]+=1.5*len(w)/len(st)
            elif not b.get(f): b[f]=.5
        s.cache[w]={f:b.get(f,0)+u.get(f,0) for f in set(b)|set(u) if b.get(f,0)+u.get(f,0)}
        return s.cache[w]
    def find(s,q,top=10):
        ws=list(dict.fromkeys(w.lower() for w in re.findall(r'\w{2,}',q))); ws=[w for w in ws if w not in _COMMON and len(w)>2] or ws
        sc=C.Counter(); h=C.Counter()
        for w in ws:
            lv=s.level(w); r=math.log(1+s.n/max(1,len(lv)))
            for f,v in lv.items(): sc[f]+=v*r; h[f]+=1
        for f in sc: sc[f]*=h[f]/len(ws)
        return sorted(sc,key=lambda f:(-sc[f],f))[:top]
def rrf(*ls,k=60):
    s=C.Counter()
    for l in ls:
        for i,f in enumerate(l): s[f]+=1/(k+i+1)
    return sorted(s,key=lambda f:(-s[f],f))
