"""exp21 - BM25 (k1 1.2, b 0.75), words as they are or names split: the same code as in run.py."""
import re
import collections as C, math
from svitovyd.graph import _COMMON
WORD=re.compile(r'[A-Za-z]+|[0-9]+'); CAM=re.compile(r'[A-Z]+(?=[A-Z][a-z])|[A-Z]?[a-z]+|[A-Z]+|[0-9]+')
def raw(t): return [w.lower() for w in re.findall(r'\w+',t) if len(w)>1]
def split(t):                                  # a name and its parts
    o=[]
    for w in re.findall(r'\w+',t):
        p=[x.lower() for x in CAM.findall(w)]; o+=[x for x in p if len(x)>1]
        if len(p)>1: o.append(w.lower())
    return o
class BM25:
    def __init__(s,docs,tok,k1=1.2,b=.75):
        s.tok=tok; s.post=C.defaultdict(list); s.len={}
        for f,t in docs.items():
            c=C.Counter(tok(t)); s.len[f]=sum(c.values())
            for w,n in c.items(): s.post[w].append((f,n))
        s.N=len(docs); s.av=sum(s.len.values())/s.N; s.k1=k1; s.b=b
    def find(s,q,top=50):
        sc=C.Counter()
        for w in set(s.tok(q)):
            if w in _COMMON: continue
            p=s.post.get(w,()); idf=math.log(1+(s.N-len(p)+.5)/(len(p)+.5))
            for f,n in p: sc[f]+=idf*n*(s.k1+1)/(n+s.k1*(1-s.b+s.b*s.len[f]/s.av))
        return sorted(sc,key=lambda f:(-sc[f],f))[:top]

