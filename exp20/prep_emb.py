"""exp20 — embed the past tasks once (cache): python prep_emb.py sonar|flink"""
import sys, time
import bm25, fingerprint
p = sys.argv[1]
t = time.time(); past = bm25.Past(p)
print("past tasks", len(past.text), "tree", len(past.tree), f"{time.time()-t:.0f}s", flush=True)
print("bm25 test:", past.rank_files("issue severity filter in the web page")[0][:5], flush=True)
for key in ("granite", "bge-large"):
    fp = fingerprint.Fingerprints(past, p, key)
    print(key, "files", len(fp.file_names), "modules", len(fp.mod_names), fp.mod_names[:30], flush=True)
