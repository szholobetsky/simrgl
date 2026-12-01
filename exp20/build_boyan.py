"""exp20 step 3 — boyan on the cut: python build_boyan.py sonar|flink
<WORK>/<p>/boyan/ (no registry: BOYAN_HOME is a temporary folder)."""
import os, sys, tempfile
os.environ["BOYAN_HOME"] = os.path.join(tempfile.gettempdir(), "exp20_boyan_home")
from boyan import index
from common import wdir
p = sys.argv[1]
w = wdir(p)
index.build(os.path.join(w, "repo"), os.path.join(w, "past.db"), project=p,
            map_path=os.path.join(w, "repo", ".svitovyd", p, "map.txt"),
            out_dir=os.path.join(w, "boyan"), do_register=False,
            log=lambda *a: print(*a, flush=True))
