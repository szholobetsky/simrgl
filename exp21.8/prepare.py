"""exp21.8 - the indexes of the past magura needs: simargl (past tasks) and gamayun; boyan and the map exist already.
  python prepare.py sqlfluff | sonar | flink"""
import os, sys, subprocess, time
p = sys.argv[1]; D = f'C:/Projects/Data/exp20/{p}/'; H = D + 'home21'; os.makedirs(H, exist_ok=True)
env = dict(os.environ, USERPROFILE=H, HOME=H, PYTHONUTF8='1', GAMAYUN_HOME=D + 'gamayun_home')      # the machine's own registries stay clean
def step(label, there, cmd):
    if os.path.isfile(there): print(label, 'is there', flush=True); return
    t = time.time(); r = subprocess.run(cmd, env=env, cwd=D, capture_output=True, text=True, encoding='utf-8', errors='replace')
    print(label, f'{time.time() - t:.0f} s', 'OK' if not r.returncode and os.path.isfile(there) else 'FAILED\n' + (r.stdout + r.stderr)[-1500:], flush=True)
step('gamayun', D + 'gamayun_home/past/triples.txt', ['gamayun', 'index', '--db', D + 'past.db', '--repo', D + 'repo', '--project', 'past'])
step('simargl', D + 'simargl/default/meta.json', ['simargl', 'index', 'units', D + 'past.db', '--project', 'default', '--store-dir', D + 'simargl', '--model', 'ollama://granite-embedding:30m'])
