"""exp23 - `svitovyd core` on the three projects (maps built anew), the real size in Qwen3 tokens.
  python core_cmd.py    -> out/<p>_core_4000.txt"""
import sys, glob, os; sys.path.insert(0, 'C:/Projects/svitovyd'); sys.stdout.reconfigure(encoding='utf-8')
from svitovyd.core import core; from svitovyd.indexer import build_map
from tokenizers import Tokenizer
T = Tokenizer.from_file(glob.glob(os.path.expanduser('~/.cache/huggingface/hub/models--Qwen--Qwen3-4B/snapshots/*/tokenizer.json'))[0])
for p in ('sqlfluff', 'sonar', 'flink'):
    m = f'C:/Projects/Data/exp21/{p}/map20_rules5.txt'; t = build_map(f'C:/Projects/Data/exp20/{p}/repo', 2); open(m, 'w', encoding='utf-8').write(t)
    for L in (1000, 2000, 4000, 8000):
        r = core(m, L); print(p, L, '| Qwen3 tokens', len(T.encode(r['text']).ids), '| characters', len(r['text']), '| files', len(r['foundation']), '+', len(r['assembly']), '| names a file', r['names'], flush=True)
        if L == 4000: open(f'out/{p}_core_4000.txt', 'w', encoding='utf-8').write(r['text'])
print('DONE')
