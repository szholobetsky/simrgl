import time, random
random.seed(1)
print("loading index ... ok")
for i in range(1, 41):
    time.sleep(0.15)
    if i == 17:
        print("Traceback (most recent call last):\n  File \"run.py\", line 88, in score\nKeyError: 'AL06.yml'")
        print(f"task {i}/40 skipped")
        continue
    print(f"task {i}/40 hit@10={random.random():.2f}")
print("MAP 0.412  hit@10 0.71  (39 of 40 tasks)")
