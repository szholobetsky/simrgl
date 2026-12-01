"""exp20 step 1b — the cut: a clone at the last commit before the first test task, the past-only db.

python cut.py sonar|flink
- <WORK>/<p>/repo : `git clone --shared --no-checkout` of the project's clone (the original is only
  read), checked out at the cut commit (first-parent history, committer date < cut);
- <WORK>/<p>/past.db : the task db without any commit from the cut on and without the test tasks;
- exp20/<p>/cut.json gains the cut commit; exp20/<p>/gold.json = {task: {"gold": [...], "exists": [...]}}
  (exists = the gold files present in the cut's tree; the others were created later and cannot be
  retrieved).
"""
from __future__ import annotations

import json
import os
import shutil
import sqlite3
import subprocess
import sys
from datetime import timedelta

from common import PROJECTS, pdir, wdir, tests, parse_date


def git(repo, *args):
    return subprocess.run(["git", "-C", repo, *args], capture_output=True, text=True,
                          encoding="utf-8", errors="replace", check=True).stdout


def main(project: str) -> None:
    src = PROJECTS[project]["repo"]
    cj_path = os.path.join(pdir(project), "cut.json")
    cj = json.load(open(cj_path))
    cut = cj["cut"]
    before = (parse_date(cut) - timedelta(seconds=1)).isoformat()      # git's --before is inclusive
    sha = git(src, "rev-list", "-1", "--first-parent", f"--before={before}", "HEAD").strip()
    repo = os.path.join(wdir(project), "repo")
    if not os.path.isdir(os.path.join(repo, ".git")):
        subprocess.run(["git", "clone", "--shared", "--no-checkout", "-q", src, repo], check=True)
    subprocess.run(["git", "-C", repo, "config", "core.longpaths", "true"], check=True)   # flink's paths
    subprocess.run(["git", "-C", repo, "-c", "advice.detachedHead=false", "checkout", "-q", "-f", sha],
                   check=True)
    date = git(repo, "log", "-1", "--format=%cI", sha).strip()
    print(project, "cut commit", sha[:12], date)

    test = tests(project)
    names = {t["task"] for t in test}
    # no test commit may be in the cut's history
    leaked = 0
    db = sqlite3.connect(PROJECTS[project]["db"])
    test_shas = {s for (s, n) in db.execute("SELECT DISTINCT SHA, TASK_NAME FROM COMMITS") if n in names}
    for s in list(test_shas)[:400]:
        r = subprocess.run(["git", "-C", repo, "merge-base", "--is-ancestor", s, sha])
        leaked += r.returncode == 0
    print("test commits checked", min(400, len(test_shas)), "already in the cut:", leaked)

    past = os.path.join(wdir(project), "past.db")
    if os.path.exists(past):
        os.remove(past)
    shutil.copyfile(PROJECTS[project]["db"], past)
    p = sqlite3.connect(past)
    cutd = parse_date(cut)
    p.create_function("before_cut", 1, lambda d: 1 if d and parse_date(d) < cutd else 0)
    p.execute("DELETE FROM COMMITS WHERE before_cut(CMT_DATE) = 0")
    p.executemany("DELETE FROM COMMITS WHERE TASK_NAME = ?", [(n,) for n in names])
    p.execute("DELETE FROM TASKS WHERE NAME NOT IN (SELECT DISTINCT TASK_NAME FROM COMMITS WHERE TASK_NAME IS NOT NULL)")
    p.commit()
    n_t = p.execute("SELECT COUNT(*) FROM TASKS").fetchone()[0]
    n_c = p.execute("SELECT COUNT(*) FROM COMMITS").fetchone()[0]
    p.execute("VACUUM")
    p.close()
    print("past db:", n_t, "tasks,", n_c, "commit rows")

    tree = set(git(repo, "ls-files").splitlines())
    gold = {t["task"]: {"gold": t["gold"], "exists": [f for f in t["gold"] if f in tree]} for t in test}
    json.dump(gold, open(os.path.join(pdir(project), "gold.json"), "w"), indent=0)
    g = sum(len(v["gold"]) for v in gold.values())
    e = sum(len(v["exists"]) for v in gold.values())
    print(f"gold files {g}, existing at the cut {e} ({e / g:.0%}), tasks with none existing "
          f"{sum(1 for v in gold.values() if not v['exists'])}")
    cj.update({"commit": sha, "commit_date": date, "past_tasks_db": n_t, "test_commits_in_cut": leaked})
    json.dump(cj, open(cj_path, "w"), indent=1)


if __name__ == "__main__":
    main(sys.argv[1])
