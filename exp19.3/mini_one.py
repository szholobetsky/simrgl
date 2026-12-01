"""exp19.3 - one question to mini-swe-agent (2.4.6), run with this folder's venv:

    venv-mini/Scripts/python mini_one.py <task file> <out dir> <model> <host> [--steps 30] [--wall 600] [--think-off]

The way of exp17.16/mini_run.py: mini-swe-agent's own loop (DefaultAgent), its text-based protocol and system
prompt as shipped (mini_textbased.yaml: a THOUGHT, then ONE ```mswea_bash_command block a turn; the end =
`echo COMPLETE_TASK_AND_SUBMIT_FINAL_OUTPUT` as the first output line); commands through Git Bash (its
LocalEnvironment uses cmd.exe on Windows, where its own examples do not work); Ollama through litellm
(ollama_chat/), no cost limit (a local model) but a step and a wall limit. Ours: the task text (the same as pi's
and as keep_process's) and the rules block. The working folder is the current folder (the runner sets it).
"""
from __future__ import annotations

import json
import os
import subprocess
import sys
import time
from pathlib import Path

import yaml

BASH = r"C:\Program Files\Git\bin\bash.exe"
CTX = 16384

INSTANCE = """Please answer this question about a long-running job, from its files in the current directory:

{{task}}

Read what you need with shell commands. Do not change, stop, start or delete anything.

## Rules

1. Every response must contain exactly one action, in triple backticks as shown below.
2. Directory or environment variable changes are not persistent: every action runs in a new subshell.
3. When you are done, give your answer as the last action, exactly like this (the first line must be
   COMPLETE_TASK_AND_SUBMIT_FINAL_OUTPUT):

```mswea_bash_command
cat <<'EOF'
COMPLETE_TASK_AND_SUBMIT_FINAL_OUTPUT
<your answer, quoting the log lines it rests on with their numbers>
EOF
```

<system_information>
{{system}} {{release}} {{version}} {{machine}}
</system_information>

## Example of a correct response

THOUGHT: I need to see what files there are first.

```mswea_bash_command
ls
```

## View file content

```mswea_bash_command
nl -ba filename.txt | sed -n '10,20p'
```
"""


def bash_run(command, cwd, env, timeout):
    """mini-swe-agent's _run, but through Git Bash (Windows): the model writes bash."""
    p = subprocess.Popen([BASH, "-c", command], text=True, cwd=cwd, env=env, encoding="utf-8", errors="replace",
                         stdout=subprocess.PIPE, stderr=subprocess.STDOUT)
    try:
        out, _ = p.communicate(timeout=timeout)
    except subprocess.TimeoutExpired:
        subprocess.run(["taskkill", "/F", "/T", "/PID", str(p.pid)], capture_output=True)
        out, _ = p.communicate()
        raise subprocess.TimeoutExpired(command, timeout, output=out)
    return subprocess.CompletedProcess(command, p.returncode, stdout=out)


def main():
    args = sys.argv[1:]
    steps, wall, think_off = 30, 600, False
    if "--think-off" in args:
        args.remove("--think-off")
        think_off = True
    for flag in ("--steps", "--wall"):
        if flag in args:
            i = args.index(flag)
            val = int(args[i + 1])
            del args[i:i + 2]
            steps, wall = (val, wall) if flag == "--steps" else (steps, val)
    task_file, out, model_name, host = args[0], Path(args[1]), args[2], args[3]
    out.mkdir(parents=True, exist_ok=True)
    task = Path(task_file).read_text(encoding="utf-8")

    import minisweagent
    from minisweagent.agents.default import DefaultAgent
    from minisweagent.environments import local
    from minisweagent.models.litellm_textbased_model import LitellmTextbasedModel
    local._run = bash_run
    cfg = yaml.safe_load((Path(minisweagent.__file__).parent / "config" / "mini_textbased.yaml").read_text(encoding="utf-8"))
    a, m, e = cfg["agent"], cfg["model"], cfg["environment"]
    model = LitellmTextbasedModel(model_name=f"ollama_chat/{model_name}",
                                  model_kwargs={"api_base": host, "num_ctx": CTX, "temperature": 0,
                                                **m.get("model_kwargs", {}), **({"think": False} if think_off else {})},
                                  observation_template=m["observation_template"],
                                  format_error_template=m["format_error_template"], cost_tracking="ignore_errors")
    env = local.LocalEnvironment(cwd=os.getcwd(), env=e.get("env", {}), timeout=120)
    agent = DefaultAgent(model, env, system_template=a["system_template"], instance_template=INSTANCE,
                         step_limit=steps, cost_limit=0, wall_time_limit_seconds=wall,
                         output_path=out / "trajectory.json")
    t0 = time.time()
    try:
        res = agent.run(task)
    except Exception as ex:                                  # a failed run is a result too
        res = {"exit_status": type(ex).__name__, "submission": str(ex)}
    msgs = agent.messages
    actions = []
    for x in msgs:
        for act in (x.get("extra") or {}).get("actions") or []:
            actions.append(act.get("command", "") if isinstance(act, dict) else str(act))
    said = "\n\n".join(x.get("content", "") if isinstance(x.get("content"), str) else ""
                       for x in msgs if x.get("role") == "assistant")
    r = {"exit_status": res.get("exit_status"), "submission": res.get("submission", ""), "actions": actions,
         "assistant": said[-8000:], "steps": sum(1 for x in msgs if x.get("role") == "assistant"),
         "seconds": int(time.time() - t0)}
    (out / "mini.json").write_text(json.dumps(r, indent=1, ensure_ascii=False), encoding="utf-8")
    print(json.dumps({k: r[k] for k in ("exit_status", "steps", "seconds")}))


if __name__ == "__main__":
    main()
