"""exp17.16 — the `mini` arm: mini-swe-agent (Princeton, v2.4.6) on one task, read-only, with boyan and magura.

Runs with the venv's python (mini-swe-agent and litellm are not in the global Python):
    %TEMP%/exp17_16/venv-mini/Scripts/python mini_run.py <task id> <out dir> [--steps 30] [--wall 1800]
run.py calls it for the arm `mini`.

What is mini-swe-agent's own and what is ours:
  own   the agent loop (DefaultAgent), its text-based protocol (mini_textbased.yaml: a THOUGHT, then ONE
        ```mswea_bash_command block a turn; the end = `echo COMPLETE_TASK_AND_SUBMIT_FINAL_OUTPUT` as the
        first output line, what follows is the submission), its system prompt word for word, its
        observation and format-error templates
  ours  the task text (the same question as the other arms: find, read, propose, check — no edits) and the
        three commands (pi_tools.md) instead of its "reproduce, edit, test" workflow; the commands run in
        Git Bash, not cmd.exe (its LocalEnvironment uses shell=True: cmd.exe on Windows, where its own
        examples — sed, nl, cat <<EOF — do not work); Ollama through litellm (ollama_chat/), context 16k
        like the other arms; no cost limit (a local model), a step limit and a wall limit instead
The CLI `mini` needs a real Windows console (prompt_toolkit), hence the API.
"""
from __future__ import annotations

import json
import os
import subprocess
import sys
import time
from pathlib import Path

import yaml

HERE = Path(__file__).resolve().parent
BASH = r"C:\Program Files\Git\bin\bash.exe"
WS = Path(os.environ.get("TEMP", "/tmp")) / "exp17_16" / "sqlfluff"
E165 = HERE.parent / "exp16.5" / "tasks_paraphrased.jsonl"
MODEL = os.environ.get("MINI_MODEL", "granite4.1:3b")
HOST = os.environ.get("MINI_HOST", "http://localhost:11434")
CTX = 16384

INSTANCE = """Please answer this question about the repository in the current directory: {{task}}

Find the files related to this task. Read the most relevant files. Then propose the candidate files to
change (and a new file if the task needs one), and check the logic: say for each why it is part of this
change. Do not edit or create any file.

{{tools}}

## Rules

1. Every response must contain exactly one action, in triple backticks as shown below.
2. Directory or environment variable changes are not persistent: every action runs in a new subshell.
3. When you are done, give your answer as the last action, exactly like this (the first line must be
   COMPLETE_TASK_AND_SUBMIT_FINAL_OUTPUT):

```mswea_bash_command
cat <<'EOF'
COMPLETE_TASK_AND_SUBMIT_FINAL_OUTPUT
<the candidate files, one per line, each with why>
EOF
```

<system_information>
{{system}} {{release}} {{version}} {{machine}}
</system_information>

## Example of a correct response

THOUGHT: I need to see the structure of the repository first.

```mswea_bash_command
ls
```

## View file content

```mswea_bash_command
nl -ba filename.py | sed -n '10,20p'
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
    steps, wall = 30, 1800
    for flag in ("--steps", "--wall"):
        if flag in args:
            i = args.index(flag)
            val = int(args[i + 1])
            del args[i:i + 2]
            steps, wall = (val, wall) if flag == "--steps" else (steps, val)
    task_id, out = args[0], Path(args[1])
    out.mkdir(parents=True, exist_ok=True)
    task = {r["task"]: r for r in map(json.loads, open(E165, encoding="utf-8"))}[task_id]["query"]

    import minisweagent
    from minisweagent.agents.default import DefaultAgent
    from minisweagent.environments import local
    from minisweagent.models.litellm_textbased_model import LitellmTextbasedModel
    local._run = bash_run
    cfg = yaml.safe_load((Path(minisweagent.__file__).parent / "config" / "mini_textbased.yaml").read_text(encoding="utf-8"))
    a, m, e = cfg["agent"], cfg["model"], cfg["environment"]
    tools = (HERE / "pi_tools.md").read_text(encoding="utf-8").replace("Read files with the read tool. ", "")
    model = LitellmTextbasedModel(model_name=f"ollama_chat/{MODEL}",
                                  model_kwargs={"api_base": HOST, "num_ctx": CTX, **m.get("model_kwargs", {}),
                                                **({"think": False} if os.environ.get("MINI_THINK_OFF") == "1" else {})},
                                  observation_template=m["observation_template"],
                                  format_error_template=m["format_error_template"], cost_tracking="ignore_errors")
    env = local.LocalEnvironment(cwd=str(WS), env=e.get("env", {}), timeout=300)
    agent = DefaultAgent(model, env, system_template=a["system_template"], instance_template=INSTANCE,
                         step_limit=steps, cost_limit=0, wall_time_limit_seconds=wall,
                         output_path=out / "trajectory.json")
    t0 = time.time()
    try:
        res = agent.run(task, tools=tools)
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
