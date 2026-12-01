"""1bcoder as a Harbor installed agent.

Harbor runs it inside the task's container: install() puts 1bcoder there (today's code
from a local clone, or the PyPI package), run() writes a 1bcoder script for the step's
instruction and runs it headless (`1bcoder --scriptapply`), against an Ollama on the
network — the model is not in the container.

    harbor run -c jobs/gpu229.yaml          (from this folder; see ../README.md)

Model: `model_name` (`-m`), as Ollama names it: granite4.1:3b (an `ollama/` or
`ollama_chat/` prefix is dropped). Options (`kwargs` in a job yaml, `--ak k=v`):

    host     the Ollama: http://192.168.0.229:11434, http://panteon.local:11434 ...
             (a .local name is resolved here, on the Harbor side: a container has no mDNS)
    agent    the 1bcoder agent for the step's task (default codex)
    ctx      num_ctx for every request (default 8192 — exp15's, one value for every model)
    params   more /param lines: "num_predict=3000,think=false,timeout=900"
    before   1bcoder lines run before the agent, one per line or ';'-separated
             (exp15's bedding: "/read calc.py;/run python calc.py")
    after    1bcoder lines run after the agent (exp15: "/run python calc.py")
    gate     a gate the agent runs with (default action-required, as exp15; "" = none)
    yes      true = /agent -y (every action without a question); default false = as the
             agent file says — headless, every question gets its default (Enter)
    source   a 1bcoder folder on the Harbor side to install (default: $BCODER_SRC, else
             PyPI `1bcoder`, which is older than the clone)

Each step = a new 1bcoder process (Harbor's steps start a fresh session); the files stay.
The log of every step: /logs/agent/step-<n>.log (in the trial's agent/ folder after the run).
"""
import os
import re
import shlex
import shutil
import socket
import tempfile
from pathlib import Path
from urllib.parse import urlsplit, urlunsplit

from pydantic import Field

from harbor.agents.installed.base import BaseInstalledAgent, with_prompt_template
from harbor.agents.options import InstalledAgentOptions
from harbor.environments.base import BaseEnvironment
from harbor.models.agent.context import AgentContext


class BcoderOptions(InstalledAgentOptions):
    host: str = Field(default="http://192.168.0.229:11434", description="Ollama address.")
    agent: str = Field(default="codex", description="1bcoder agent for the task.")
    ctx: int = Field(default=8192, description="num_ctx of every request.")
    params: str = Field(default="", description="More /param lines: k=v,k=v.")
    before: str = Field(default="", description="1bcoder lines before the agent.")
    after: str = Field(default="", description="1bcoder lines after the agent.")
    gate: str = Field(default="action-required", description="Gate of the agent run.")
    yes: bool = Field(default=False, description="/agent -y.")
    source: str | None = Field(default=None, description="Local 1bcoder folder to install.")


# what a 1bcoder install needs from the clone (no .git, tests, build, dist)
_SOURCE_PARTS = ["pyproject.toml", "README.md", "LICENSE", "map_query_help.txt", "_bcoder_data"]


def _lines(text: str) -> list:
    return [l.strip() for l in re.split(r"[;\n]", text or "") if l.strip()]


def _resolve_host(url: str) -> str:
    """A name the container cannot resolve (panteon.local: mDNS) -> its IP, from here."""
    parts = urlsplit(url if "://" in url else "http://" + url)
    name = parts.hostname or ""
    if name in ("localhost", "::1") or name.startswith("127."):
        raise ValueError(f"host {url}: inside the container localhost is the container itself — "
                         "give this machine's LAN address (ipconfig: 192.168.0.x) and start Ollama "
                         "with OLLAMA_HOST=0.0.0.0 (see ../README.md)")
    if not name or re.match(r"^[\d.]+$", name):
        return urlunsplit(parts)
    try:
        ip = socket.getaddrinfo(name, None, socket.AF_INET)[0][4][0]
    except OSError:
        return urlunsplit(parts)                     # left as it is: the container may know it
    netloc = ip + (f":{parts.port}" if parts.port else "")
    return urlunsplit(parts._replace(netloc=netloc))


class Bcoder(BaseInstalledAgent):
    options_model = BcoderOptions

    @staticmethod
    def name() -> str:
        return "1bcoder"

    def get_version_command(self) -> str | None:
        return "python3 -m pip show 1bcoder 2>/dev/null | sed -n 's/^Version: //p'"

    def parse_version(self, stdout: str) -> str:
        return stdout.strip().splitlines()[0] if stdout.strip() else ""

    @property
    def _o(self) -> BcoderOptions:
        return self.options

    def _source(self) -> Path | None:
        src = self._o.source or os.environ.get("BCODER_SRC")
        return Path(src) if src else None

    async def install(self, environment: BaseEnvironment) -> None:
        src = self._source()
        if src is None:
            await self.exec_as_root(environment, "python3 -m pip install -q 1bcoder")
            return
        if not (src / "chat.py").is_file():
            raise RuntimeError(f"not a 1bcoder folder: {src}")
        with tempfile.TemporaryDirectory(prefix="bcoder-src-") as tmp:
            dst = Path(tmp) / "1bcoder"
            dst.mkdir()
            for p in src.glob("*.py"):
                shutil.copy2(p, dst / p.name)
            for part in _SOURCE_PARTS:
                p = src / part
                if p.is_dir():
                    shutil.copytree(p, dst / part, ignore=shutil.ignore_patterns("__pycache__"))
                elif p.is_file():
                    shutil.copy2(p, dst / part)
            await environment.upload_dir(dst, "/installed-agent/1bcoder")
        await self.exec_as_root(environment, "python3 -m pip install -q /installed-agent/1bcoder")

    def _script(self, instruction: str) -> str:
        o = self._o
        lines = [f"/ctx {o.ctx}", f"/param num_ctx {o.ctx}"]
        for kv in [p for p in re.split(r"[,;\n]", o.params or "") if "=" in p]:
            k, v = kv.split("=", 1)
            lines.append(f"/param {k.strip()} {v.strip()}")
        if o.gate:
            lines.append(f"/proc gate on {o.gate}")
        lines += _lines(o.before)
        task = " ".join(instruction.split())             # one line: a script step is a line
        lines.append(f"/agent {o.agent} {'-y ' if o.yes else ''}{task}")
        lines += _lines(o.after)
        return "\n".join(lines) + "\n"

    @with_prompt_template
    async def run(self, instruction: str, environment: BaseEnvironment, context: AgentContext) -> None:
        model = re.sub(r"^(ollama_chat|ollama)/", "", self.model_name or "")
        if not model:
            raise ValueError("1bcoder needs a model: -m <ollama model>, e.g. -m granite4.1:3b")
        host = _resolve_host(self._o.host)
        # the step's number: one log per step (Harbor starts each step anew)
        res = await environment.exec(command="ls /logs/agent/step-*.log 2>/dev/null | wc -l")
        n = int((res.stdout or "0").strip() or 0) + 1
        script = self._script(instruction)
        await self._upload_config_text(environment, content=script,
                                       remote_path=f"/installed-agent/step-{n}.txt",
                                       filename=f"step-{n}.txt")
        log = f"/logs/agent/step-{n}.log"
        cmd = (f"mkdir -p /logs/agent && "
               f"{{ echo '[harbor] host {host} model {model}'; cat /installed-agent/step-{n}.txt; "
               f"echo '---'; }} > {log} && "
               f"1bcoder --scriptapply /installed-agent/step-{n}.txt --host {shlex.quote(host)} "
               f"--model {shlex.quote(model)} < /dev/null >> {log} 2>&1; "
               f"echo \"[harbor] exit $?\" >> {log}")
        # never a failure of the trial: a model that did nothing is scored by the verifier
        await environment.exec(command=cmd, env={"PYTHONIOENCODING": "utf-8", "NO_COLOR": "1",
                                                  "PYTHONUNBUFFERED": "1", "BCODER_NO_KEYS": "1"})
