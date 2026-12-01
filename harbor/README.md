# harbor — the pantheon's agents in Harbor

[Harbor](https://docs.harborframework.com) (harbor 0.25) runs an agent on a task in a container and scores it with the task's
own verifier. Here it runs **1bcoder** against small local models (Ollama on this machine, on the
GPU host 192.168.0.229, on panteon.local): one task, the same verifier, the model and the host
switched in a job file.

| Folder | What | Status |
|---|---|---|
| `hrb_exp1/` | exp15's calc in four steps (fix the indentation, fix divide, add add/sub/mult, expr.py) — 1bcoder `codex` | Ready; not yet run against a model |

Each experiment folder: the task (`calc/`), the agent adapter (`bcoder_agent.py`), job files
(`jobs/*.yaml`), `run.sh`, a README and `ukr.md`.

## Running from WSL

Harbor needs Linux and Docker (it checks `docker` on PATH). On this machine: WSL with the
**Ubuntu** distro. The default distro is `podman-machine-default` (Podman's own VM) — do not
use it; open Ubuntu by name.

### 1. Once: Docker, uv, Harbor in Ubuntu

```powershell
wsl -d Ubuntu
```

Then in Ubuntu (one of the two Docker options):

- **Docker Desktop** for Windows with *Settings → Resources → WSL integration → Ubuntu* on: `docker` is there.
- **Docker Engine in Ubuntu itself** (no Desktop):
  ```bash
  curl -fsSL https://get.docker.com | sudo sh
  sudo usermod -aG docker $USER
  # systemd on, so dockerd starts with the distro:
  printf '[boot]\nsystemd=true\n' | sudo tee /etc/wsl.conf
  exit            # then in PowerShell: wsl --shutdown ; wsl -d Ubuntu
  docker run --rm hello-world
  ```

Podman instead of Docker: Harbor calls `docker` (and `docker compose`); a podman-docker shim
may work but has not been tried here.

```bash
curl -LsSf https://astral.sh/uv/install.sh | sh     # then open a new shell
uv tool install harbor
harbor --version
```

### 2. The network: the container must reach the Ollama

The model is not in the container: 1bcoder there calls an Ollama on the network.

- **GPU host / another machine** (`http://192.168.0.229:11434`): check from a container
  ```bash
  docker run --rm curlimages/curl -s http://192.168.0.229:11434/api/tags | head -c 200
  ```
- **panteon.local**: a container has no mDNS — the adapter resolves the name on the Harbor side
  and passes the IP. WSL itself must resolve it: `getent hosts panteon.local`. If it does not (WSL's
  NAT network), either write the IP in the job file, or turn on mirrored networking in
  `%UserProfile%\.wslconfig`:
  ```ini
  [wsl2]
  networkingMode=mirrored
  ```
  then `wsl --shutdown`.
- **This machine's Ollama**: never `localhost` (inside the container it is the container; the
  adapter refuses it). Ollama must listen on the network — `setx OLLAMA_HOST 0.0.0.0`, restart
  Ollama, allow port 11434 in the Windows firewall — and the job file gets this machine's LAN
  address (`ipconfig`). With mirrored networking that address works from WSL and its containers;
  with NAT use the Windows side of WSL's network: `ip route show default | awk '{print $3}'`.

One model at a time on a host (the GPU host has 6 GB): every job file here runs one trial at a
time (`n_concurrent_trials: 1`).

### 3. Run

```bash
cd /mnt/c/Projects/simrgl/harbor/hrb_exp1
chmod +x run.sh
./run.sh jobs/oracle.yaml        # the task alone (its own solutions): every step 1.0
./run.sh jobs/gpu229.yaml        # 1bcoder + granite4.1:3b on 192.168.0.229, 5 attempts
```

`run.sh` = `harbor run -c <job>` with this folder on PYTHONPATH (the adapter is imported from
it). More options go after the file: `./run.sh jobs/gpu229.yaml --n-attempts 1`. Check a job
without running it: `./run.sh jobs/gpu229.yaml --dry-run`.

The first run builds the image (python:3.12-slim + calc.py) and installs 1bcoder into each
trial's container — from the clone `C:\Projects\1bcoder` (`source:` in the job file, seen from
WSL as `/mnt/c/Projects/1bcoder`), so the run uses today's code, not the older PyPI package.

### 4. Results

`hrb_exp1/jobs_out/<job_name>/` — per trial: the reward of every step (`verifier/reward.json`:
`reward`, `points` of 6, one 0/1 per point), what the code gave (`verifier/result.json`) and the
1bcoder log of every step (`agent/step-<n>.log`: the script it ran, then everything it
printed). Browse them: `harbor view jobs_out`.

### Switching models and hosts

A job file = which model on which host: copy one, change `model_name` (as Ollama names it,
`ollama list` on that host) and `kwargs.host`. `jobs/models229.yaml` runs several models one after
another in one job. A job is the only thing to edit: the task and the adapter stay.
