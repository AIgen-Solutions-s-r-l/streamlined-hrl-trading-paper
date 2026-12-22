#!/usr/bin/env python3
"""Run a command of the paper repo on N RunPod GPU pods, fetch results, always terminate the pods.

usage: tools/runpod_run.py --gpus N --ref <git ref> --cmd '<shell command run in the repo>' --fetch <remote dir> --out <local dir>
       [--gpu-type "NVIDIA GeForce RTX 4090"] [--cloud SECURE] [--max-minutes 60] [--upload <local dir>]
Each pod gets env SHARD=i NSHARDS=N SOURCE_COMMIT=<sha of --ref>. The key is read from ~/.config/runpod/env.
Before the command runs, the launcher checks on the pod that CUDA initializes (`cuInit(0)` returns 0).
A pod where it does not is terminated and another is deployed, up to --cuda-attempts pods per shard
(default 3); if none works the shard fails without running the command. On 2026-12-18 some pods fell
back to the CPU (`cuInit` -> CUDA_ERROR_UNKNOWN) and the command ran until its timeout (protocol
amendment A7).
--upload copies a local directory to <repo>/<fetch> on every pod before the command (e.g. the
merged phase-A outputs and selection.json for phase B of the M1 campaign; docs/m1-sizing.md).
At the end it prints an estimate of what the run spent: each pod's price times its hours, rejected pods included, as
tools/runpod_job.py does. The provider's account balance is neither read nor printed.
"""
import argparse, json, os, signal, subprocess, sys, time, urllib.request, concurrent.futures as cf
signal.signal(signal.SIGTERM, lambda *_: sys.exit(143))  # run the finally block (terminate pods) on SIGTERM too


def api_key():  # read lazily, so that the module can be imported (and tested) without a key
    return dict(l.strip().split("=", 1) for l in open(os.path.expanduser("~/.config/runpod/env")) if "=" in l)["RUNPOD_API_KEY"]


# Exit status = the return code of cuInit(0) (0 = CUDA_SUCCESS); 1 if libcuda cannot even be loaded.
CUDA_CHECK = ("python3 -c \"import ctypes, sys; "
              "sys.exit(ctypes.CDLL('libcuda.so.1').cuInit(0))\"")
REPO = "https://github.com/AIgen-Solutions-s-r-l/streamlined-hrl-trading-paper.git"
SSH = ["-o", "StrictHostKeyChecking=no", "-o", "UserKnownHostsFile=/dev/null", "-o", "LogLevel=ERROR", "-o", "ServerAliveInterval=30"]


def gql(query, variables=None):
    req = urllib.request.Request("https://api.runpod.io/graphql", json.dumps({"query": query, "variables": variables or {}}).encode(),
                                 {"Authorization": f"Bearer {api_key()}", "content-type": "application/json"})
    d = json.load(urllib.request.urlopen(req, timeout=60))
    if d.get("errors"):
        raise RuntimeError(d["errors"])
    return d["data"]


def deploy(name, gpu_type, cloud, pub):
    """Try the requested cloud, then the other one, for up to 10 minutes: capacity comes and goes.
    If the account-wide GPU cap is reached, wait for a free slot (up to 90 minutes)."""
    clouds = [cloud] + [c for c in ("SECURE", "COMMUNITY") if c != cloud]
    t0 = time.time(); tcap = None
    while True:
        capped = False
        for c in clouds:
            try:
                return _deploy(name, gpu_type, c, pub) | {"cloud": c}
            except RuntimeError as e:
                if "GPU_CONCURRENCY_EXCEEDED" in str(e):
                    capped = True; break
                if "resources" not in str(e) and "available" not in str(e):
                    raise
                print(f"{name}: no {gpu_type} on {c}, retrying", flush=True)
        if capped:
            tcap = tcap or time.time()
            if time.time() - tcap > 5400:
                raise RuntimeError(f"{name}: account GPU cap still reached after 90 minutes")
            print(f"{name}: account GPU cap reached, waiting for a free slot", flush=True)
            t0 = time.time(); time.sleep(45); continue
        if time.time() - t0 > 600:
            raise RuntimeError(f"{name}: no capacity for {gpu_type} after 10 minutes")
        time.sleep(20)


def _deploy(name, gpu_type, cloud, pub):
    q = "mutation($i: PodFindAndDeployOnDemandInput){ podFindAndDeployOnDemand(input:$i){ id costPerHr } }"
    i = {"name": name, "cloudType": cloud, "gpuCount": 1, "gpuTypeId": gpu_type,
         "imageName": "runpod/pytorch:2.4.0-py3.11-cuda12.4.1-devel-ubuntu22.04", "containerDiskInGb": 40, "volumeInGb": 0,
         "ports": "22/tcp", "supportPublicIp": True, "startSsh": True, "env": [{"key": "PUBLIC_KEY", "value": pub}]}
    return gql(q, {"i": i})["podFindAndDeployOnDemand"]


def endpoint(pid, timeout=600):
    t0 = time.time()
    while time.time() - t0 < timeout:
        p = gql('query($id:String!){ pod(input:{podId:$id}){ runtime{ ports{ ip isIpPublic privatePort publicPort } } } }', {"id": pid})["pod"]
        for x in ((p or {}).get("runtime") or {}).get("ports") or []:
            if x["privatePort"] == 22 and x["isIpPublic"]:
                return x["ip"], x["publicPort"]
        time.sleep(10)
    raise TimeoutError(f"pod {pid} has no ssh after {timeout}s")


def terminate(pid):
    """Terminate a pod; False if the request failed three times (the pod may still be billed)."""
    for _ in range(3):
        try:
            gql('mutation($id:String!){ podTerminate(input:{podId:$id}) }', {"id": pid}); return True
        except Exception as e:
            print("terminate retry", pid, e, flush=True); time.sleep(5)
    return False


class Spend:
    """Estimate of what this run's pods cost: quoted price per hour times the hours between deploy and termination.
    A pod whose termination was not confirmed keeps counting."""

    def __init__(self, clock=time.monotonic):
        self.clock, self.rows = clock, {}

    def start(self, pod):
        self.rows[pod["id"]] = {"usd_per_hour": pod["costPerHr"], "t0": self.clock(), "t1": None}

    def stop(self, pid):
        if pid in self.rows and self.rows[pid]["t1"] is None:
            self.rows[pid]["t1"] = self.clock()

    def usd(self):
        now = self.clock()
        return sum(r["usd_per_hour"] * ((now if r["t1"] is None else r["t1"]) - r["t0"]) / 3600 for r in self.rows.values())


def wait_ssh(pod):
    """Wait for the pod's ssh endpoint and for sshd to answer; return (ssh command, ip, port)."""
    ip, port = endpoint(pod["id"])
    ssh = ["ssh", *SSH, "-o", "ConnectTimeout=10", "-p", str(port), f"root@{ip}"]
    for _ in range(36):  # the port is exposed before sshd accepts connections: wait up to 6 minutes
        if subprocess.run(ssh + ["true"], capture_output=True).returncode == 0:
            return ssh, ip, port
        time.sleep(10)
    raise TimeoutError(f"pod {pod['id']}: ssh never answered")


def cuda_ok(ssh):
    """True if `cuInit(0)` returns 0 on the pod behind `ssh`."""
    try:
        return subprocess.run(ssh + [CUDA_CHECK], capture_output=True, timeout=120).returncode == 0
    except subprocess.TimeoutExpired:
        return False


def acquire_cuda_pod(name, pod, max_attempts, deploy_fn, wait_fn, check_fn, terminate_fn, log=print):
    """Return (pod, ssh, ip, port) for a pod on which CUDA initializes. A pod that fails the check
    is terminated at once and another deployed, at most `max_attempts` pods in all; if none passes,
    raise RuntimeError. Every rejected pod is terminated here; the last one, rejected for good, is left
    to the caller's final cleanup. The functions are injected so that this needs no pod."""
    for attempt in range(1, max_attempts + 1):
        ssh, ip, port = wait_fn(pod)
        if check_fn(ssh):
            return pod, ssh, ip, port
        log(f"{name}: CUDA does not initialize on pod {pod['id']} (attempt {attempt} of {max_attempts})")
        if attempt == max_attempts:
            raise RuntimeError(f"{name}: CUDA did not initialize on {max_attempts} pods; the command was not run")
        terminate_fn(pod["id"])
        pod = deploy_fn(); log(f"{name}: deployed replacement pod {pod['id']}")
    raise AssertionError("unreachable")


def run_shard(i, n, pod, a, token, pub=None, pods=None, spend=None):
    spend = Spend() if spend is None else spend

    def redeploy():
        new = deploy(f"m1-{i}", a.gpu_type, a.cloud, pub)
        if pods is not None:
            pods[i] = new  # the final cleanup terminates the pod that is in use, not the rejected one
        spend.start(new)
        return new

    def reject(pid):
        if terminate(pid):
            spend.stop(pid)
    pod, ssh, ip, port = acquire_cuda_pod(f"shard {i}", pod, a.cuda_attempts, redeploy, wait_ssh, cuda_ok, reject)
    subprocess.run(["scp", *SSH, "-P", str(port), a.tarball, f"root@{ip}:/root/repo.tar"], check=True, capture_output=True)
    unpack = ""
    if a.upload_tar:
        subprocess.run(["scp", *SSH, "-P", str(port), a.upload_tar, f"root@{ip}:/root/upload.tar"], check=True, capture_output=True)
        unpack = f"mkdir -p /root/repo/{a.fetch} && tar -xf /root/upload.tar -C /root/repo/{a.fetch}"
    script = f"""set -e
mkdir -p /root/repo && tar -xf /root/repo.tar -C /root/repo && cd /root/repo
{unpack}
pip install -q uv >/dev/null 2>&1
export SHARD={i} NSHARDS={n} SOURCE_COMMIT={a.sha}
nvidia-smi --query-gpu=name,memory.total --format=csv,noheader
cat > /root/cmd.sh <<'CMD_EOF'
{a.cmd}
CMD_EOF
timeout {a.max_minutes * 60} bash /root/cmd.sh || echo "command exit $?"
pkill -f "nvidia-smi" || true; jobs -p | xargs -r kill || true
"""
    t0 = time.time()
    r = subprocess.run(ssh + ["bash -s"], input=script, text=True, capture_output=True, timeout=a.max_minutes * 60 + 600)
    dest = os.path.join(a.out, f"shard{i}")
    os.makedirs(dest, exist_ok=True)
    open(os.path.join(dest, "stdout.log"), "w").write(r.stdout + "\n--- stderr ---\n" + r.stderr)
    subprocess.run(["scp", *SSH, "-r", "-P", str(port), f"root@{ip}:/root/repo/{a.fetch}", dest], capture_output=True)
    return i, r.returncode, time.time() - t0


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--gpus", type=int, default=1); ap.add_argument("--ref", required=True); ap.add_argument("--cmd", required=True)
    ap.add_argument("--fetch", required=True); ap.add_argument("--out", required=True)
    ap.add_argument("--gpu-type", default="NVIDIA GeForce RTX 4090"); ap.add_argument("--cloud", default="SECURE")
    ap.add_argument("--max-minutes", type=int, default=60)
    ap.add_argument("--cuda-attempts", type=int, default=3, help="pods tried per shard until cuInit(0) returns 0")
    ap.add_argument("--upload", default=None, help="local directory copied to <repo>/<fetch> on every pod")
    a = ap.parse_args(); a.out = os.path.abspath(a.out)
    # The pod never gets a GitHub credential: it receives a tarball of the commit.
    clone = os.environ.get("PAPER_REPO", os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
    subprocess.run(["git", "-C", clone, "fetch", "-q", "origin"], check=True)
    sha = subprocess.run(["git", "-C", clone, "rev-parse", a.ref], capture_output=True, text=True, check=True).stdout.strip()
    a.tarball = os.path.join(a.out, f"repo-{sha[:8]}.tar"); os.makedirs(a.out, exist_ok=True)
    subprocess.run(["git", "-C", clone, "archive", "-o", a.tarball, sha], check=True)
    open(os.path.join(a.out, "COMMIT"), "w").write(sha + "\n"); token = None
    a.sha, a.upload_tar = sha, None
    if a.upload:
        a.upload_tar = os.path.join(a.out, "upload.tar")
        subprocess.run(["tar", "-cf", a.upload_tar, "-C", os.path.abspath(a.upload), "."], check=True)
    pub = open(os.path.expanduser("~/.ssh/id_ed25519.pub")).read().strip()
    pods, spend = [], Spend()
    try:
        for i in range(a.gpus):
            pods.append(deploy(f"m1-{i}", a.gpu_type, a.cloud, pub)); spend.start(pods[-1]); print("deployed", pods[-1], flush=True)
        with cf.ThreadPoolExecutor(a.gpus) as ex:
            futs = {ex.submit(run_shard, i, a.gpus, pods[i], a, token, pub, pods, spend): i for i in range(a.gpus)}
            for f in cf.as_completed(futs):
                try:
                    i, rc, dt = f.result(); print(f"shard {i}: exit {rc} in {dt/60:.1f} min", flush=True)
                except Exception as e:  # one shard failing must not stop the others
                    print(f"shard {futs[f]}: FAILED {type(e).__name__}: {e}", flush=True)
    finally:
        # the pods in use, and any rejected pod whose termination was not confirmed
        for pid in dict.fromkeys([p["id"] for p in pods] + [i for i, r in spend.rows.items() if r["t1"] is None]):
            if terminate(pid):
                spend.stop(pid)
        time.sleep(5)
        left = gql("{ myself { pods { id } } }")["myself"]["pods"]
        alive = [p["id"] for p in left if p["id"] in spend.rows]
        print(f"terminated {len(spend.rows) - len(alive)} pods; pods left: {len(left)}; spent about ${spend.usd():.2f} (price x hours of this run's pods)", flush=True)
        if alive:
            print(f"still listed by the provider, check them: {' '.join(alive)}; the spend above may be incomplete", flush=True)


if __name__ == "__main__":
    sys.exit(main())
