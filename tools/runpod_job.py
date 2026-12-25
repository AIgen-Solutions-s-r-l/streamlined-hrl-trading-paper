#!/usr/bin/env python3
"""Run one long command of the paper repo on ONE RunPod pod with G GPUs, detached from the launcher.

usage: tools/runpod_job.py --name <run> --ref <git ref> --gpu-count G --cmd '<shell, run in the repo>'
           --fetch <dir in the repo> [--fetch ...] --out <local dir> --max-minutes M
           [--gpu-type "NVIDIA GeForce RTX 4090" ...] [--disk-gb 80] [--sync-minutes 15]
           [--exclude <rsync pattern> ...] [--upload <local dir>:<dir in the repo or /abs> ...]
           [--ledger <jsonl>] [--attach] [--programme hrl-search|exec-study] [--bundle]

`tools/runpod_run.py` starts N one-GPU pods and holds the command in an ssh session. This launcher
is for jobs of hours whose processes share a filesystem (experiments/xl: one process per GPU and
one --out directory):
- the command is started with nohup on the pod, so a dropped ssh connection does not stop it;
- the launcher polls for its exit, copies every --fetch directory back every --sync-minutes (partial
  results survive a failure) and always terminates the pod at the end;
- a watchdog on the pod removes the pod by itself --max-minutes + 20 after the start, so a launcher
  that died cannot leave it running (needs runpodctl and the pod's own id; reported if missing);
- <out>/pod.json names the pod: --attach resumes polling it after a launcher crash;
- a pod on which CUDA does not initialize, or whose download rate is below --min-mbps, is replaced
  before the job starts (up to 5 pods);
- every run appends pod, GPUs, price, hours and cost to --ledger;
- the pod's start command arms a timer that removes the pod --max-minutes + 20 minutes after the
  container starts: a deadline that needs neither ssh, nor an upload, nor this launcher. Checked on
  2026-12-21: a pod left alone removed itself on time, with sshd started as usual. The provider's
  own `terminateAfter` field is accepted but was not enforced in the same test, so it is not used;
- a pod that stays unreachable for --unreachable-minutes is terminated, and --max-minutes is
  enforced whether or not the pod answers;
- placement: every pod's machine, data centre and country are recorded; a machine whose pod was
  rejected (no CUDA, slow network) is remembered in --state-dir and a later pod on it is terminated
  at once; --data-center pins the first attempts to named data centres; up to --attempts pods are
  tried, --retry-wait seconds apart (on 2026-12-22 ten pods in a row came from machines with a
  0.2-0.5 MB/s network);
- a reservation whose launch never started the command (no usable pod) is released, so the same
  reservation can be launched again; once the command has started, the claim stays for good;
- with --reservation <ledger row id> (docs/hrl-search.md, section 6) the launch needs an open
  reservation merged on origin/v2 and present in the code sent to the pod, for this run, this
  number of GPUs, at most its minutes and its price; a reservation starts one launch only (a claim
  file created with O_EXCL under --claims-dir on this host, the only one holding the provider key).
- --programme selects the ledger the reservation is checked against (default hrl-search). exec-study
  (docs/exec-study-protocol.md, section 10) is results/exec-study/ledger.jsonl with its own cap and largest
  reservation, and no pod of it starts without --reservation;
- by default the pod gets an archive of --ref, without .git. With --bundle it gets a git bundle of --ref and
  origin/v2 and checks --ref out, so that code which reads origin/v2 works there (the execution study's
  confirmation). A bundle holds commits and two ref names: no remote, no configuration, no credential.
The command sees NGPUS=G and SOURCE_COMMIT=<sha>. The pod never gets a GitHub credential.
"""
import argparse, json, os, shlex, subprocess, sys, tempfile, time
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import runpod_run as R  # gql, wait_ssh, terminate, SSH options, CUDA check, SIGTERM -> finally

IMAGE = "runpod/pytorch:2.4.0-py3.11-cuda12.4.1-devel-ubuntu22.04"


def iso(t):
    return time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime(t))


def deadline_cmd(seconds):
    """Container start command: remove the pod `seconds` after the container starts, then run the image's
    own start script (sshd). `$RUNPOD_POD_ID` and the pod's own key are in the container's environment."""
    return f"bash -c '(sleep {int(seconds)}; runpodctl remove pod $RUNPOD_POD_ID) > /root/deadline.log 2>&1 & exec /start.sh'"


PROGRAMMES = ("hrl-search", "exec-study")  # xl/ledger.py's `programmes()`
BUNDLE_REF = "refs/remotes/origin/v2"
JOB_REF = "refs/heads/runpod-job"  # --ref's commit in the bundle


def git(repo, *args):
    return subprocess.run(["git", "-C", repo, *args], capture_output=True, text=True, check=True).stdout.strip()


def make_bundle(clone, sha, path):
    """A bundle of commit `sha` and the clone's origin/v2, with their history. It is made in a bare repository
    of its own that borrows the clone's objects, so that the clone is not touched and nothing else of it (refs,
    remotes, configuration) can enter."""
    if git(clone, "rev-parse", "--is-shallow-repository") != "false":
        raise RuntimeError(f"{clone} is a shallow clone: its bundle would not be complete (git fetch --unshallow)")
    v2 = git(clone, "rev-parse", "--verify", BUNDLE_REF + "^{commit}")
    objects = git(clone, "rev-parse", "--path-format=absolute", "--git-path", "objects")
    with tempfile.TemporaryDirectory() as d:
        subprocess.run(["git", "init", "-q", "--bare", d], check=True, capture_output=True)
        with open(os.path.join(d, "objects", "info", "alternates"), "w") as f:
            f.write(objects + "\n")
        git(d, "update-ref", BUNDLE_REF, v2)
        git(d, "update-ref", JOB_REF, sha)
        git(d, "bundle", "create", os.path.abspath(path), BUNDLE_REF, JOB_REF)


def checkout_cmd(sha, bundle="/root/repo.bundle", repo="/root/repo"):
    """Shell command that makes `repo` a git checkout of `sha`, detached, with origin/v2, from the bundle."""
    b, r = shlex.quote(bundle), shlex.quote(repo)
    return (f"(command -v git >/dev/null || (apt-get update -qq && apt-get install -y -qq git) >/dev/null 2>&1) && "
            f"git init -q {r} && git -C {r} fetch -q {b} '+{BUNDLE_REF}:{BUNDLE_REF}' '+{JOB_REF}:{JOB_REF}' && "
            f"git -C {r} checkout -q --detach {shlex.quote(sha)}")


def load_ledger(clone):
    """experiments/xl/xl/ledger.py of the clone, loaded by path (it needs the standard library only)."""
    import importlib.util
    spec = importlib.util.spec_from_file_location("runpod_ledger", os.path.join(clone, "experiments", "xl", "xl", "ledger.py"))
    m = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = m  # a dataclass looks its own module up
    spec.loader.exec_module(m)
    return m


def reservation_problems(row, shipped_ledger, name, gpu_count, max_minutes):
    """Why this launch may not use the reservation `row` (an open reservation, as the ledger returns it)."""
    out = []
    if row["row_id"] not in shipped_ledger:
        out.append("the code sent to the pod (--ref) does not contain the reservation row")
    if name != row["run_id"]:
        out.append(f"--name {name} is not the reservation's run {row['run_id']}")
    if gpu_count != row.get("gpus"):
        out.append(f"--gpu-count {gpu_count} is not the reservation's {row.get('gpus')}")
    if max_minutes > row.get("max_minutes", 0):
        out.append(f"--max-minutes {max_minutes} exceeds the reservation's {row.get('max_minutes')}")
    return out


def price_ok(pod, row):
    """The pod costs at most what the reservation's pod time was computed with."""
    return pod["costPerHr"] <= row["gpus"] * row["usd_per_gpu_hour"] * (1 + 1e-6)


def claim(claims_dir, reservation, record):
    """Single use: create <claims_dir>/<reservation>.json or refuse if it exists (O_EXCL)."""
    os.makedirs(claims_dir, exist_ok=True)
    f = os.path.join(claims_dir, reservation + ".json")
    try:
        fd = os.open(f, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600)
    except FileExistsError:
        raise SystemExit(f"reservation {reservation} has already started a launch: {open(f).read().strip()}") from None
    with os.fdopen(fd, "w") as h:
        json.dump(record, h)
    return f


def bad_machines(state_dir):
    """Machines whose pods this host rejected: {machineId: {"why", "when", "data_center", "location"}}."""
    try:
        return json.load(open(os.path.join(state_dir, "bad_machines.json")))
    except (FileNotFoundError, ValueError):
        return {}


def remember_bad(state_dir, pod, why):
    if not pod.get("machineId"):
        return
    os.makedirs(state_dir, exist_ok=True)
    d = bad_machines(state_dir)
    d[pod["machineId"]] = {"why": why, "when": iso(time.time()), "data_center": pod.get("data_center"), "location": pod.get("location")}
    f = os.path.join(state_dir, "bad_machines.json")
    json.dump(d, open(f + ".tmp", "w"), indent=1); os.replace(f + ".tmp", f)


def release_claim(claims_dir, reservation):
    """Give a reservation back when its launch never started the command."""
    try:
        os.remove(os.path.join(claims_dir, reservation + ".json")); return True
    except FileNotFoundError:
        return False


def deploy(a, pub, data_center=None):
    """Try each GPU type on each cloud until one pod with a.gpu_count GPUs starts; wait on the account cap.
    With `data_center`, only that data centre is tried, once: None is returned if it has no capacity."""
    q = ("mutation($i: PodFindAndDeployOnDemandInput){ podFindAndDeployOnDemand(input:$i)"
         "{ id costPerHr machineId machine { dataCenterId location } } }")
    t0 = time.time()
    life = (a.max_minutes + a.terminate_margin) * 60
    while True:
        capped = False
        for gpu in a.gpu_type:
            for cloud in ("SECURE", "COMMUNITY"):
                i = {"name": a.name, "cloudType": cloud, "gpuCount": a.gpu_count, "gpuTypeId": gpu, "imageName": IMAGE,
                     "containerDiskInGb": a.disk_gb, "volumeInGb": 0, "ports": "22/tcp", "supportPublicIp": True,
                     "startSsh": True, "env": [{"key": "PUBLIC_KEY", "value": pub}], "dockerArgs": deadline_cmd(life)}
                if data_center:
                    i["dataCenterId"] = data_center
                try:
                    p = R.gql(q, {"i": i})["podFindAndDeployOnDemand"]
                    m = p.pop("machine", None) or {}
                    return p | {"cloud": cloud, "gpu_type": gpu, "gpus": a.gpu_count, "self_removal_s": life,
                                "data_center": m.get("dataCenterId"), "location": m.get("location")}
                except RuntimeError as e:
                    if "GPU_CONCURRENCY_EXCEEDED" in str(e):
                        capped = True; break
                    if "resources" not in str(e) and "available" not in str(e):
                        raise
            if capped:
                break
        if data_center and not capped:
            return None
        if time.time() - t0 > a.deploy_minutes * 60:
            raise RuntimeError(f"no pod with {a.gpu_count} x {a.gpu_type} after {a.deploy_minutes} minutes"
                               + (" (account GPU cap reached)" if capped else ""))
        print("account GPU cap reached, waiting" if capped else f"no {a.gpu_count} x {a.gpu_type} available, retrying", flush=True)
        time.sleep(45)


NET_CHECK = r"""python3 - <<'PY'
import json, time, urllib.request
try:
    u = [f["url"] for f in json.load(urllib.request.urlopen("https://pypi.org/pypi/jaxlib/json", timeout=20))["urls"] if f["url"].endswith(".whl")][0]
    t, n = time.time(), 0
    with urllib.request.urlopen(u, timeout=20) as r:
        while time.time() - t < 8:
            b = r.read(1 << 20)
            if not b:
                break
            n += len(b)
    print(int(n / (time.time() - t)))
except Exception:
    print(0)
PY"""


def net_rate(ssh):
    """Download rate from PyPI on the pod, in MB/s (0 on failure). On 2026-12-21 one pod installed the
    CUDA wheels at 0.3 MB/s: such a pod is replaced before the job starts."""
    try:
        return int(subprocess.run(ssh + [NET_CHECK], capture_output=True, text=True, timeout=90).stdout.strip() or 0) / 1e6
    except (subprocess.TimeoutExpired, ValueError):
        return 0.0


def sh(ssh, cmd, timeout=120, **kw):
    return subprocess.run(ssh + [cmd], capture_output=True, text=True, timeout=timeout, **kw)


def fetch(a, ip, port):
    """Copy every --fetch directory and the job log back; never raises."""
    e = "ssh " + " ".join(R.SSH) + f" -o ConnectTimeout=20 -p {port}"
    ok = True
    for d in a.fetch:
        dest = os.path.join(a.out, os.path.basename(d.rstrip("/"))); os.makedirs(dest, exist_ok=True)
        cmd = ["rsync", "-a", "--partial", "-e", e] + [x for p in a.exclude for x in ("--exclude", p)] + [f"root@{ip}:/root/repo/{d.rstrip('/')}/", dest + "/"]
        try:
            ok &= subprocess.run(cmd, capture_output=True, timeout=3600).returncode == 0
        except subprocess.TimeoutExpired:
            ok = False
    try:
        subprocess.run(["scp", *R.SSH, "-P", str(port), f"root@{ip}:/root/job.log", os.path.join(a.out, "job.log")], capture_output=True, timeout=600)
    except subprocess.TimeoutExpired:
        ok = False
    return ok


def start(a, pod, ssh, ip, port):
    n = sh(ssh, "nvidia-smi -L | wc -l").stdout.strip()
    if n != str(a.gpu_count):
        raise RuntimeError(f"pod {pod['id']} shows {n!r} GPUs, expected {a.gpu_count}")
    remote, unpack = (("/root/repo.bundle", checkout_cmd(a.sha)) if a.bundle else
                      ("/root/repo.tar", "mkdir -p /root/repo && tar -xf /root/repo.tar -C /root/repo"))
    subprocess.run(["scp", *R.SSH, "-P", str(port), a.tarball, f"root@{ip}:{remote}"], check=True, capture_output=True, timeout=1800)
    r = sh(ssh, f"{unpack} && (command -v rsync >/dev/null || "
                "(apt-get update -qq && apt-get install -y -qq rsync) >/dev/null 2>&1); command -v rsync", timeout=900)
    if r.returncode != 0:
        raise RuntimeError(f"pod setup failed: {r.stderr[-400:]}")
    for spec in a.upload:
        src, dst = spec.rsplit(":", 1)
        dst = dst if dst.startswith("/") else f"/root/repo/{dst}"
        sh(ssh, f"mkdir -p {dst}")
        e = "ssh " + " ".join(R.SSH) + f" -p {port}"
        subprocess.run(["rsync", "-a", "-e", e, src.rstrip("/") + "/", f"root@{ip}:{dst}/"], check=True, capture_output=True, timeout=7200)
        print(f"uploaded {src} -> {dst}", flush=True)
    wd = a.watchdog_seconds or a.max_minutes * 60 + 1200
    script = f"""E=$(tr '\\0' '\\n' < /proc/1/environ | grep -E '^RUNPOD_(POD_ID|API_KEY)=' | xargs)
[ -n "$E" ] && export $E
for i in 1 2 3; do python3 -m pip install -q uv > /root/uv-install.log 2>&1 && break; sleep 10; done
command -v uv >/dev/null || {{ echo "uv could not be installed:"; tail -n 5 /root/uv-install.log; exit 3; }}
nvidia-smi --query-gpu=index,name,memory.total --format=csv,noheader
cat > /root/cmd.sh <<'CMD_EOF'
{a.cmd}
CMD_EOF
cat > /root/run.sh <<'RUN_EOF'
cd /root/repo
export NGPUS={a.gpu_count} SOURCE_COMMIT={a.sha}
bash /root/cmd.sh > /root/job.log 2>&1
echo $? > /root/job.exit
RUN_EOF
if command -v runpodctl >/dev/null && [ -n "$RUNPOD_POD_ID" ]; then
  nohup setsid bash -c "sleep {wd}; runpodctl remove pod $RUNPOD_POD_ID" > /root/watchdog.log 2>&1 &
  echo "watchdog armed: pod removes itself after {wd} s"
else
  echo "watchdog NOT armed (no runpodctl or pod id)"
fi
rm -f /root/job.exit
nohup setsid bash /root/run.sh > /dev/null 2>&1 &
echo started
"""
    r = subprocess.run(ssh + ["bash -s"], input=script, text=True, capture_output=True, timeout=600)
    print(r.stdout.strip(), flush=True)
    if "started" not in r.stdout:
        raise RuntimeError(f"job did not start (exit {r.returncode}): {r.stdout[-400:]} {r.stderr[-400:]}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--name", required=True); ap.add_argument("--ref", required=True); ap.add_argument("--cmd", required=True)
    ap.add_argument("--fetch", action="append", required=True); ap.add_argument("--out", required=True)
    ap.add_argument("--gpu-count", type=int, default=1); ap.add_argument("--gpu-type", action="append", default=None)
    ap.add_argument("--disk-gb", type=int, default=80); ap.add_argument("--max-minutes", type=int, required=True)
    ap.add_argument("--sync-minutes", type=float, default=15); ap.add_argument("--deploy-minutes", type=int, default=30)
    ap.add_argument("--exclude", action="append", default=[]); ap.add_argument("--upload", action="append", default=[])
    ap.add_argument("--ledger", default=None); ap.add_argument("--attach", action="store_true")
    ap.add_argument("--min-mbps", type=float, default=5.0, help="minimum PyPI download rate on the pod, MB/s")
    ap.add_argument("--watchdog-seconds", type=int, default=None, help="override the pod's self-removal delay (testing)")
    ap.add_argument("--terminate-margin", type=int, default=20, help="minutes after --max-minutes at which the pod removes itself")
    ap.add_argument("--unreachable-minutes", type=int, default=30, help="terminate a pod that has not answered for this long")
    ap.add_argument("--reservation", default=None, help="ledger row id of the run's reservation (docs/hrl-search.md, section 6)")
    ap.add_argument("--programme", choices=PROGRAMMES, default="hrl-search", help="whose ledger holds the reservation")
    ap.add_argument("--bundle", action="store_true", help="ship a git bundle (--ref and origin/v2) and check it out on the pod")
    ap.add_argument("--claims-dir", default=os.path.expanduser("~/.local/state/hrl-search/claims"))
    ap.add_argument("--state-dir", default=os.path.expanduser("~/.local/state/hrl-search"), help="rejected machines are remembered here")
    ap.add_argument("--data-center", action="append", default=[], help="data centre ids tried first, in order (then anywhere)")
    ap.add_argument("--attempts", type=int, default=10, help="pods tried until one passes the CUDA and network checks")
    ap.add_argument("--retry-wait", type=int, default=45, help="seconds between a rejected pod and the next")
    a = ap.parse_args(); a.out = os.path.abspath(a.out); os.makedirs(a.out, exist_ok=True)
    if a.programme == "exec-study" and not (a.reservation or a.attach):
        ap.error("--programme exec-study needs --reservation: no pod of the study starts without one")
    a.gpu_type = a.gpu_type or ["NVIDIA GeForce RTX 4090"]
    clone = os.environ.get("PAPER_REPO", os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
    state_f = os.path.join(a.out, "pod.json")
    pub = open(os.path.expanduser("~/.ssh/id_ed25519.pub")).read().strip()
    pod, status, t_dep = None, "launcher-error", time.time()
    started = bool(a.attach)  # an attached job has started; its claim stays
    claimed = False  # only a claim this launch made itself may be released by it
    try:
        if a.attach:
            st = json.load(open(state_f)); pod, t_dep, a.sha = st["pod"], st["t_deploy"], st["commit"]
            a.reservation = a.reservation or st.get("reservation")
            ssh, ip, port = R.wait_ssh(pod); print("attached to", pod["id"], flush=True)
        else:
            subprocess.run(["git", "-C", clone, "fetch", "-q", "origin"], check=True)
            a.sha = subprocess.run(["git", "-C", clone, "rev-parse", a.ref + "^{commit}"], capture_output=True, text=True, check=True).stdout.strip()
            a.tarball = os.path.join(a.out, f"repo-{a.sha[:8]}." + ("bundle" if a.bundle else "tar"))
            if a.bundle:
                make_bundle(clone, a.sha, a.tarball)
            else:
                subprocess.run(["git", "-C", clone, "archive", "-o", a.tarball, a.sha], check=True)
            res = None
            if a.reservation:
                L = load_ledger(clone)  # check_launch: the reservation is open, and merged on origin/v2
                if a.programme == "hrl-search":
                    res = L.check_launch(a.reservation)
                else:
                    res = L.check_launch(a.reservation, programme=L.programmes()[a.programme])
                shipped = subprocess.run(["git", "-C", clone, "show", f"{a.sha}:results/{a.programme}/ledger.jsonl"],
                                         capture_output=True, text=True).stdout
                bad = reservation_problems(res, shipped, a.name, a.gpu_count, a.max_minutes)
                if bad:
                    raise SystemExit("reservation refused: " + "; ".join(bad))
                claim(a.claims_dir, a.reservation, {"run": a.name, "out": a.out, "commit": a.sha, "claimed": iso(time.time())})
                claimed = True
                print(f"reservation {a.reservation} claimed: {res['reserve_usd']} USD, {res['max_minutes']} minutes", flush=True)
            pins = list(a.data_center)  # tried first, in order, then anywhere
            known_bad = bad_machines(a.state_dir)
            n_dep = 0
            for attempt in range(1, a.attempts + 1):  # a pod without CUDA or with a slow network is replaced
                pod = None
                while pins and pod is None:
                    dc = pins.pop(0); pod = deploy(a, pub, dc)
                    if pod is None:
                        print(f"no capacity in data centre {dc}", flush=True)
                if pod is None:
                    pod = deploy(a, pub)
                t_dep = time.time(); n_dep += 1; print("deployed", pod, flush=True)
                json.dump({"pod": pod, "t_deploy": t_dep, "commit": a.sha, "name": a.name, "reservation": a.reservation},
                          open(state_f, "w"))
                why = None
                if res and not price_ok(pod, res):
                    why = f"price {pod['costPerHr']} USD/h is above the reservation's {res['gpus'] * res['usd_per_gpu_hour']:.2f}"
                elif pod.get("machineId") in known_bad:
                    why = f"machine {pod['machineId']} was rejected before ({known_bad[pod['machineId']]['why']})"
                if why is None:
                    try:
                        ssh, ip, port = R.wait_ssh(pod)
                        why = None if R.cuda_ok(ssh) else "CUDA does not initialize"
                    except TimeoutError as e:
                        why = f"no ssh: {e}"
                    if why is None:
                        rate = net_rate(ssh)
                        why = None if rate >= a.min_mbps else f"download rate {rate:.1f} MB/s is below {a.min_mbps}"
                    if why is not None:
                        remember_bad(a.state_dir, pod, why); known_bad = bad_machines(a.state_dir)
                if why is None:
                    print(f"pod accepted: CUDA ok, download {rate:.0f} MB/s", flush=True); break
                print(f"pod {pod['id']} rejected ({why}), attempt {attempt} of {a.attempts}", flush=True)
                R.terminate(pod["id"]); log_spend(a, pod, t_dep, "rejected: " + why); pod = None
                time.sleep(a.retry_wait)
            if pod is None:
                raise RuntimeError(f"no usable pod in {a.attempts} attempts; the command was not run")
            start(a, pod, ssh, ip, port); started = True
        t0, last_sync, fails, silent_since = time.time(), time.time(), 0, None
        while True:
            time.sleep(60)
            if time.time() - t_dep > a.max_minutes * 60:  # whether or not the pod answers
                status = "timeout"; print("max minutes reached: stopping the job", flush=True)
                try:
                    sh(ssh, "pkill -f /root/run.sh; pkill -f /root/cmd.sh; pkill -f run_ || true", timeout=60); time.sleep(10)
                except subprocess.TimeoutExpired:
                    pass
                break
            try:
                r = sh(ssh, "cat /root/job.exit 2>/dev/null || echo running; tail -n 1 /root/job.log 2>/dev/null | cut -c1-200", timeout=60)
                out = r.stdout.strip().splitlines() if r.returncode == 0 else None
            except subprocess.TimeoutExpired:
                out = None
            if out is None:
                fails += 1; silent_since = silent_since or time.time()
                if fails == 3 or fails % 5 == 0:
                    live = [p["id"] for p in R.gql("{ myself { pods { id } } }")["myself"]["pods"]]
                    if pod["id"] not in live:
                        status = "pod-gone"; print("the pod no longer exists", flush=True); break
                    print(f"pod unreachable for {(time.time() - silent_since) / 60:.0f} minutes", flush=True)
                if time.time() - silent_since > a.unreachable_minutes * 60:
                    status = "unreachable"; print("the pod stayed unreachable: terminating it", flush=True); break
                continue
            fails, silent_since = 0, None
            if out and out[0] != "running":
                status = f"exit {out[0]}"; print(f"job finished: {status} after {(time.time() - t0) / 60:.0f} min", flush=True); break
            if time.time() - last_sync > a.sync_minutes * 60:
                ok = fetch(a, ip, port); last_sync = time.time()
                print(f"[{(time.time() - t_dep) / 60:.0f} min] sync {'ok' if ok else 'FAILED'}; {out[-1] if len(out) > 1 else ''}", flush=True)
        if status != "pod-gone":
            print("final sync:", "ok" if fetch(a, ip, port) else "FAILED", flush=True)
    finally:
        # whatever stopped the launch before the command started (no capacity, no usable pod, a failed
        # upload, an interrupt), the reservation is given back; once started, the claim stays for good
        if claimed and not started and release_claim(a.claims_dir, a.reservation):
            print(f"reservation {a.reservation} released: the command never started", flush=True)
        if pod is not None:
            R.terminate(pod["id"]); time.sleep(5)
            left = [p["id"] for p in R.gql("{ myself { pods { id } } }")["myself"]["pods"]]
            print(f"pod {pod['id']} terminated: {pod['id'] not in left}", flush=True)
            log_spend(a, pod, t_dep, status)
    return 0 if status == "exit 0" else 1


def log_spend(a, pod, t_dep, status):
    hours = (time.time() - t_dep) / 3600
    row = {"run": a.name, "pod": pod["id"], "gpus": pod.get("gpus"), "gpu_type": pod.get("gpu_type"), "cloud": pod.get("cloud"),
           "usd_per_hour": pod["costPerHr"], "hours": round(hours, 4), "usd": round(hours * pod["costPerHr"], 3),
           "gpu_hours": round(hours * (pod.get("gpus") or 1), 4), "status": status, "commit": getattr(a, "sha", None),
           "t_deploy": iso(t_dep), "reservation": getattr(a, "reservation", None),
           "machine": pod.get("machineId"), "data_center": pod.get("data_center"), "location": pod.get("location")}
    print("spend", json.dumps(row), flush=True)
    for f in filter(None, [a.ledger, os.path.join(a.out, "spend.jsonl")]):
        open(f, "a").write(json.dumps(row) + "\n")


if __name__ == "__main__":
    sys.exit(main())
