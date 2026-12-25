"""`freeze.json` of the execution study: schema, writer and reader (docs/exec-study-protocol.md, sections 4.4
and 12; the schema is described in docs/exec-study-plan.md, section 8).

`constants()` holds every constant, level, margin, divisor and cut of the protocol, and the order of the jobs.
`build` adds what is known only at the freeze: the start that applies (Section 4.3), the budget plan with the
cuts already made, the digests of the protocol and of the code. `load` refuses a file whose constants are not
those of this module, so the file and the code cannot disagree. If the author changes a default of Section 13
before the freeze, the protocol and this module change in the same pull request. Users read the loaded file,
never this module's values.
"""
from __future__ import annotations

import hashlib
import json
import math
from pathlib import Path

from . import exec_streams as XS
from . import ledger as LG

SCHEMA = 1
STARTS = ("common", "match")  # Section 4.3: the common moderate start, or the search's match (A3)
ENVS = ("positive", "negative", "default")
MRE = 3.73
LAMBDA = 0.95  # per slice and per hour: the ends of the horizon grid
T_SHORT, T_LONG = -1 / (12 * math.log(LAMBDA)), -1 / math.log(LAMBDA)
FIELDS = ("status", "start", "plan", "protocol_sha256", "code_sha256")  # what `build` adds


def _job(env, arms, fits):
    return dict(env=env, arms=list(arms), fits=fits)


def constants() -> dict:
    """The protocol's constants, as JSON types."""
    hf, n, k = ["H", "F"], len(XS.CONFIRM_SEEDS), len(XS.ATTRIBUTION_SEEDS)
    base = ["passive_first", "twap", "immediate"]
    d = dict(
        schema=SCHEMA,
        root=XS.ROOT,  # written down only: no key is derived here
        streams=XS.STREAMS,
        seeds=dict(tune=XS.TUNE_SEEDS, confirmation=XS.CONFIRM_SEEDS, attribution=XS.ATTRIBUTION_SEEDS,
                   smoke_from=XS.SMOKE_SEED_LO),
        environments=dict(
            order=ENVS, period_h=16, expensive_h=8, signal_noise_sd=2.0, max_gross=100.0,
            positive=dict(kappa_bp=80.0, signal="own_cycle"),
            negative=dict(kappa_bp=80.0, signal="independent_cycle"),
            default=dict(kappa_bp=0.0, signal="zero")),
        arms=dict(
            order=XS.ARMS, primary=hf, attribution=XS.ATTRIBUTION_ARMS,
            parameters={"H": 142574, "F": 141531, "H-fixed": 107689, "F-belief": 141608, "H-free": 142574},
            parameter_tolerance=0.05),
        # the reference rules evaluated on every confirmation set; constants in tools/exec_sizing.json, where
        # `belief` is the hand-written two-level rule, `last` the memoryless one, `state` perfect knowledge
        references=dict(positive=[*base, "belief", "last", "state"], negative=[*base, "belief", "last"],
                        default=base),
        fit=dict(updates=465, episodes_per_update=128, episode_h=168, simulated_h=9_999_360, epochs=4, minibatches=4,
                 gamma_per_hour=0.9995, normaliser_episodes=64),
        evaluation=dict(validation_episodes=256, confirm_episodes=256, checkpoint="final", policy="deterministic"),
        tuning=dict(
            learning_rates=[1e-4, 3e-4, 1e-3],
            horizons_h={"1.6": T_SHORT, "5.6": math.sqrt(T_SHORT * T_LONG), "19.5": T_LONG},
            upper_horizon_h=T_LONG,  # H and H-free; H-fixed tunes its only level
            tuned=dict(positive=["H", "F", "H-fixed", "F-belief"], default=hf),
            takes_point_of={"H-free": "H"}, negative_takes_points_of="positive",
            ties=["smaller learning rate", "shorter horizon"], futility_share=0.25),
        analysis=dict(
            alpha=0.05, min_relevant_effect_bp=MRE, interval_level=0.95,
            assay=dict(share=0.5, rule="belief", against="passive_first", divisors=[2, 1]),
            nulls=dict(
                positive_superiority=dict(env="positive", kind="superiority"),
                positive_equivalence=dict(env="positive", kind="equivalence", margin_bp=MRE),
                negative_equivalence=dict(env="negative", kind="equivalence", margin_bp=MRE / 2),
                default_superiority=dict(env="default", kind="superiority"),
                default_equivalence=dict(env="default", kind="equivalence", margin_bp=MRE),
                contrast=dict(env="positive", minus="negative", kind="superiority")),
            divisors=dict(with_default=[4, 4, 4, 3, 2, 1], without_default=[3, 3, 2, 1]),
            max_diverged_seeds=2, diverged_seed_gets="immediate"),
        budget=dict(
            cap_usd=150.0, reservation_factor=1.25, max_reservation_usd=25.0, forecast_factor=1.10,
            gpus_per_pod=3, planning_usd_per_fit=0.450, planning_gpu_h_per_fit=0.506,
            order=["E0", "E1a", "futility_check", "E2", "E1b", "opening", "C1", "C2", "C3", "C4"],
            jobs=dict(E0=dict(usd=4.0), E1a=_job("positive", hf, 36), E2=_job("default", hf, 36),
                      E1b=_job("positive", ["H-fixed", "F-belief"], 36),
                      C1=_job("positive", hf, 2 * n), C2=_job("negative", hf, 2 * n), C3=_job("default", hf, 2 * n),
                      C4=_job("positive", XS.ATTRIBUTION_ARMS, 3 * k)),
            checks=["after E0", "after E2", "before opening"],
            cuts=[["C4", "E1b"], ["C3", "E2"]],  # in this order, what is not spent yet
            never_cut=["C1", "C2"]))
    return json.loads(json.dumps(d))


def sha256(path: Path | str) -> str:
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def build(start: dict, plan: dict, *, status: str = "draft") -> dict:
    """The content of `freeze.json` for the protocol and the code as they are now. `start`: {applies, records:
    {repository path: sha256}}, from step 4's `start_that_applies`. `plan`: {sha256 (of the budget plan),
    usd_per_fit (measured by E0), cuts_made (["C4"], ["C4", "C3"] or [])}."""
    fr = dict(constants(), status=status, start=start, plan=plan, protocol_sha256=sha256(LG.REPO / XS.PROTOCOL),
              code_sha256=XS.code_digest())
    check(fr)
    return json.loads(json.dumps(fr))


def _is_sha(x) -> bool:
    return isinstance(x, str) and len(x) == 64 and set(x) <= set("0123456789abcdef")


def check(fr: dict) -> None:
    """Refuse a freeze that is not `constants()` plus well-formed `FIELDS`."""
    want = constants()
    if not isinstance(fr, dict) or set(fr) != set(want) | set(FIELDS):
        raise ValueError(f"freeze: missing or unknown keys {sorted(set(fr) ^ (set(want) | set(FIELDS)))}")
    bad = [k for k in want if json.dumps(fr[k], sort_keys=True) != json.dumps(want[k], sort_keys=True)]
    if bad:
        raise ValueError(f"freeze: {bad} differ from the protocol's constants (xl/exec_freeze.py)")
    if fr["status"] not in ("draft", "frozen"):
        raise ValueError(f"freeze: status {fr['status']!r}")
    s, p = fr["start"], fr["plan"]
    if not isinstance(s, dict) or set(s) != {"applies", "records"} or s["applies"] not in STARTS \
            or not isinstance(s["records"], dict) or not s["records"] or not all(map(_is_sha, s["records"].values())):
        raise ValueError(f"freeze: start must be {{applies: one of {STARTS}, records: {{path: sha256}}}}: {s!r}")
    cuts = [c[0] for c in want["budget"]["cuts"]]
    if not isinstance(p, dict) or set(p) != {"sha256", "usd_per_fit", "cuts_made"} or not _is_sha(p["sha256"]) \
            or type(p["usd_per_fit"]) not in (int, float) or not 0 < p["usd_per_fit"] < math.inf \
            or p["cuts_made"] not in [cuts[:i] for i in range(len(cuts) + 1)]:
        raise ValueError(f"freeze: plan must hold sha256, usd_per_fit and cuts_made, a start of {cuts}: {p!r}")
    if not (_is_sha(fr["protocol_sha256"]) and _is_sha(fr["code_sha256"])):
        raise ValueError("freeze: protocol_sha256 and code_sha256 must be SHA-256 digests")


def changed(fr: dict) -> list[str]:
    """Which of the protocol and the code are not the freeze's any more."""
    now = dict(protocol_sha256=sha256(LG.REPO / XS.PROTOCOL), code_sha256=XS.code_digest())
    return [k for k, v in now.items() if fr[k] != v]


def load(path: Path | str, *, test: bool = False, allow_changed: bool = False) -> dict:
    """A checked freeze. A draft is accepted with `test=True` only (tests, rehearsals under the test root).
    `allow_changed`: for the analysis alone, which must stay runnable after the fits and reports `changed`."""
    fr = json.loads(Path(path).read_text())
    check(fr)
    if fr["status"] != "frozen" and not test:
        raise PermissionError(f"{path} is a draft: only tests and rehearsals may use it")
    if not allow_changed and (c := changed(fr)):
        raise PermissionError(f"{path}: changed since the freeze: {c}")
    return fr
