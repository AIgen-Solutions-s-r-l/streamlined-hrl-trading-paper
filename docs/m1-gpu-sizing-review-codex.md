# M1 GPU sizing review

**Adjust the plan.** I would reserve eight on-demand RTX 4090s for a timed hourly experiment **only after a one-card pilot**. My planning case takes 19 minutes ($2.25 Secure or $0.86 Community). That depends on sharing frozen ELTRA fits and training policies jointly. I would reject a 30-minute commitment for the original 60-fit campaign on current evidence. The distinction matters more than the GPU model.

## Check the original claim first

Take the supplied timings as measured on one 4090, with no independent reproduction. For 4.2 billion training examples and 3 billion PPO steps, perfect packing on eight GPUs takes the following time. Rates are millions per second per GPU, including updates.

| ELTRA | PPO | ELTRA minutes | PPO minutes | Total before overhead |
|---:|---:|---:|---:|---:|
| 1 | 3 | 8.75 | 2.08 | 10.83 |
| 1 | 1 | 8.75 | 6.25 | 15.00 |
| 0.717258 | 0.691465 | 12.20 | 9.04 | 21.24 |
| 0.555862 | 0.5 | 15.74 | 12.50 | 28.24 |
| 0.279963 | 0.2 | 31.25 | 31.25 | 62.50 |

Thus the proposed rates actually leave substantial slack. With five minutes reserved and 85% effective utilization of the remaining time, eight cards provide 10,200 GPU-seconds. At 555,862 examples/s, ELTRA consumes 7,556 of them, requiring **1.13 million PPO steps/s** for the balance. At 279,963 even ELTRA alone misses. The utilization and reserve are assumptions. The supplied 4-thread CPU ELTRA and single-thread recurrent CPU rates imply about 248 and 1,563 hours respectively on one worker. The MLP rate is irrelevant to recurrent training, and the framework change confounds hardware speedups.

## What should count as a run?

The [M1 plan](review/2026-12-17-revision-plan-v2.md) requires paired comparisons, separate ablations, cost reporting and frozen evaluation rules. The [paper](../manuscript/paper.tex) gives decision intervals and theoretical ELTRA counts but no calibrated RL training budget. Its six rules ran on one hourly instrument, five regimes, 11,904 usable observations and only three underlying paths. The four conditions per horizon are rescalings. Neither that sample nor the six-regime toy benchmark establishes convergence or supplies independent test paths.

My sizing experiment assumes the following design choices.

* Use 20 assets on a continuous hourly clock. Eight training years give 1,401,600 asset-hours before warm-up, approximately 1.4M overlapping windows **if each asset is a sample**. A joint portfolio window would give about 70k examples and potentially a different model. Generate independent validation and test paths separately. Resolve the five-state generator versus six-class head before timing.
* Fix the supervised recipe in advance. Fit one frozen ELTRA per final seed, sharing it across matched methods and reusing three of those fits for validation tuning with separate market paths. At 50 epochs this is **700M passes**. Six fits per seed need a reason such as separate folds or a supervised search. End-to-end fine-tuning invalidates this saving. Cache causal features for shared exogenous paths where feasible, with no future labels or simulator state exposed to policies.
* Count five learned arms — two levels, three levels, flat, two levels without ELTRA, two levels without SKB. Removing tactical from three levels gives the first arm if everything else matches. A separate capacity-matched control adds 20% to RL work. Run all six rules in evaluation. Match information, costs and market exposure across arms, document parameters, optimizer work and GPU time, and cap search equally.
* Use 90-day training episodes after warm-up, 2,160 hourly execution decisions, 90 daily SPA decisions and optionally 360 four-hour tactical decisions. Give each arm 5M **portfolio ticks** per fit, about 2,315 episode equivalents, 208k strategic and 1.25M tactical decisions where applicable. A weekly SPA sees only about 30k decisions. This is a learning-curve pilot budget. Check held-out performance and variability at 1M, 2.5M and 5M before freezing it. Carry recurrent state and unfinished rewards across rollouts, accumulate returns at each policy's cadence and train slower policies on sufficiently long sequences across rollouts.
* Ten candidates × three paired validation seeds plus ten paired final seeds gives 40 fits per arm, **200 joint fits or 1 billion ticks**. This retains the proposed 3× tuning ratio. Across all arms there are about 1.08B policy decisions including slower levels. Charge the actual joint update in the tick rate. Separate pretraining or alternating frozen-agent phases add passes. Requiring 5M daily SPA decisions instead costs 120M hourly ticks per hierarchical fit, or 19.4B ticks including flat. Five-minute execution multiplies hourly ticks by 12 at fixed calendar exposure and needs a calibrated intrahour simulator.
* For example, evaluate each final seed on four independently generated conditions at 7, 30 and 90 days, paired across methods. That is 11 × 10 × 4 × 127 × 24 = 1.34M policy/rule ticks plus warm-up. One similar validation sweep per tuning fit adds 1.83M ticks. Budget separately for repeated checkpoints, more tail-risk paths, synchronized latency tests, and paired intervals on net return, drawdown, CVaR, turnover and implementation shortfall. Ten seeds are a cost assumption, with no guarantee of power for a predeclared non-inferiority margin.

## Why the fastest benchmark is misleading

At 128 steps per rollout, 4,096, 16,384 and 65,536 environments per policy give 524k, 2.10M and 8.39M transitions per update cycle. A 5M fit gets roughly 9.5, 2.4 or **0.6 cycles**. Four epochs × four minibatches reuse the same data. The measured 0.691, 2.259 and 5.047M steps/s therefore describe very different learning schedules. Try 128–256 environments per independent policy (305–153 cycles), vectorizing four independent fits per card initially. Separate weights, optimizer states and random keys turn a large shared matrix multiply into smaller batched ones. Measure both speed and learning quality. At 256 environments a rollout contains only five or six consecutive daily decisions per path.

The toy's four assets, 50 features and simple costs are favorable. Twenty assets multiply per-asset random draws and fill work by five, dense covariance work potentially by 25. Spread, impact, participation and partial fills can remain fixed-shape. Book queues, sorting, variable event counts and per-step host calls can dominate. Masking a slow agent may still execute its network on every tick. Group aligned decisions in nested scans and profile actual work. Recomputing 20 ELTRA windows each tick at 250k ticks/s would alone require 5M forward passes/s, about 19.5 TFLOP/s at the paper's count. Even cached FP32 inputs of shape 1.4M × 24 × 50 occupy 6.72 GB if materialized. Stream or gather windows and measure cache construction and transfer.

For a **cached**, fixed-shape simulator I would test 0.1–0.5M joint ticks/s as a low-confidence sensitivity range, using 0.25M for planning. No measured lower bound exists for a book simulator. Treat 1–3M as an optimization goal pending a full update at useful per-seed batch sizes. At 65,536 environments the 128-step FP32 observation buffer alone is 1.56 GiB, and saving both 64-wide LSTM states per step adds 4 GiB per policy before gradients or simulator state.

ELTRA measured 280k, 556k and 717k examples/s at batches 1,024, 4,096 and 16,384. I would budget 0.4–0.6M at 4,096 with resident data (moderate confidence), central 0.5M. The Flax count of 79,689 differs from 80,201 by 2 × 4 × 64 bias terms. At roughly 11.7 MFLOPs per training example, 1M/s needs about 11.7 TFLOP/s, plausible arithmetically but 39% above the best observation. Each layer still chains 24 recurrent steps. Narrow gate operations, activation traffic and kernel launches limit utilization. JIT removes Python dispatch but does not guarantee a fused cuDNN LSTM. A GRU saves a gate but changes capacity. Increasing batch from 4,096 to 16,384 cuts updates per epoch from about 342 to 86. Validate accuracy before taking that speedup.

Published comparisons support the implementation strategy with limited transfer to M1.

* [PureJaxRL](https://github.com/luchris429/purejaxrl) reports vectorizing 2,048 PPO agents in its comparison with PyTorch. This demonstrates independent training parallelism on simple tasks.
* [gymnax](https://github.com/RobertTLange/gymnax#implemented-accelerated-environments-) lists 0.05 seconds per million CartPole steps on A100 with 2k environments. This is an environment benchmark, excluding recurrent PPO optimization.
* [Brax, Fig. 3](https://arxiv.org/pdf/2106.13281#page=7) reports useful Ant locomotion in roughly ten seconds in a compiled PPO comparison. Time to a reward threshold cannot be converted into M1 throughput.
* [NVIDIA's recurrent guide](https://docs.nvidia.com/deeplearning/performance/dl-performance-recurrent/index.html) discusses cuDNN and gives V100 compute-bound guidance of batch above 128 or hidden size above 256 depending on the operation. Neither those thresholds nor GNMT timings predict Flax at width 64. I have no matched cuDNN 4090 measurement.

## Hardware and elapsed time

Use one persistent process per GPU. With four independent fits per PPO batch, keep each batch within one architecture and pass candidate settings as data. Each arm needs eight tuning batches and three final batches, padding the last two fits in each phase. For N cards, rates E and R in millions/s **per card aggregated across lanes**, a conservative synchronized schedule in seconds is

    300 + ceil(10/N) × 70/E
        + (ceil(40/N) + ceil(15/N)) × 20/R

This assumes similar batch times across arms and a work queue that balances them. Replace the wave times with measured slowest-worker times. The 300 s placeholder allows 120 s for compilation, 90 s for startup, data and feature preparation, and 90 s for selection, evaluation, checkpointing and reporting. Assume prebuilt images, automated selection and capacity available immediately. The supplied 10–18 s ELTRA and 9–10 s PPO compiles occur concurrently across processes but add across distinct graphs within each process. Five PPO graphs plus ELTRA could already cost 55–68 s per worker before evaluation graphs. Static candidate values, changing lane counts or restarting per seed can exhaust the allowance.

| 4090s | Minutes at E = 0.5, R = 0.25 | Secure | Community |
|---:|---:|---:|---:|
| 4 | 30.7 | $1.82 | $0.70 |
| 5 | 24.3 | $1.80 | $0.69 |
| 6 | 23.0 | $2.05 | $0.78 |
| 8 | 19.0 | $2.25 | $0.86 |

Costs use supplied hourly rates times elapsed GPU-hours, all workers billed through completion, excluding storage, development and retries. Eight cards for exactly 30 minutes cost $3.56/$1.36. At E = 0.4 and R = 0.1, eight take 34.2 minutes. At E = 0.5 the eight-card break-even R is 140/(1500 − 280) = 0.115M/s. Five cards are the lowest-cost option shown if the pilot supports these rates. Six add modest headroom.

At the supplied Secure/Community prices, the following are idealized sustained speedups needed to tie a 4090 on compute cost before fixed overhead.

| Card | $/GPU-hour | Required speedup |
|---|---:|---:|
| RTX 4090 | 0.89 / 0.34 | 1 / 1 |
| RTX 5090 | 1.39 / 0.69 | 1.56 / 2.03 |
| L40S | 1.09 / 0.79 | 1.22 / 2.32 |
| RTX A6000 | 0.69 / 0.33 | 0.78 / 0.97 |
| A100 SXM | 2.19 / 1.39 | 2.46 / 4.09 |
| H100 PCIe | 2.89 / 1.99 | 3.25 / 5.85 |
| H100 SXM | 4.39 / 2.69 | 4.93 / 7.91 |

Four H100 SXMs cost $8.78/$5.38 for half an hour. They need only 1540/1500 = 1.03× the central 4090 variable-work rate to meet the deadline on this revised schedule, but considerably more to win on cost. A100/H100 memory capacity and bandwidth may pay off if 24 GB forces spills or limits concurrent fits. A 5090 could help bandwidth-bound work too. Peak tensor throughput gives little assurance for short scans with small matrices. Benchmark alternatives if the memory test fails or capacity is scarce.

Prefer an available single eight-card pod for common staging and simultaneous startup. Independent jobs require no gradient synchronization or fast interconnect. Several singles are equally suitable if easier to source at the quoted medium 4090 availability, with more startup skew and less correlated host failure. Use [RunPod on-demand pricing](https://docs.runpod.io/pods/pricing) for a deadline. [Community and Secure](https://docs.runpod.io/pods/overview) describe provider pools, separate from spot interruption risk. Prefer Secure for a timed run if hosts are untested, Community for retryable runs after checking sustained clocks and I/O. No measured failure probabilities justify a specific reliability premium. Save completed fits and random states externally and requeue lost work. A long provisioning delay or eviction can consume the whole margin.

## One 4090 decision test (15 minutes once code exists)

1. **0–2 min** — Start cold with the campaign image. Record startup, device, precision, data loading, feature cache build time per path and first compile separately. Use the actual 20-asset generator, causal features and fills. Check a short deterministic trace against a reference including resets, costs and decision counts.
2. **2–5 min** — Time ELTRA forward, backward and optimizer with real window gathering at 1,024 and 4,096, optionally 16,384. Synchronize outputs with `block_until_ready()`, exclude warm-up from steady rates, log validation loss and peak allocated memory.
3. **5–11 min** — Compile the three-level case first. Run four independent fits × 128 then 256 environments, rollout 128, four epochs × four minibatches. Include slow-level returns, recurrent backpropagation, resets and logging. Compare simulator alone, rollout and full update. Time repeated synchronized blocks and at least one full four-fit batch if feasible. Check distinct weights and RNG streams, finite losses, KL, clipping and actual policy refreshes. Repeat with the intended book or live ELTRA if required.
4. **11–15 min** — Time remaining variants, one validation sweep and checkpoint reload as time permits. Record recompilations, memory high-water mark, median and slow-block rates. Scale setup and evaluation to actual counts. If compilation eats the test window, report incomplete coverage and withhold the deadline estimate.

For eight cards require **measured overhead + 140/E + 140/R ≤ 1,620 s** using conservative sustained rates and allowing three extra minutes for skew. At E = 0.5 with 300 s overhead this requires R ≥ 0.135M/s. Require memory headroom (target below 21 GiB live on 24 GB) and verify that the workload includes all feature generation. For the original campaign use its own 10,200 GPU-second test above. A single-card pilot can reject the timing plan. It cannot certify fleet availability, convergence or statistical adequacy. Freeze the final design only after checking learning curves and comparable budgets.
