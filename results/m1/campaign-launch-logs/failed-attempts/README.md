Logs of the 14 rerun pods of 2026-12-18 (7 in phase A, 7 in phase B), as left on the launching machine.
`*.launcher.log` is the launcher's output, `*.stdout.log` what came back from the pod (missing if
nothing did), `*.seed<N>.log` the per-seed program logs of the packed pod, which show the `cuInit(0)`
failure, the fallback to the CPU and the ELTRA encoders finishing before the timeout.
The discarded encoders were not inspected before the rerun: the script reran the seeds automatically.
