#!/usr/bin/env bash
T=<operator>
$T/replica.sh 1.0 replica-a9-primary m1-campaign-2026-12-18 || { echo "PRIMARY STOPPED rc=$?"; exit 1; }
$T/replica.sh 0.5 replica-a9-cost0.5 m1-campaign-2026-12-18-cost0.5 || { echo "COST0.5 STOPPED rc=$?"; exit 1; }
$T/replica.sh 2.0 replica-a9-cost2 m1-campaign-2026-12-18-cost2 || { echo "COST2 STOPPED rc=$?"; exit 1; }
echo "ALL THREE REPLICAS DONE"
