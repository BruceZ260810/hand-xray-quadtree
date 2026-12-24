#!/usr/bin/env bash
set -euo pipefail
umask 077
cd "$(dirname "$0")/.."
stage=${1:?choose prepare, pilot, preflight, train, latency, report or verify}
: "${RAM_ACCOUNT:?export the authorized allocation base name}"
case "$stage" in
  prepare)  kind=cpu; duration=02:00:00 ;;
  preflight|verify|report) kind=cpu; duration=01:00:00 ;;
  pilot|latency) kind=gpu; duration=00:45:00 ;;
  train) kind=gpu; duration=${RAM_TRAIN_TIME:-03:00:00} ;;
  *) echo 'Unknown stage' >&2; exit 2 ;;
esac
mkdir -p logs
opts=(--account="${RAM_ACCOUNT}_${kind}" --nodes=1 --ntasks=1 --cpus-per-task=2
      --mem=12G --time="$duration" --job-name="ram-$stage" --chdir="$PWD"
      --output="$PWD/logs/%x-%j.out" --error="$PWD/logs/%x-%j.err")
if [[ "$kind" == gpu ]]; then opts+=(--gpus="${RAM_MIG:-h100_1g.10gb}:1"); fi
sbatch "${opts[@]}" "$PWD/ram_nibi/job.sh" "$stage"
