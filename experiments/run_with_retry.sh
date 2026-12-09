#!/bin/bash
# Run a command up to TRIES times. A try fails if it exits with an error, runs longer than TIME_LIMIT
# (timeout syntax, e.g. 50m), or prints a Python traceback: the output is checked every 5 s and on
# a traceback the whole try (mpiexec and every rank) is killed at once and the next try starts.
# Why: the conda env on this cluster sometimes fails an import (FileNotFoundError on a random numpy /
# matplotlib file). Under mpiexec only that rank dies and the others wait forever inside MPI startup,
# so without this the job would hang until the Slurm time limit.
#   usage: experiments/run_with_retry.sh TIME_LIMIT TRIES command ...
set -uo pipefail
time_limit=$1; tries=$2; shift 2
for try in $(seq 1 "$tries"); do
    log_file=$(mktemp)
    # own process group (setsid), so one kill reaches mpiexec and every rank it started
    setsid timeout "$time_limit" "$@" > "$log_file" 2>&1 &
    run_pid=$!
    tail -n +1 -f --pid=$run_pid "$log_file" &
    tail_pid=$!
    reason=""
    while kill -0 $run_pid 2>/dev/null; do
        if grep -q "Traceback (most recent call last)" "$log_file"; then
            reason="python traceback in the output"
            kill -TERM -- -$run_pid 2>/dev/null
            sleep 20
            kill -KILL -- -$run_pid 2>/dev/null
            break
        fi
        sleep 5
    done
    wait $run_pid
    status=$?
    wait $tail_pid 2>/dev/null
    rm -f "$log_file"
    if [ -z "$reason" ] && [ $status -eq 0 ]; then
        exit 0
    fi
    [ -z "$reason" ] && reason=$([ $status -eq 124 ] && echo "killed after $time_limit" || echo "exit status $status")
    echo "run_with_retry: try $try of $tries failed ($reason): $*" >&2
done
echo "run_with_retry: giving up after $tries tries" >&2
exit 1
