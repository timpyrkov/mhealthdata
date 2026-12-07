#!/usr/bin/env bash
# Rebuild the example outputs from sample.npz.
# Run from anywhere: bash docs/example/reproduce.sh
set -euo pipefail
cd "$(dirname "$0")"
root="$(cd ../.. && pwd)"
export MPLBACKEND=Agg
export MPLCONFIGDIR="${MPLCONFIGDIR:-/tmp/mplconfig}"
mkdir -p "$MPLCONFIGDIR"

python3 "$root/scripts/find_intervals.py" \
    -i sample.npz -o intervals.csv -t sleep --tol 60 --nmin 90 -l

python3 "$root/scripts/show_my_data.py" \
    -i sample.npz -w 1 -f all -n intervals.csv -o .
mv -f sample_2018-10-22.png weekly_plot.png

python3 "$root/scripts/show_my_data.py" \
    -i sample.npz -d 2018-10-25 -s -n intervals.csv -o .
mv -f sample_2018-10-25.png daily_plot.png

python3 calc_durations.py
