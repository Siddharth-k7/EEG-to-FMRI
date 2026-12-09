#!/usr/bin/env bash
# Train BrainBridge-XL: first NODDI, then CN-EPFL (clean).
# Each notebook is executed top to bottom and saved IN PLACE, so all outputs (tables, curves,
# pictures) are inside the .ipynb files when it finishes.
#
# Start it so it keeps running after you close the terminal:
#     nohup bash run_brainbridge.sh > runs_brainbridge.log 2>&1 &
# Watch training live:
#     tail -f runs_brainbridge/noddi/train_log.txt
#     tail -f runs_brainbridge/cn-epfl_clean/train_log.txt
# Interrupted? Just start it again: RESUME = True continues from the last finished epoch.

set -e
cd "$(dirname "$0")"
PY="$PWD/.venv/bin/python"

"$PY" -c "import nbconvert, ipykernel" 2>/dev/null || {
    echo "Installing nbconvert + ipykernel into .venv"; "$PY" -m pip install -q nbconvert ipykernel; }

run_nb () {   # $1 = folder, $2 = notebook
    echo "=== $(date '+%F %T')  start $2"
    ( cd "$1" && "$PY" -m jupyter nbconvert --to notebook --execute --inplace \
          --ExecutePreprocessor.timeout=-1 --ExecutePreprocessor.kernel_name=python3 "$2" )
    echo "=== $(date '+%F %T')  done  $2"
}

run_nb .       07_Train_BrainBridge_XL.ipynb
run_nb CN-EPFL 07_CN-EPFL_Train_BrainBridge_XL.ipynb
echo "All done. Results: runs_brainbridge/noddi/results.json and runs_brainbridge/cn-epfl_clean/results.json"
