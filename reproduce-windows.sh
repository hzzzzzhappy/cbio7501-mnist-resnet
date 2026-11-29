#!/usr/bin/env bash
# In Git Bash, run: bash reproduce-windows.sh
set -euo pipefail

usage() {
    echo "Usage: bash reproduce-windows.sh [--smoke]"
    echo "Default: train a ResNet on MNIST and evaluate all 10,000 test images."
    echo "--smoke: check the environment and model on tiny synthetic inputs."
}

case "${1:-}" in
    "") mode=full ;;
    --smoke) mode=smoke ;;
    --help|-h) usage; exit 0 ;;
    *) usage >&2; exit 2 ;;
esac
if (( $# > 1 )); then usage >&2; exit 2; fi

if ! command -v pixi >/dev/null; then
    echo "Install Pixi in PowerShell: winget install --id prefix-dev.pixi -e" >&2
    echo "Then reopen Git Bash and rerun this script." >&2
    exit 1
fi

script_dir=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)
repo_url=https://github.com/hzzzzzhappy/cbio7501-mnist-resnet.git
if [[ -f "$script_dir/pixi.lock" && -f "$script_dir/run_experiment.py" && -f "$script_dir/fetch_data.py" ]]; then
    cd -- "$script_dir"
else
    # Also support a reviewer who downloads just this shell script.
    project_dir="$PWD/cbio7501-mnist-resnet"
    if [[ ! -e "$project_dir" ]]; then
        git clone --depth 1 "$repo_url" "$project_dir"
    elif [[ "$(git -C "$project_dir" remote get-url origin 2>/dev/null || true)" != "$repo_url" ]]; then
        echo "The destination already exists: $project_dir. Run from a different folder." >&2
        exit 1
    fi
    cd -- "$project_dir"
fi

if [[ "$mode" == smoke ]]; then
    echo "Running the synthetic smoke test."
    pixi run --locked smoke
    exit 0
fi

echo "Running the full MNIST experiment from the locked Pixi environment."
pixi run --locked reproduce
pixi run --locked python - <<'PY'
import json
from pathlib import Path

path = Path("results/metrics.json")
metrics = json.loads(path.read_text(encoding="utf-8"))
matrix = metrics["confusion_matrix_true_rows_predicted_columns"]
total = sum(sum(row) for row in matrix)
if metrics["data"] != "MNIST" or len(matrix) != 10 or any(len(row) != 10 for row in matrix) or total != 10000:
    raise SystemExit("Expected a 10 by 10 confusion matrix for all 10,000 MNIST test images.")
correct = sum(matrix[digit][digit] for digit in range(10))
if abs(correct / total - metrics["test_accuracy"]) > 1e-9:
    raise SystemExit("The confusion matrix and reported accuracy disagree.")
print(f"Test accuracy: {correct:,}/{total:,} ({correct/total:.2%})")
for error in metrics["most_frequent_errors"][:1]:
    print(f"Most frequent error: {error['true_digit']} predicted as {error['predicted_digit']} ({error['count']} images)")
print(f"Full results: {path.resolve()}")
PY
