#!/usr/bin/env bash
# Strict process-verified evaluation: gold dependency graphs, per-instance scoring, and pass@k.
#
#   bash hpc/score_graphs.sh <generations_dir> <output_dir>
# The generations directory holds one *.jsonl file per run (the files written by eval/evaluate.py).
set -euo pipefail
generations_dir="$1"
output_dir="$2"
test_dir="${output_dir}/test_set"

mkdir -p "${test_dir}" "${output_dir}/generations"
# The scorer reads files named *_generations.jsonl.
for file in "${generations_dir}"/*.jsonl; do
    ln -sf "$(realpath "${file}")" "${output_dir}/generations/$(basename "${file}" .jsonl)_generations.jsonl"
done
ln -sf "$(realpath test_set_final.jsonl)" "${test_dir}/test_set_final.jsonl"
python scripts/build_gold_dependency_graphs.py "${test_dir}" "${output_dir}/gold"
python scripts/score_dependency_graphs.py "${output_dir}/gold" "${output_dir}/generations" \
    --results-dir "${output_dir}/graph_results" --workers "${SLURM_CPUS_PER_TASK:-4}"
python scripts/aggregate_graph_pass_results.py "${output_dir}/graph_results"
