#!/usr/bin/env bash
#
# kaggle_run.sh — one-shot pipeline run for a GPU box (Kaggle / Colab).
#
# Runs stages 01-05 and then 07, in order, on GPU 0. Stages whose outputs already
# exist are skipped, so a session that died halfway resumes instead of redoing
# 01/02 (the slow parts: dataset download and answer generation). Every stage
# logs to results/logs/<stage>.log and the script fails fast on the first
# non-zero exit. It refuses to start without a GPU: 02 and 03 on CPU are slow
# enough to be pointless, and 07 would silently recompute answer stats on CPU.
#
# Finally zips the outputs (results/, models/, data/*_labeled.jsonl) with
# `python -m zipfile -c`, so there is no dependency on the zip(1) CLI.
# Note on that command: it keeps the relative path of a *directory* argument
# (results/paper_metrics.json, models/probe.joblib) but stores a bare *file*
# argument under its basename only — `data/train_labeled.jsonl` would land at the
# zip root as train_labeled.jsonl. So the archive is built from the three
# directories, which is what makes the extracted tree usable as-is. That also
# picks up data/*.jsonl (the raw splits) alongside data/*_labeled.jsonl; data/ is
# gitignored and small next to the activations, so this is deliberate.
#
# Extra arguments are forwarded to stage 07 (e.g. bash kaggle_run.sh --n_bootstrap 2000).
#
# Usage:
#   bash kaggle_run.sh                  # full run
#   bash kaggle_run.sh --skip_seed_study
#   python -m pip install -r requirements.txt   # first, if deps are missing
set -euo pipefail

export CUDA_VISIBLE_DEVICES=0  # every stage sees exactly one GPU

cd "$(dirname "$0")"
REPO_ROOT="$(pwd)"
LOG_DIR="${REPO_ROOT}/results/logs"
ZIP_NAME="${REPO_ROOT}/kwdk_results.zip"
mkdir -p "${LOG_DIR}"

PYTHON="${PYTHON:-python}"

say() { printf '\n=== %s ===\n' "$*"; }

# Run one stage, tee-ing its output to results/logs/<name>.log.
run_stage() {
  local name="$1"; shift
  local log="${LOG_DIR}/${name}.log"
  say "${name}: $*"
  # tee so the log survives a crash while the console still streams progress
  "$@" 2>&1 | tee "${log}"
  local status="${PIPESTATUS[0]}"
  if [ "${status}" -ne 0 ]; then
    printf '\nFAILED: %s exited %s. See %s\n' "${name}" "${status}" "${log}" >&2
    exit "${status}"
  fi
}

# Skip a stage when its output already exists, so reruns are cheap.
skip_if_present() {
  local label="$1"; shift
  for path in "$@"; do
    if [ -e "${path}" ]; then
      say "${label}: SKIPPED (found ${path})"
      return 0
    fi
  done
  return 1
}

say "Know-When-You-Don't-Know — GPU pipeline"
echo "repo:  ${REPO_ROOT}"
echo "logs:  ${LOG_DIR}"
echo "python: ${PYTHON} ($(${PYTHON} --version 2>&1))"

# ── Gate: a GPU must be visible ───────────────────────────────────────────────
say "GPU check (CUDA_VISIBLE_DEVICES=${CUDA_VISIBLE_DEVICES})"
if ! "${PYTHON}" - <<'PY'
import sys
import torch

if not torch.cuda.is_available():
    print("torch.cuda.is_available() is False", file=sys.stderr)
    sys.exit(1)
print(f"torch {torch.__version__}, device 0 = {torch.cuda.get_device_name(0)}")
PY
then
  echo "ERROR: no CUDA device visible. Run this on the GPU box (Kaggle/Colab) with" >&2
  echo "       the GPU accelerator enabled; stages 02/03/07 need it." >&2
  exit 1
fi

# ── Stages 01-05 ──────────────────────────────────────────────────────────────
# 01 builds all four splits; ood.jsonl is written last, so it gates the stage.
if skip_if_present "01_build_data" data/ood.jsonl; then :; else
  run_stage "01_build_data" "${PYTHON}" 01_build_data.py \
    --n_train=3000 --n_val=500 --n_test=1000 --n_ood=1000
fi

if skip_if_present "02_generate_and_label" data/ood_labeled.jsonl; then :; else
  run_stage "02_generate_and_label" "${PYTHON}" 02_generate_and_label.py
fi

if skip_if_present "03_extract_activations" acts/ood.npy; then :; else
  run_stage "03_extract_activations" "${PYTHON}" 03_extract_activations.py
fi

if skip_if_present "04_train_probe" models/probe.joblib; then :; else
  run_stage "04_train_probe" "${PYTHON}" 04_train_probe.py
fi

# 05 always runs: it re-derives the val threshold and refreshes probe_meta.json.
run_stage "05_evaluate" "${PYTHON}" 05_evaluate.py

# ── Stage 07: paper experiments ───────────────────────────────────────────────
# The answer-stats forward pass is cached in acts/, so reruns are fast.
run_stage "07_paper_experiments" "${PYTHON}" 07_paper_experiments.py "$@"

# ── Package the outputs ───────────────────────────────────────────────────────
say "Packaging"
rm -f "${ZIP_NAME}"
# `-c` refuses to overwrite, hence the rm above; python -m zipfile, not zip(1).
"${PYTHON}" -m zipfile -c "${ZIP_NAME}" \
  results models data

# The paper's artifacts must be in there, not just the directories.
"${PYTHON}" - "${ZIP_NAME}" <<'PY'
import sys
import zipfile

required = ["results/paper_metrics.json", "results/metrics.json",
            "models/probe.joblib", "models/probe_meta.json",
            "data/test_labeled.jsonl", "data/ood_labeled.jsonl"]
with zipfile.ZipFile(sys.argv[1]) as zf:
    names = set(zf.namelist())
missing = [n for n in required if n not in names]
if missing:
    sys.exit(f"ERROR: zip is missing {missing}")
print(f"zip verified: {len(names)} entries, all required artifacts present")
PY

say "DONE"
echo "  zip:  ${ZIP_NAME}"
echo "      $(du -h "${ZIP_NAME}" | cut -f1)"
echo "  logs: ${LOG_DIR}"
for f in "${LOG_DIR}"/*.log; do
  [ -e "${f}" ] && echo "      $(basename "${f}")"
done
