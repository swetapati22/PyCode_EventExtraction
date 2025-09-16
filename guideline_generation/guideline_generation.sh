#!/usr/bin/env bash
# Guideline Generation Orchestrator
# Location: guideline_generation/guideline_generation.sh
# Runs the full pipeline for:
#  - Base guidelines:    P | PN | PS | ALL
#  - INT guidelines:     PN-INT | PS-INT | ALL-INT
#  - Mega one-shot run:  ALL-FULL  (ALL + ALL-INT)

set -euo pipefail

# ------------------------------
# Logging setup
# ------------------------------
LOG_DIR="$(pwd)/logs"
mkdir -p "$LOG_DIR"
LOG_FILE="$LOG_DIR/guideline_generation_$(date +'%Y%m%d_%H%M%S').log"

# Send stdout and stderr to both the log file and the console
exec > >(tee -a "$LOG_FILE") 2>&1

echo "[INFO] Logging to $LOG_FILE"
echo "[INFO] Started at $(date)"

# ------------------------------
# Python binary detection
# ------------------------------
PYTHON_BIN="${PYTHON_BIN:-}"

if [[ -z "$PYTHON_BIN" ]]; then
  if command -v python3 >/dev/null 2>&1; then
    PYTHON_BIN="python3"
  elif command -v python >/dev/null 2>&1; then
    PYTHON_BIN="python"
  else
    echo "No python3 or python found on PATH. Activate your venv or install Python."
    exit 1
  fi
fi

# ------------------------------
# Defaults (can be overridden via flags)
# ------------------------------
DATASET="ace05-en"
MODE=""
PROVIDER="openai"        # openai | azure
LLM="gpt-4o"             # key recognized by the Python scripts
TOP_N=5                  # examples per event in prompts
NEG_TOP_N=5              # negatives to sample for PN/PS
MAX_TOKENS=4096          # decoding limit

# ------------------------------
# Helpers
# ------------------------------
usage() {
  cat <<EOF
Usage:
  bash guideline_generation.sh -d <dataset> --mode <MODE> [--provider openai|azure] [--llm gpt-4o]

Modes (choose one):
  Base:     P | PN | PS | ALL
  INT:      PN-INT | PS-INT | ALL-INT
  Mega:     ALL-FULL   (runs ALL then ALL-INT)

Examples:
  bash guideline_generation.sh -d ace05-en --mode ALL --provider openai
  bash guideline_generation.sh -d ace05-en --mode ALL-INT --provider openai
  bash guideline_generation.sh -d ace05-en --mode ALL-FULL --provider openai
EOF
  exit 1
}

die() { echo "[ERROR] $*" >&2; exit 1; }

need_openai_key() {
  if [[ "$PROVIDER" == "openai" ]]; then
    [[ -n "${OPENAI_API_KEY:-}" ]] || die "OPENAI_API_KEY is not set."
  fi
}

# ------------------------------
# Parse args
# ------------------------------
while [[ $# -gt 0 ]]; do
  case "$1" in
    -d|--dataset) DATASET="$2"; shift 2 ;;
    --mode) MODE="$2"; shift 2 ;;
    --provider) PROVIDER="$2"; shift 2 ;;
    --llm) LLM="$2"; shift 2 ;;
    --top_n) TOP_N="$2"; shift 2 ;;
    --neg_top_n) NEG_TOP_N="$2"; shift 2 ;;
    --max_tokens) MAX_TOKENS="$2"; shift 2 ;;
    -h|--help) usage ;;
    *) echo "[WARN] Unknown arg: $1"; shift ;;
  esac
done

[[ -n "$MODE" ]] || usage

# ------------------------------
# Paths (relative to this file)
# ------------------------------
ROOT_DIR="$(cd "$(dirname "$0")" && pwd)"
GEN_PROMPTS_DIR="$ROOT_DIR/generate_prompts"
PROMPTING_DIR="$ROOT_DIR/prompting"

# ------------------------------
# Steps – Base
# ------------------------------
run_pre_req() {
  echo "[STEP] Pre-req data → Dataset/pre_req_data/$DATASET"
  "$PYTHON_BIN" "$ROOT_DIR/pre_processing/create_guideline_gen_dataset.py" \
    -d "$DATASET" \
    -i "$ROOT_DIR/../data/"
}

run_base_prompts() {
  local MODE_BASE="$1"  # P | PN | PS | ALL
  echo "[STEP] Create base prompts ($MODE_BASE) → Dataset/prompts/$DATASET/<mode>"
  "$PYTHON_BIN" "$GEN_PROMPTS_DIR/create_prompts.py" \
    -d "$DATASET" \
    -m "$MODE_BASE" \
    --top_n "$TOP_N" \
    --neg_top_n "$NEG_TOP_N"
}

run_base_llm() {
  local MODE_BASE="$1"  # P | PN | PS | ALL
  echo "[STEP] Prompt LLM for base guidelines ($MODE_BASE) → Dataset/annotation_guidelines/$DATASET"
  need_openai_key
  "$PYTHON_BIN" "$PROMPTING_DIR/prompt_llms.py" \
    -d "$DATASET" \
    --mode "$MODE_BASE" \
    --provider "$PROVIDER" \
    --llm "$LLM" \
    --max_tokens "$MAX_TOKENS"
}

# ------------------------------
# Steps – INT
# ------------------------------
run_int_prompts() {
  local WHICH="$1"  # PNINT | PSINT | ALL
  echo "[STEP] Create INT prompts ($WHICH) → Dataset/prompts/$DATASET/(PN-INT|PS-INT)"
  "$PYTHON_BIN" "$GEN_PROMPTS_DIR/create_prompts_INT.py" \
    -d "$DATASET" \
    -m "$WHICH"
}

run_int_llm() {
  local WHICH="$1"  # PN-INT | PS-INT | ALL-INT
  echo "[STEP] Prompt LLM for INT guidelines ($WHICH) → Dataset/annotation_guidelines/$DATASET/(guidelinePN-INT|guidelinePS-INT)"
  need_openai_key
  "$PYTHON_BIN" "$PROMPTING_DIR/prompt_llms_INT.py" \
    -d "$DATASET" \
    --mode "$WHICH" \
    --provider "$PROVIDER" \
    --llm "$LLM" \
    --max_tokens "$MAX_TOKENS"
}

# ------------------------------
# Final step – Consolidate guidelines
# ------------------------------
run_consolidation() {
  echo "[STEP] Consolidate per-event JSONs → all_event_annotations_guideline_<variant>.json (per variant)"
  "$PYTHON_BIN" "$ROOT_DIR/post_processing/consolidate_guidelines.py" -d "$DATASET"
}

# ------------------------------
# Router
# ------------------------------
case "$MODE" in
  # Base single modes
  P|PN|PS)
    run_pre_req
    run_base_prompts "$MODE"
    run_base_llm "$MODE"
    run_consolidation
    ;;
  # Base all
  ALL)
    run_pre_req
    run_base_prompts "ALL"
    run_base_llm "ALL"
    run_consolidation
    ;;
  # INT single modes (two-call flow)
  PN-INT)
    # Requires guidelinePN (Step 3 output) to exist
    run_int_prompts "PNINT"
    run_int_llm "PN-INT"
    run_consolidation
    ;;
  PS-INT)
    # Requires guidelinePS (Step 3 output) to exist
    run_int_prompts "PSINT"
    run_int_llm "PS-INT"
    run_consolidation
    ;;
  # INT all (two-call flow)
  ALL-INT)
    run_int_prompts "ALL"
    run_int_llm "ALL-INT"
    run_consolidation
    ;;
  # Mega: do everything in one go
  ALL-FULL)
    run_pre_req
    run_base_prompts "ALL"
    run_base_llm "ALL"
    run_int_prompts "ALL"
    run_int_llm "ALL-INT"
    run_consolidation
    ;;
  *)
    die "Unknown mode: $MODE"
    ;;
esac

echo "[DONE] Mode '$MODE' completed for dataset '$DATASET'."
echo "[INFO] Finished at $(date)"