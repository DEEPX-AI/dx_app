#!/bin/bash
# ============================================================================
# validate_models.sh (C++/Python) - Registry-driven
# Runs add_model.sh --verify for all models based on model_registry.json
#
# Usage:
#   ./validate_models.sh                        # C++ + Python (all models)
#   ./validate_models.sh --lang cpp             # C++ only
#   ./validate_models.sh --lang py              # Python only
#   ./validate_models.sh image_classification   # Filter by task directory
#   ./validate_models.sh --list                 # Print commands only
#   ./validate_models.sh --list --lang py       # Print Python commands only
#   ./validate_models.sh --no-video             # Image-only (no video input)
#   ./validate_models.sh --skip-verify          # Code generation only (no NPU inference)
# ============================================================================
set -e
set -o pipefail

SCRIPT_DIR="$(cd "$(dirname "$0")" && pwd)"
DX_APP_ROOT="$(cd "$SCRIPT_DIR/.." && pwd)"
CPP_SRC_DIR="$DX_APP_ROOT/src/cpp_example"
PY_SRC_DIR="$DX_APP_ROOT/src/python_example"
REGISTRY="$DX_APP_ROOT/config/model_registry.json"
ASSET_DIR="$DX_APP_ROOT/assets/models"

RED='\033[0;31m'; GREEN='\033[0;32m'; YELLOW='\033[1;33m'
BLUE='\033[0;34m'; CYAN='\033[0;36m'; NC='\033[0m'
SYM_WARN="⚠"

# ============================================================================
# Parse arguments
# ============================================================================
FILTER="all"
LANG_MODE="both"
LIST_ONLY=false
NO_VIDEO=false
SKIP_VERIFY=false
START_FROM=""

while [ $# -gt 0 ]; do
    case "$1" in
        --lang)         LANG_MODE="$2"; shift 2 ;;
        --start-from)   START_FROM="$2"; shift 2 ;;
        --list)         LIST_ONLY=true; shift ;;
        --no-video)     NO_VIDEO=true; shift ;;
        --skip-verify)  SKIP_VERIFY=true; shift ;;
        --help|-h)
            cat << 'HELPEOF'
validate_models.sh (C++/Python) - Registry-driven model validator

Usage:
  ./scripts/validate_models.sh                        # C++ + Python (all models)
  ./scripts/validate_models.sh --lang cpp             # C++ only
  ./scripts/validate_models.sh --lang py              # Python only
  ./scripts/validate_models.sh image_classification   # Filter by task directory
  ./scripts/validate_models.sh --list                 # Print commands only
  ./scripts/validate_models.sh --list --lang py       # Print Python commands only
  ./scripts/validate_models.sh --no-video             # Image-only (no video input)
  ./scripts/validate_models.sh --skip-verify          # Code generation only (no NPU inference)
  ./scripts/validate_models.sh --start-from MODEL     # Resume from a specific model
  -h, --help                                          # Show this help

Task filter: all, or a task directory as config/model_registry.json names it
  (object_detection, image_classification, pose_estimation, ...)
HELPEOF
            exit 0
            ;;
        --*)            echo "Unknown option: $1"; exit 1 ;;
        *)              FILTER="$1"; shift ;;
    esac
done

case "$LANG_MODE" in
    cpp)  LANGS=("cpp") ;;
    py)   LANGS=("py") ;;
    both) LANGS=("cpp" "py") ;;
    *)    echo "Invalid --lang: $LANG_MODE (cpp|py|both)"; exit 1 ;;
esac

# ============================================================================
# Check dependencies
# ============================================================================
if ! command -v python3 &>/dev/null; then
    echo -e "${RED}[DXAPP] [ERROR] python3 not found${NC}"; exit 1
fi
if [ ! -f "$REGISTRY" ]; then
    echo -e "${RED}[DXAPP] [ERROR] Registry not found: $REGISTRY${NC}"; exit 1
fi

TOTAL=0; PASS=0; FAIL=0; SKIP=0
CONFIG_WARN=0
FAILED_MODELS=()
RMAP_FAILED_MODELS=()
CONFIG_WARNINGS=()

# Current language context
CURRENT_LANG=""
CURRENT_SRC_DIR=""

# Log directory
TIMESTAMP=$(date '+%Y%m%d_%H%M%S')
LANG_TAG=$(echo "$LANG_MODE" | tr '[:upper:]' '[:lower:]')
VERIFY_TAG=$( [ "$SKIP_VERIFY" = true ] && echo "_noverify" || echo "" )
LOG_DIR="$DX_APP_ROOT/logs/validate_${LANG_TAG}${VERIFY_TAG}_${TIMESTAMP}"
SUMMARY_LOG="$LOG_DIR/summary.log"
LIVE_LOG="$LOG_DIR/live_progress.log"
if [ "$LIST_ONLY" = false ]; then
    mkdir -p "$LOG_DIR"
    : > "$LIVE_LOG"
fi

log_live() {
    local msg="$1"
    if [ "$LIST_ONLY" = false ] && [ -n "$LIVE_LOG" ]; then
        printf '%b\n' "$msg" >> "$LIVE_LOG"
    fi
}

# ============================================================================
# validate_config - config.json validation
# ============================================================================
KNOWN_CONFIG_KEYS="score_threshold nms_threshold obj_threshold num_classes has_background reg_max top_k per_class_nms num_keypoints stride num_protos strides"

validate_config() {
    local name="$1" category="$2"
    local cpp_config="$CPP_SRC_DIR/$category/$name/config.json"
    local py_config="$PY_SRC_DIR/$category/$name/config.json"
    local issues=()

    local config_path
    if [[ "$CURRENT_LANG" == "cpp" ]]; then
        config_path="$cpp_config"
    else
        config_path="$py_config"
    fi

    if [[ ! -f "$config_path" ]]; then
        issues+=("config.json not found")
    else
        if ! python3 -c "import json; json.load(open('$config_path'))" 2>/dev/null; then
            issues+=("Invalid JSON format")
        else
            local result
            result=$(python3 -c "
import json, sys
known = set('$KNOWN_CONFIG_KEYS'.split())
cfg = json.load(open('$config_path'))
issues = []
for k, v in cfg.items():
    if k not in known:
        issues.append(f'Unknown key: {k}')
    if k in ('score_threshold', 'nms_threshold', 'obj_threshold'):
        if not isinstance(v, (int, float)):
            issues.append(f'{k}: not a number ({type(v).__name__})')
        elif v < 0.0 or v > 1.0:
            issues.append(f'{k}={v} out of range (0.0~1.0)')
    if k == 'num_classes':
        if not isinstance(v, int) or v < 1:
            issues.append(f'{k}={v} invalid (positive int required)')
    if k == 'reg_max':
        if not isinstance(v, int) or v < 1:
            issues.append(f'{k}={v} invalid (positive int required)')
    if k == 'has_background':
        if not isinstance(v, bool):
            issues.append(f'{k}: not bool ({type(v).__name__})')
for i in issues:
    print(i)
" 2>/dev/null)
            if [[ -n "$result" ]]; then
                while IFS= read -r line; do
                    issues+=("$line")
                done <<< "$result"
            fi
        fi
    fi

    # C++ / Python config mismatch check
    if [[ -f "$cpp_config" && -f "$py_config" ]]; then
        local cpp_hash py_hash
        cpp_hash=$(python3 -c "import json; print(json.dumps(json.load(open('$cpp_config')), sort_keys=True))" 2>/dev/null)
        py_hash=$(python3 -c "import json; print(json.dumps(json.load(open('$py_config')), sort_keys=True))" 2>/dev/null)
        if [[ -n "$cpp_hash" && -n "$py_hash" && "$cpp_hash" != "$py_hash" ]]; then
            issues+=("C++/Python config.json mismatch")
        fi
    fi

    if [[ ${#issues[@]} -gt 0 ]]; then
        CONFIG_WARN=$((CONFIG_WARN + 1))
        echo -e "  ${YELLOW}[CONFIG]${NC} $name warnings:"
        log_live "  [CONFIG] $name warnings:"
        for issue in "${issues[@]}"; do
            echo -e "    ${YELLOW}${SYM_WARN}${NC} $issue"
            log_live "    ${SYM_WARN} $issue"
            CONFIG_WARNINGS+=("$name ($CURRENT_LANG): $issue")
        done
    fi
}

# ============================================================================
# run_add_model - validate a single model
# ============================================================================
run_add_model() {
    local name="$1" task="$2" family="$3" pp="$4" model_path="$5"
    # The example directory: <task>/<family>/<variant>
    local category="$task/$family"

    TOTAL=$((TOTAL + 1))

    if [ "$LIST_ONLY" = true ]; then
        if [ "$SKIP_VERIFY" = true ]; then
            echo "./add_model.sh $name $task --lang $CURRENT_LANG --postprocessor $pp --model \"$model_path\""
        else
            echo "./add_model.sh $name $task --lang $CURRENT_LANG --postprocessor $pp --verify ${NO_VIDEO:+--no-video }--model \"$model_path\""
        fi
        return
    fi

    echo ""
    echo -e "${BLUE}━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━${NC}"
    echo -e "${BLUE}  [$CURRENT_LANG][$TOTAL] $name ($task / $pp)${NC}"
    echo -e "${BLUE}━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━${NC}"
    log_live ""
    log_live "[$CURRENT_LANG][$TOTAL] $name ($task / $pp)"

    if [ ! -f "$model_path" ]; then
        echo -e "${YELLOW}[SKIP]${NC} Model file not found: $model_path"
        log_live "[SKIP] Model file not found: $model_path"
        SKIP=$((SKIP + 1))
        return
    fi

    local model_log="$LOG_DIR/${CURRENT_LANG}_${name}.log"
    local model_err_log="$LOG_DIR/${CURRENT_LANG}_${name}.error.log"

    # Reset NPU rmap before each model (only when verify is enabled)
    if [ "$SKIP_VERIFY" = false ] && command -v dxrt-cli &>/dev/null; then
        if [ "$LIST_ONLY" = false ] && [ -n "$LIVE_LOG" ]; then
            dxrt-cli -r 1 2>/dev/null | tee -a "$LIVE_LOG" || true
        else
            dxrt-cli -r 1 2>/dev/null || true
        fi
        sleep 1
    fi

    cd "$CURRENT_SRC_DIR"
    local verify_flags=""
    if [ "$SKIP_VERIFY" = false ]; then
        verify_flags="--verify ${NO_VIDEO:+--no-video}"
    fi

    # add_model.sh exits 3 when the example already exists; with --verify it then
    # verifies the existing package, without it there is nothing to do here.
    local rc=0
    "$SCRIPT_DIR/add_model.sh" "$name" "$task" --lang "$CURRENT_LANG" \
        --postprocessor "$pp" $verify_flags --model "$model_path" 2>&1 \
        | tee "$model_log" || rc=$?
    if [ "$rc" -eq 3 ] && [ "$SKIP_VERIFY" = true ]; then
        echo -e "${YELLOW}[SKIP]${NC} $name ($CURRENT_LANG): example already exists"
        log_live "[SKIP] $name ($CURRENT_LANG): example already exists"
        echo "SKIP" >> "$model_log"
        SKIP=$((SKIP + 1))
        TOTAL=$((TOTAL - 1))
    elif [ "$rc" -eq 0 ]; then
        echo -e "${GREEN}[PASS]${NC} $name ($CURRENT_LANG)"
        log_live "[PASS] $name ($CURRENT_LANG)"
        echo "PASS" >> "$model_log"
        PASS=$((PASS + 1))

        validate_config "$name" "$category"
    else
        echo -e "${RED}[FAIL]${NC} $name ($CURRENT_LANG)"
        log_live "[FAIL] $name ($CURRENT_LANG)"
        # Copy to error log as well
        cp "$model_log" "$model_err_log" 2>/dev/null || true
        echo "FAIL" >> "$model_log"
        FAIL=$((FAIL + 1))
        FAILED_MODELS+=("$name ($CURRENT_LANG)")
        # Detect NPU rmap corruption failure
        if grep -q "failed to write model rmap parameters" "$model_log" 2>/dev/null; then
            RMAP_FAILED_MODELS+=("$name")
            echo -e "  ${YELLOW}[RMAP]${NC} NPU rmap failure detected — model may be unsupported"
            log_live "  [RMAP] NPU rmap failure detected - model may be unsupported"
        fi
        # Extra NPU recovery after crash/fail: segfault leaves shared memory dirty
        if [ "$SKIP_VERIFY" = false ] && command -v dxrt-cli &>/dev/null; then
            echo -e "  ${YELLOW}[NPU]${NC} Extra reset after failure..."
            log_live "  [NPU] Extra reset after failure..."
            if [ "$LIST_ONLY" = false ] && [ -n "$LIVE_LOG" ]; then
                dxrt-cli -r 1 2>/dev/null | tee -a "$LIVE_LOG" || true
            else
                dxrt-cli -r 1 2>/dev/null || true
            fi
            sleep 1
            if [ "$LIST_ONLY" = false ] && [ -n "$LIVE_LOG" ]; then
                dxrt-cli -r 1 2>/dev/null | tee -a "$LIVE_LOG" || true
            else
                dxrt-cli -r 1 2>/dev/null || true
            fi
            sleep 1
        fi
        validate_config "$name" "$category"
        local fail_config="$CURRENT_SRC_DIR/$category/$name/config.json"
        if [[ -f "$fail_config" ]]; then
            echo -e "  ${YELLOW}[DIAG]${NC} config.json:"
            echo -e "    ${YELLOW}$(cat "$fail_config")${NC}"
            log_live "  [DIAG] config.json:"
            log_live "    $(cat "$fail_config")"
        fi
    fi
}

# ============================================================================
# run_from_registry - read model_registry.json and run validation
# ============================================================================
run_from_registry() {
    local filter_task="$1"  # empty string = all tasks

    # Count models for this filter
    local model_count
    model_count=$(python3 -c "
import json
with open('$REGISTRY') as f:
    models = json.load(f)
ft = '$filter_task'
if ft:
    models = [m for m in models if m['task'] == ft]
models = [m for m in models if m.get('supported', True)]
print(len(models))
")
    local filter_label="${filter_task:-all}"
    echo -e "\n${GREEN}═══ Validating $model_count models (filter: $filter_label) ═══${NC}"

    # Read registry and dispatch to run_add_model
    local _skip_until="$START_FROM"
    while IFS=$'\t' read -r MODEL_NAME TASK FAMILY PP DXNN_FILE; do
        # --start-from: skip models until the specified model is reached
        if [ -n "$_skip_until" ]; then
            if [ "$MODEL_NAME" = "$_skip_until" ]; then
                _skip_until=""
            else
                TOTAL=$((TOTAL + 1))
                continue
            fi
        fi
        local model_path="$ASSET_DIR/$DXNN_FILE"
        run_add_model "$MODEL_NAME" "$TASK" "$FAMILY" "$PP" "$model_path"
    done < <(python3 -c "
import json
with open('$REGISTRY') as f:
    models = json.load(f)
ft = '$filter_task'
for m in models:
    if ft and m['task'] != ft:
        continue
    if not m.get('supported', True):
        continue
    print(f\"{m['variant']}\t{m['task']}\t{m['family']}\t{m['postprocessor']}\t{m['dxnn_file']}\")
")
}

# ============================================================================
# Main
# ============================================================================
# The filter is a task directory, as config/model_registry.json names it.
FILTER_TASK=""
if [ -n "$FILTER" ] && [ "$FILTER" != "all" ]; then
    if ! python3 -c "import json, sys; sys.exit(sys.argv[1] not in {m['task'] for m in json.load(open(sys.argv[2]))})" "$FILTER" "$REGISTRY"; then
        echo -e "${RED}Unknown task: $FILTER${NC}" >&2
        echo "Valid: all $(python3 -c "import json, sys; print(' '.join(sorted({m['task'] for m in json.load(open(sys.argv[1]))})))" "$REGISTRY")" >&2
        exit 1
    fi
    FILTER_TASK="$FILTER"
fi

REGISTRY_TOTAL=$(python3 -c "import json; print(len(json.load(open('$REGISTRY'))))")

for CURRENT_LANG in "${LANGS[@]}"; do
    case "$CURRENT_LANG" in
        cpp) CURRENT_SRC_DIR="$CPP_SRC_DIR" ;;
        py)  CURRENT_SRC_DIR="$PY_SRC_DIR" ;;
    esac

    LANG_LABEL=$(echo "$CURRENT_LANG" | tr '[:lower:]' '[:upper:]')

    echo -e "${CYAN}╔══════════════════════════════════════════════════════════╗${NC}"
    echo -e "${CYAN}║  DX App Model Validation ($LANG_LABEL)                          ║${NC}"
    echo -e "${CYAN}║  Registry: ${REGISTRY_TOTAL} models  |  Filter: ${FILTER}              ║${NC}"
    echo -e "${CYAN}║  Asset dir: $(basename $ASSET_DIR)                              ║${NC}"
    echo -e "${CYAN}║  Started: $(date '+%Y-%m-%d %H:%M:%S')                         ║${NC}"
    echo -e "${CYAN}╚══════════════════════════════════════════════════════════╝${NC}"

    run_from_registry "$FILTER_TASK"
done

if [ "$LIST_ONLY" = false ]; then
    echo ""
    echo -e "${CYAN}═══════════════════════════════════════════════════════════${NC}"
    echo -e "${CYAN}  Validation Summary${NC}"
    echo -e "${CYAN}═══════════════════════════════════════════════════════════${NC}"
    echo -e "  Registry: ${REGISTRY_TOTAL} models  |  Filter: ${FILTER}"
    echo -e "  Total: ${TOTAL}  ${GREEN}PASS: ${PASS}${NC}  ${RED}FAIL: ${FAIL}${NC}  ${YELLOW}SKIP: ${SKIP}${NC}  ${YELLOW}CONFIG_WARN: ${CONFIG_WARN}${NC}"
    echo -e "  Finished: $(date '+%Y-%m-%d %H:%M:%S')"
    echo -e "  Log dir: $LOG_DIR"
    echo -e "${CYAN}═══════════════════════════════════════════════════════════${NC}"
    if [ ${#RMAP_FAILED_MODELS[@]} -gt 0 ]; then
        rmap_log="$LOG_DIR/rmap_failed_models.txt"
        echo -e "  ${YELLOW}NPU rmap failed models (${#RMAP_FAILED_MODELS[@]}): $rmap_log${NC}"
        printf '%s\n' "${RMAP_FAILED_MODELS[@]}" > "$rmap_log"
    fi
    if [ ${#FAILED_MODELS[@]} -gt 0 ]; then
        echo -e "  ${RED}Failed models:${NC}"
        for m in "${FAILED_MODELS[@]}"; do
            echo "    - $m"
        done
    fi
    if [ ${#CONFIG_WARNINGS[@]} -gt 0 ]; then
        config_warn_log="$LOG_DIR/config_warnings.log"
        echo -e "  ${YELLOW}Config warnings:${NC}"
        for w in "${CONFIG_WARNINGS[@]}"; do
            echo "    ${SYM_WARN} $w"
        done
        printf '%s\n' "${CONFIG_WARNINGS[@]}" > "$config_warn_log"
        echo -e "  ${YELLOW}Config warnings saved: $config_warn_log${NC}"
    fi

    # Write summary log
    {
        echo "Validation Summary"
        echo "  Date:    $(date '+%Y-%m-%d %H:%M:%S')"
        echo "  Filter:  $FILTER"
        echo "  Lang:    $LANG_MODE"
        echo "  Total:   $TOTAL  PASS: $PASS  FAIL: $FAIL  SKIP: $SKIP  CONFIG_WARN: $CONFIG_WARN"
        if [ ${#RMAP_FAILED_MODELS[@]} -gt 0 ]; then
            echo "  NPU rmap failed models (${#RMAP_FAILED_MODELS[@]}):"
            for m in "${RMAP_FAILED_MODELS[@]}"; do
                echo "    - $m"
            done
        fi
        if [ ${#FAILED_MODELS[@]} -gt 0 ]; then
            echo "  Failed models:"
            for m in "${FAILED_MODELS[@]}"; do
                echo "    - $m"
            done
        fi
        if [ ${#CONFIG_WARNINGS[@]} -gt 0 ]; then
            echo "  Config warnings (${#CONFIG_WARNINGS[@]}):"
            for w in "${CONFIG_WARNINGS[@]}"; do
                echo "    ! $w"
            done
        fi
    } | tee "$SUMMARY_LOG"
    echo "  Summary: $SUMMARY_LOG"
fi
