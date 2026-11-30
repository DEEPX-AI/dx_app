#!/bin/bash

#########################################################
# Lite test runner for dx_app -- the PR tier.
#
# Runs the scripts, C++ and Python suites through tests/lite/lite_plugin.py,
# inside a time budget: by default exactly the examples run_demo.sh registers
# (what the PR runner's ./build.sh --minimal builds), whatever else bin/ holds;
# with --all-variants, a small fixed set of models (tests/lite/lite_models.py)
# plus the models the change touches. run_tc.sh still runs every model.
#
#   ./run_tc_lite.sh --setup               # make run_tc_lite
#   ./run_tc_lite.sh --setup --coverage    # make run_tc_sonar_lite
#   ./run_tc_lite.sh --dry-run             # show what would run
#########################################################

set -u

RED='\033[0;31m'
GREEN='\033[0;32m'
YELLOW='\033[1;33m'
BLUE='\033[0;34m'
NC='\033[0m'

print_header() {
    echo -e "\n${BLUE}========================================${NC}"
    echo -e "${BLUE}$1${NC}"
    echo -e "${BLUE}========================================${NC}\n"
}
print_success() { echo -e "${GREEN}✓ $1${NC}"; }
print_error()   { echo -e "${RED}✗ $1${NC}"; }
print_warning() { echo -e "${YELLOW}⚠ $1${NC}"; }
print_info()    { echo -e "${BLUE}ℹ $1${NC}"; }

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
TEST_DIR="${SCRIPT_DIR}/tests"
LITE_DIR="${TEST_DIR}/lite"
PYTHON="${PYTHON:-python3}"
LITE_MODELS=("$PYTHON" "${LITE_DIR}/lite_models.py")

SETUP=false
COVERAGE=false
DRY_RUN=false
BASE_REF=""
MAX_CHANGED=10
BUDGET_MIN=""
IMAGE_SET=""
DEMO_ONLY=""
CPP_LOOP=2
SUBPROCESS_CAP=300

usage() {
    cat <<EOF
Usage: $0 [OPTIONS]

PR lite tier: the scripts, C++ and Python suites on the examples run_demo.sh
registers (tests/lite/lite_models.py).

Options:
  --setup              Download the selected models first (setup.sh --models=...)
  --coverage           Collect coverage for SonarQube (coverage.xml, coverage_cpp.xml)
  --base-ref <REF>     Also run the models changed since REF (default: \$LITE_BASE_REF,
                       else origin/\$GITHUB_BASE_REF, else no change scope);
                       with --demo-only, those run_demo.sh registers
  --max-changed <N>    Run at most N changed models (default: 10)
  --budget-min <M>     Time budget in minutes (default: 20, 45 with --coverage;
                       three times that on aarch64)
  --image-set <SET>    Models for the E2E image tests: core|short
                       (default: core, short with --coverage)
  --demo-only          Test exactly the examples run_demo.sh registers, whatever
                       else bin/ holds (the default: the PR runner builds
                       ./build.sh --minimal, one model per task). One that is
                       not built stops the run. --built-only is its old name
  --all-variants       The core / short sets instead (an --all build)
  --dry-run            Print the selection and the commands; run nothing
  -h, --help           Show this help

Logs: logs/run_tc_lite/<timestamp>/ (newest: logs/run_tc_lite/latest)
EOF
}

need_value() {
    if [ $# -lt 2 ] || [ -z "$2" ]; then
        echo "$1 needs a value"
        usage
        exit 1
    fi
}

while [[ $# -gt 0 ]]; do
    case $1 in
        --setup)       SETUP=true; shift ;;
        --demo-only|--built-only) DEMO_ONLY=true; shift ;;
        --all-variants) DEMO_ONLY=false; shift ;;
        --coverage)    COVERAGE=true; shift ;;
        --dry-run)     DRY_RUN=true; shift ;;
        --base-ref)    need_value "$@"; BASE_REF="$2"; shift 2 ;;
        --max-changed) need_value "$@"; MAX_CHANGED="$2"; shift 2 ;;
        --budget-min)  need_value "$@"; BUDGET_MIN="$2"; shift 2 ;;
        --image-set)   need_value "$@"; IMAGE_SET="$2"; shift 2 ;;
        -h|--help)     usage; exit 0 ;;
        *)             echo "Unknown option: $1"; usage; exit 1 ;;
    esac
done

if [ -z "$BUDGET_MIN" ]; then
    if [ "$COVERAGE" = true ]; then BUDGET_MIN=45; else BUDGET_MIN=20; fi
    # An aarch64 runner takes about 3x the x86_64 time (Ubuntu 20.04 arm64,
    # 2026-11-10: scripts 1.9x, cpp 3.8x, python 2.8x); at 20 min the tier
    # skipped 795 tests for time.
    case "$(uname -m)" in
        aarch64|arm64) BUDGET_MIN=$((BUDGET_MIN * 3)) ;;
    esac
fi
if [ -z "$IMAGE_SET" ]; then
    if [ "$COVERAGE" = true ]; then IMAGE_SET=short; else IMAGE_SET=core; fi
fi
if [ -z "$DEMO_ONLY" ]; then
    # The PR runner builds only the demo models (./build.sh --minimal) on
    # every architecture and tests those: one model per task. An --all build
    # runs the same tests, not every executable it made.
    DEMO_ONLY=true
fi
for number in "$BUDGET_MIN" "$MAX_CHANGED"; do
    if ! [[ "$number" =~ ^[0-9]+$ ]]; then
        echo "--budget-min and --max-changed take a whole number, got '${number}'"
        exit 1
    fi
done

LOG_ROOT="${SCRIPT_DIR}/logs/run_tc_lite"
LOG_DIR="${LOG_ROOT}/$(date +%Y%m%d_%H%M%S)"
SELECTION="${LOG_DIR}/selection.json"
mkdir -p "$LOG_DIR"
ln -sfn "$LOG_DIR" "${LOG_ROOT}/latest"

print_header "dx_app Lite Test Runner ($(date '+%Y-%m-%d %H:%M:%S'))"
print_info "Budget ${BUDGET_MIN} min, E2E image set '${IMAGE_SET}', coverage=${COVERAGE}, demo-only=${DEMO_ONLY}"
print_info "Logs: ${LOG_DIR}"

prepare_git_checkout() {
    if ! command -v git >/dev/null 2>&1; then
        print_error "Git is required before model selection or tests; install git first"
        return 1
    fi
    print_info "$(git --version); process uid=$(id -u); checkout owner=$(ls -nd "$SCRIPT_DIR" | awk '{print $3 ":" $4}')"
    local problem="${LOG_DIR}/git-preflight.stderr"
    if ! LC_ALL=C git -C "$SCRIPT_DIR" ls-files --error-unmatch Makefile > /dev/null 2> "$problem"; then
        if ! grep -q 'detected dubious ownership' "$problem"; then
            print_error "Cannot read the Git checkout: ${SCRIPT_DIR}"
            cat "$problem" >&2
            return 1
        fi
        # Ubuntu 20.04's Git 2.25.1 ignores `-c safe.directory=...`.
        # Trust only this checkout, in the current user's global config.
        if ! git config --global --get-all safe.directory 2>/dev/null | grep -Fxq -- "$SCRIPT_DIR"; then
            if ! git config --global --add safe.directory "$SCRIPT_DIR"; then
                print_error "Could not trust Git checkout: ${SCRIPT_DIR} (cannot update global safe.directory)"
                return 1
            fi
        fi
    fi
    if ! LC_ALL=C git -C "$SCRIPT_DIR" ls-files --error-unmatch Makefile > /dev/null 2> "$problem"; then
        print_error "Git checkout is still inaccessible after preflight: ${SCRIPT_DIR}"
        cat "$problem" >&2
        return 1
    fi
    print_success "Git checkout ready: ${SCRIPT_DIR}"
}

if [ "$DRY_RUN" = false ]; then
    prepare_git_checkout || exit 1
else
    print_info "Dry run: Git checkout preflight would run before model selection"
fi

SELECT_ARGS=(select --image-set "$IMAGE_SET" --max-changed "$MAX_CHANGED" --out "$SELECTION")
if [ -n "$BASE_REF" ]; then
    SELECT_ARGS+=(--base-ref "$BASE_REF")
fi
if [ "$DEMO_ONLY" = true ]; then
    SELECT_ARGS+=(--demo-only)
fi
if ! "${LITE_MODELS[@]}" "${SELECT_ARGS[@]}"; then
    print_error "Model selection failed"
    exit 1
fi

if [ "$SETUP" = true ]; then
    if ! MODEL_LIST="$("${LITE_MODELS[@]}" download-list --selection "$SELECTION")"; then
        print_error "Could not list the selected models"
        exit 1
    fi
    # --accept-license: setup.sh asks to acknowledge the model licenses, and a
    # CI run has no one to answer (make run_tc_full passes it too).
    if [ "$DRY_RUN" = true ]; then
        echo "  ./setup.sh --accept-license --models=${MODEL_LIST}"
    else
        print_header "Setup: selected models and sample videos"
        if ! (cd "$SCRIPT_DIR" && ./setup.sh --accept-license "--models=${MODEL_LIST}"); then
            print_error "setup.sh failed"
            exit 1
        fi
    fi
fi
# A missing model makes its tests skip, so the run would pass without them.
if [ "$DRY_RUN" = false ] && ! "${LITE_MODELS[@]}" check --selection "$SELECTION"; then
    exit 1
fi

CPP_ARGS=(--loop "$CPP_LOOP")
PY_ARGS=()
CPP_COVERAGE=false
COV_CPP="NOT REQUESTED"
COV_PY=""
if [ "$COVERAGE" = true ]; then
    if ! command -v gcovr >/dev/null 2>&1; then
        print_error "C++ coverage requires gcovr; install tests/cpp_example/requirements.txt"
        exit 1
    fi
    if [ -n "$(find "${SCRIPT_DIR}"/build* -name '*.gcno' -print -quit 2>/dev/null)" ]; then
        CPP_COVERAGE=true
        CPP_ARGS+=(--coverage)
    else
        print_error "C++ coverage is required but no .gcno files were found. Run ./build.sh --coverage --minimal first."
        exit 1
    fi
    PY_ARGS=(--cov=../../src/python_example "--cov-config=${SCRIPT_DIR}/.coveragerc"
             --cov-report=term-missing:skip-covered --cov-report=html:../../htmlcov)
fi

declare -A STAGE_DIR=(
    [scripts]="${TEST_DIR}/scripts"
    [cpp]="${TEST_DIR}/cpp_example"
    [python]="${TEST_DIR}/python_example"
)
declare -A STAGE_WEIGHT=([scripts]=1 [cpp]=2 [python]=2)
declare -A STAGE_RC=()
STAGES=(scripts cpp python)
REMAINING_WEIGHT=5
START_EPOCH=$(date +%s)
END_EPOCH=$((START_EPOCH + BUDGET_MIN * 60))

# Counts of one finished stage, from its JUnit file and its lite report.
stage_counts() {
    "$PYTHON" - "${LOG_DIR}/$1.junit.xml" "${LOG_DIR}/$1.json" <<'PY'
import json
import sys
import xml.etree.ElementTree as ET
from pathlib import Path

junit, report = (Path(arg) for arg in sys.argv[1:3])
counts = {"passed": 0, "failed": 0, "errors": 0, "skipped": 0}
if junit.is_file():
    for case in ET.parse(junit).getroot().iter("testcase"):
        tags = {child.tag for child in case}
        if "failure" in tags:
            counts["failed"] += 1
        elif "error" in tags:
            counts["errors"] += 1
        elif "skipped" in tags:
            counts["skipped"] += 1
        else:
            counts["passed"] += 1
lite = json.loads(report.read_text(encoding="utf-8")) if report.is_file() else {}
skipped = lite.get("budget_skipped", 0)
line = " ".join(f"{key}={value}" for key, value in counts.items())
line += f" selected={lite.get('selected', '?')} budget_skipped={skipped}"
if lite.get("demo_skipped"):
    line += f" demo_skipped={lite['demo_skipped']}"
if skipped:
    line += " -- WARNING: time budget exceeded"
print(line)
PY
}

# Runs one suite with its share of the remaining budget: the time left, split
# by the weights of the stages still to run, so time one stage leaves unused
# goes to the next.
run_stage() {
    local name=$1
    shift
    local now share deadline started took rc
    now=$(date +%s)
    share=$(( (END_EPOCH - now) * ${STAGE_WEIGHT[$name]} / REMAINING_WEIGHT ))
    if [ "$share" -lt 0 ]; then share=0; fi
    deadline=$((now + share))
    REMAINING_WEIGHT=$((REMAINING_WEIGHT - ${STAGE_WEIGHT[$name]}))
    # Path values go in --opt=VALUE form: pytest picks the rootdir (and so
    # pytest.ini) before the plugin's options exist, and would take a bare
    # path argument for a test path.
    local cmd=("$PYTHON" -m pytest -p lite_plugin
        "--lite-selection=${SELECTION}" "--lite-deadline=${deadline}"
        "--lite-subprocess-cap=${SUBPROCESS_CAP}" "--lite-report=${LOG_DIR}/${name}.json"
        "--junitxml=${LOG_DIR}/${name}.junit.xml" --tb=short "$@")
    if [ "$DRY_RUN" = true ]; then
        echo "  [${name}] (cd ${STAGE_DIR[$name]} && PYTHONPATH=${LITE_DIR} ${cmd[*]})"
        STAGE_RC[$name]=0
        return
    fi
    print_header "Stage ${name} (budget $((share / 60)) min, started $(date '+%H:%M:%S'))"
    started=$(date +%s)
    (cd "${STAGE_DIR[$name]}" && PYTHONPATH="${LITE_DIR}${PYTHONPATH:+:${PYTHONPATH}}" "${cmd[@]}") 2>&1 \
        | tee "${LOG_DIR}/${name}.log"
    rc=${PIPESTATUS[0]}
    STAGE_RC[$name]=$rc
    took=$(( ($(date +%s) - started) / 60 ))
    if [ "$rc" -eq 0 ]; then
        print_success "${name}: PASSED in ${took} min | $(stage_counts "$name")"
    else
        print_error "${name}: FAILED (rc=${rc}) in ${took} min | $(stage_counts "$name")"
    fi
}

if [ "$DRY_RUN" = true ]; then
    print_info "Dry run -- stage commands:"
fi
run_stage scripts
run_stage cpp "${CPP_ARGS[@]}"
if [ "$CPP_COVERAGE" = true ] && [ "$DRY_RUN" = false ]; then
    print_info "Generating C++ coverage report (coverage_cpp.xml)"
    if (cd "$SCRIPT_DIR" && gcovr -r . --sonarqube -o coverage_cpp.xml \
            --gcov-ignore-parse-errors=suspicious_hits.warn \
            -e ".*test.*" -e ".*third_party.*" -e ".*extern.*"); then
        COV_CPP="OK"
    else
        COV_CPP="FAILED"
    fi
fi

if [ "$COVERAGE" = true ]; then
    # The examples run as subprocesses and start coverage themselves through
    # COVERAGE_PROCESS_START; both paths absolute, as in run_tc.sh.
    export COVERAGE_PROCESS_START="${SCRIPT_DIR}/.coveragerc"
    export COVERAGE_FILE="${TEST_DIR}/python_example/.coverage"
fi
run_stage python "${PY_ARGS[@]}"
if [ "$COVERAGE" = true ]; then
    unset COVERAGE_PROCESS_START COVERAGE_FILE
    if [ "$DRY_RUN" = false ]; then
        (cd "${TEST_DIR}/python_example" \
            && "$PYTHON" -m coverage combine --rcfile="${SCRIPT_DIR}/.coveragerc" >/dev/null 2>&1) || true
        if [ -f "${TEST_DIR}/python_example/.coverage" ] \
            && mv "${TEST_DIR}/python_example/.coverage" "${SCRIPT_DIR}/.coverage" \
            && (cd "$SCRIPT_DIR" && "$PYTHON" -m coverage xml -o coverage.xml); then
            COV_PY="OK"
        else
            COV_PY="FAILED"
        fi
    fi
fi

if [ "$DRY_RUN" = true ]; then
    print_info "Dry run: nothing was executed"
    exit 0
fi

FAILED=false
for name in "${STAGES[@]}"; do
    if [ "${STAGE_RC[$name]}" -ne 0 ]; then FAILED=true; fi
done
if [ "$COV_CPP" = "FAILED" ] || [ "$COV_PY" = "FAILED" ]; then FAILED=true; fi

print_summary() {
    print_header "Lite Test Summary ($(date '+%Y-%m-%d %H:%M:%S'), $(( ($(date +%s) - START_EPOCH) / 60 )) of ${BUDGET_MIN} min)"
    for name in "${STAGES[@]}"; do
        if [ "${STAGE_RC[$name]}" -eq 0 ]; then
            print_success "${name}: PASSED | $(stage_counts "$name")"
        else
            print_error "${name}: FAILED (rc=${STAGE_RC[$name]}) | $(stage_counts "$name")"
            grep -E '^(FAILED|ERROR) ' "${LOG_DIR}/${name}.log" | head -30
        fi
    done
    if [ "$COVERAGE" = true ]; then
        echo "  coverage_cpp.xml: ${COV_CPP}"
        echo "  coverage.xml: ${COV_PY}"
    fi
    echo "  logs: ${LOG_DIR}"
    if [ "$FAILED" = true ]; then
        print_error "Lite suite has failures"
    else
        print_success "Lite suite passed"
    fi
}
print_summary | tee "${LOG_DIR}/summary.txt"

if [ "$FAILED" = true ]; then
    exit 1
fi
exit 0
