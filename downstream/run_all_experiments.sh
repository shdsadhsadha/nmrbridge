#!/bin/bash
#
# run_all_experiments.sh
# Downstream 9-task NMRBridge knowledge distillation experiments on QM9_subset.
#
# Usage:
#   bash run_all_experiments.sh [EGNN|SchNet|SphereNet] [DEVICE_ID]
#
# Tasks (9 metrics):
#   Node-level:  sigma_iso (H, C, N, O)
#   Edge-level:  1JHC, 3JHH
#   Graph-level: mu, alpha, gap
# Modes:
#   baseline (no distillation) + NMRBridge distillation (weight_nmr=0.5)
#
set -e

MODEL="${1:-EGNN}"
DEVICE="${2:-0}"

SCRIPT_DIR="$(cd "$(dirname "$0")" && pwd)"
REPO_ROOT="$(cd "${SCRIPT_DIR}/.." && pwd)"

DATAROOT="${REPO_ROOT}/data"
DATASET="QM9_subset"
NMR_FEAT_PATH="${DATAROOT}/QM9_subset/processed/nmr_teacher_feats.npy"
TEACHER_CKPT="${REPO_ROOT}/checkpoints/nmr_proxy_teacher/best_epoch=29_loss=0.0115.pth"
GRAPH_CSV="${DATAROOT}/QM9_subset/processed/graph_targets.csv"
NODE_CSV="${DATAROOT}/QM9_subset/processed/node_targets.csv"
EDGE_CSV="${DATAROOT}/QM9_subset/processed/edge_targets.csv"
OUTPUT_ROOT="${SCRIPT_DIR}/output/${MODEL}"
RESULT_FILE="${SCRIPT_DIR}/all_results_${MODEL}.txt"
TABLE_FILE="${SCRIPT_DIR}/final_table_${MODEL}.txt"

EPOCHS_GRAPH=500
EPOCHS_NODE=500
EPOCHS_EDGE=500
BATCH_SIZE=128
LR=1e-4
WEIGHT_NMR=0.5

cd "${SCRIPT_DIR}"
mkdir -p "${OUTPUT_ROOT}"
echo -e "task\tatom\tmode\tbest_test_mae" > "${RESULT_FILE}"

record_result() {
    local TASK="$1"
    local SIGMA_ATOM="$2"
    local MODE="$3"
    local CKPT_PATH="$4"

    local val
    val=$(python3 -c "
import torch, os
p='${CKPT_PATH}'
if os.path.exists(p):
    c=torch.load(p,map_location='cpu',weights_only=False)
    print(c.get('best_test','NA'))
else:
    print('MISSING')
" 2>/dev/null)

    echo -e "${TASK}\t${SIGMA_ATOM}\t${MODE}\t${val}" >> "${RESULT_FILE}"
    echo "  >> recorded: task=${TASK} atom=${SIGMA_ATOM} mode=${MODE} best_test=${val}"
}

run_exp() {
    local TASK="$1"
    local SIGMA_ATOM="$2"
    local USE_NMR="$3"
    local W_NMR="$4"
    local EPOCHS="$5"
    local OUT_DIR="$6"

    local NMR_FLAG=""
    local MODE="baseline"
    if [ "${USE_NMR}" = "yes" ]; then
        NMR_FLAG="--use_nmr_distill"
        MODE="NMRBridge"
    fi

    echo ""
    echo "============================================"
    echo "  model=${MODEL}  task=${TASK}  atom=${SIGMA_ATOM}  ${MODE}"
    echo "  output: ${OUT_DIR}"
    echo "============================================"

    mkdir -p "${OUT_DIR}"

    local RESUME_FLAG=""
    local LAST_CKPT="${OUT_DIR}/model_last.pth"
    if [ -f "${LAST_CKPT}" ]; then
        echo "  >> Resuming from checkpoint: ${LAST_CKPT}"
        RESUME_FLAG="--resume ${LAST_CKPT}"
    fi

    python train_nmrbridge_3d.py \
        --task "${TASK}" \
        --sigma_eval_atom "${SIGMA_ATOM}" \
        --model_3d "${MODEL}" \
        --dataset "${DATASET}" \
        --dataroot "${DATAROOT}" \
        --nmr_feat_path "${NMR_FEAT_PATH}" \
        --pretrained_pth "${TEACHER_CKPT}" \
        --graph_targets_csv "${GRAPH_CSV}" \
        --node_targets_csv "${NODE_CSV}" \
        --edge_targets_csv "${EDGE_CSV}" \
        --output_model_dir "${OUT_DIR}" \
        ${NMR_FLAG} \
        --weight_nmr "${W_NMR}" \
        --epochs "${EPOCHS}" \
        --batch_size ${BATCH_SIZE} \
        --lr ${LR} \
        --split customized_01 \
        --loss mae \
        --verbose \
        --device "${DEVICE}" \
        ${RESUME_FLAG}

    record_result "${TASK}" "${SIGMA_ATOM}" "${MODE}" "${OUT_DIR}/model_best.pth"
    echo ""
}

# ================================================================
#  Main 9-Task Benchmark (9 tasks x 2 modes = 18 runs)
# ================================================================

for atom in H C N O; do
    run_exp sigma_iso "${atom}" no  0.0           ${EPOCHS_NODE} "${OUTPUT_ROOT}/student_qm9sub_${MODEL}_sigma_iso_${atom}_baseline"
    run_exp sigma_iso "${atom}" yes ${WEIGHT_NMR} ${EPOCHS_NODE} "${OUTPUT_ROOT}/student_qm9sub_${MODEL}_sigma_iso_${atom}_NMRBridge"
done

run_exp 1JHC  all no  0.0           ${EPOCHS_EDGE}  "${OUTPUT_ROOT}/student_qm9sub_${MODEL}_1JHC_baseline"
run_exp 1JHC  all yes ${WEIGHT_NMR} ${EPOCHS_EDGE}  "${OUTPUT_ROOT}/student_qm9sub_${MODEL}_1JHC_NMRBridge"

run_exp 3JHH  all no  0.0           ${EPOCHS_EDGE}  "${OUTPUT_ROOT}/student_qm9sub_${MODEL}_3JHH_baseline"
run_exp 3JHH  all yes ${WEIGHT_NMR} ${EPOCHS_EDGE}  "${OUTPUT_ROOT}/student_qm9sub_${MODEL}_3JHH_NMRBridge"

run_exp mu    all no  0.0           ${EPOCHS_GRAPH} "${OUTPUT_ROOT}/student_qm9sub_${MODEL}_mu_baseline"
run_exp mu    all yes ${WEIGHT_NMR} ${EPOCHS_GRAPH} "${OUTPUT_ROOT}/student_qm9sub_${MODEL}_mu_NMRBridge"

run_exp alpha all no  0.0           ${EPOCHS_GRAPH} "${OUTPUT_ROOT}/student_qm9sub_${MODEL}_alpha_baseline"
run_exp alpha all yes ${WEIGHT_NMR} ${EPOCHS_GRAPH} "${OUTPUT_ROOT}/student_qm9sub_${MODEL}_alpha_NMRBridge"

run_exp gap   all no  0.0           ${EPOCHS_GRAPH} "${OUTPUT_ROOT}/student_qm9sub_${MODEL}_gap_baseline"
run_exp gap   all yes ${WEIGHT_NMR} ${EPOCHS_GRAPH} "${OUTPUT_ROOT}/student_qm9sub_${MODEL}_gap_NMRBridge"

echo ""
echo "============================================================="
echo "  All 9-task experiments finished for ${MODEL}"
echo "  Results: ${RESULT_FILE}"
echo "============================================================="
cat "${RESULT_FILE}"
python collect_results.py | tee "${TABLE_FILE}"
