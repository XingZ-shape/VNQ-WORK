#!/usr/bin/env bash
set -euo pipefail

# Remote default expected by the user. Override PROJECT_DIR if the checkout
# lives somewhere else.
WORK_ROOT="${WORK_ROOT:-/disk_n/c101-2-yjh/work}"
PROJECT_DIR="${PROJECT_DIR:-${WORK_ROOT}/PCJC}"

cd "${PROJECT_DIR}"

export HF_HOME="${HF_HOME:-${WORK_ROOT}/hf_home}"
export TRANSFORMERS_CACHE="${TRANSFORMERS_CACHE:-${HF_HOME}/transformers}"
export TORCH_HOME="${TORCH_HOME:-${WORK_ROOT}/torch_home}"
export CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-0,1}"
export PYTHONUNBUFFERED=1
export PYTHONDONTWRITEBYTECODE=1

OUT_DIR="${OUT_DIR:-outputs/poseidon_ns2d_strong_output}"
mkdir -p "${OUT_DIR}/checkpoints" "${OUT_DIR}/logs"

RUN_STAMP="${RUN_STAMP:-$(date +%Y%m%d_%H%M%S)}"
RUN_LOG="${RUN_LOG:-${OUT_DIR}/logs/navier_stokes2d_poseidon_l_${RUN_STAMP}.full.log}"
touch "${RUN_LOG}"
exec > >(tee -a "${RUN_LOG}") 2>&1
echo "Full run log: ${RUN_LOG}"
echo "Started at: $(date -Is)"
trap 'status=$?; echo "Finished at: $(date -Is) status=${status}"; echo "Full run log: ${RUN_LOG}"; exit ${status}' EXIT

TEACHER_CKPT="${POSEIDON_TEACHER_CHECKPOINT:-${OUT_DIR}/checkpoints/navier_stokes2d_poseidon_l_fp32_converged.pt}"
OUTPUT_JSON="${OUT_DIR}/navier_stokes2d_poseidon_l_strong_output.json"
POSEIDON_METHODS="${POSEIDON_METHODS:-fp32,pde_qat,tc_qat,pcjc_output}"

POSEIDON_GPU_IDS="${POSEIDON_GPU_IDS:-0,1}"
POSEIDON_PARALLEL="${POSEIDON_PARALLEL:-data_parallel}"
POSEIDON_TRAINABLE_SCOPE="${POSEIDON_TRAINABLE_SCOPE:-recovery}"
POSEIDON_TEACHER_TRAINABLE_SCOPE="${POSEIDON_TEACHER_TRAINABLE_SCOPE:-${POSEIDON_TRAINABLE_SCOPE}}"
POSEIDON_TEACHER_PARALLEL="${POSEIDON_TEACHER_PARALLEL:-auto}"

IFS=',' read -r -a _POSEIDON_GPU_ID_ARRAY <<< "${POSEIDON_GPU_IDS}"
POSEIDON_GPU_COUNT=0
for _gpu_id in "${_POSEIDON_GPU_ID_ARRAY[@]}"; do
  if [[ -n "${_gpu_id//[[:space:]]/}" ]]; then
    POSEIDON_GPU_COUNT=$((POSEIDON_GPU_COUNT + 1))
  fi
done

FSDP_TEACHER=0
if [[ "${POSEIDON_TEACHER_PARALLEL}" == "fsdp" ]]; then
  FSDP_TEACHER=1
elif [[ "${POSEIDON_TEACHER_PARALLEL}" == "auto" && "${POSEIDON_TEACHER_TRAINABLE_SCOPE}" == "all" && "${POSEIDON_GPU_COUNT}" -gt 1 ]]; then
  FSDP_TEACHER=1
fi

COMMON_ARGS=(
  --config none
  --device cuda
  --model_backend poseidon_l
  --equation navier_stokes2d
  --checkpoint "${TEACHER_CKPT}"
  --poseidon_model_id "${POSEIDON_MODEL_ID:-camlab-ethz/Poseidon-L}"
  --poseidon_dtype float32
  --require_fp32_teacher
  --poseidon_train_lr "${POSEIDON_TRAIN_LR:-1e-4}"
  --poseidon_batch "${POSEIDON_BATCH:-64}"
  --poseidon_grid_size "${POSEIDON_GRID_SIZE:-128}"
  --poseidon_eval_grid_size "${POSEIDON_EVAL_GRID_SIZE:-64}"
  --poseidon_time_slices "${POSEIDON_TIME_SLICES:-4}"
  --poseidon_quant_scope all
  --pcjc_quantize_first_layer 1
  --pcjc_quantize_last_layer 1
)

if [[ "${FSDP_TEACHER}" -eq 1 ]]; then
  FSDP_ARGS=()
  POSEIDON_FSDP_ACTIVATION_CHECKPOINTING="${POSEIDON_FSDP_ACTIVATION_CHECKPOINTING:-0}"
  POSEIDON_FSDP_MIN_NUM_PARAMS="${POSEIDON_FSDP_MIN_NUM_PARAMS:-1000000}"
  export PYTORCH_CUDA_ALLOC_CONF="${PYTORCH_CUDA_ALLOC_CONF:-max_split_size_mb:128}"
  if [[ "${POSEIDON_FSDP_CPU_OFFLOAD:-0}" == "1" ]]; then
    FSDP_ARGS+=(--poseidon_fsdp_cpu_offload)
  fi
  if [[ "${POSEIDON_FSDP_ACTIVATION_CHECKPOINTING}" == "1" ]]; then
    FSDP_ARGS+=(--poseidon_fsdp_activation_checkpointing)
  fi
  if [[ ! -f "${TEACHER_CKPT}" || "${POSEIDON_FORCE_TEACHER_TRAIN:-0}" == "1" ]]; then
    FORCE_TEACHER_ARGS=()
    if [[ "${POSEIDON_FORCE_TEACHER_TRAIN:-0}" == "1" ]]; then
      FORCE_TEACHER_ARGS+=(--force_train)
    fi
    echo "Training Poseidon FP32 teacher with FSDP: scope=${POSEIDON_TEACHER_TRAINABLE_SCOPE}, ranks=${POSEIDON_GPU_COUNT}"
    "${TORCHRUN_BIN:-torchrun}" --standalone --nproc_per_node="${POSEIDON_GPU_COUNT}" main.py \
      "${COMMON_ARGS[@]}" \
      --methods fp32 \
      --poseidon_teacher_only \
      --poseidon_trainable_scope "${POSEIDON_TEACHER_TRAINABLE_SCOPE}" \
      --poseidon_train_steps "${POSEIDON_TRAIN_STEPS:-20000}" \
      --poseidon_parallel fsdp \
      --poseidon_gpu_ids "${POSEIDON_GPU_IDS}" \
      --poseidon_fsdp_min_num_params "${POSEIDON_FSDP_MIN_NUM_PARAMS}" \
      "${FSDP_ARGS[@]}" \
      "${FORCE_TEACHER_ARGS[@]}" \
      2>&1 | tee "${OUT_DIR}/logs/navier_stokes2d_poseidon_l_fsdp_teacher.log"
  else
    echo "Using existing Poseidon FP32 teacher checkpoint: ${TEACHER_CKPT}"
  fi
fi

python -u -B main.py \
  "${COMMON_ARGS[@]}" \
  --methods "${POSEIDON_METHODS}" \
  --output_json "${OUTPUT_JSON}" \
  --poseidon_trainable_scope "${POSEIDON_TRAINABLE_SCOPE}" \
  --poseidon_qat_quant_scope "${POSEIDON_QAT_QUANT_SCOPE:-recovery}" \
  --poseidon_train_steps "${POSEIDON_TRAIN_STEPS:-20000}" \
  --poseidon_parallel "${POSEIDON_PARALLEL}" \
  --poseidon_gpu_ids "${POSEIDON_GPU_IDS}" \
  --uniform_bits "${UNIFORM_BITS:-4}" \
  --target_avg_bits "${TARGET_AVG_BITS:-4.0}" \
  --bit_choices "${BIT_CHOICES:-2,3,4,6,8}" \
  --pcjc_weight_profile manual \
  --pcjc_allowed_w 0.50 \
  --pcjc_forbidden_w 4.0 \
  --pcjc_perp_w 4.0 \
  --pcjc_boundary_w 1.0 \
  --pcjc_n_points "${PCJC_N_POINTS:-192}" \
  --pcjc_n_boundary "${PCJC_N_BOUNDARY:-96}" \
  --pcjc_hutchinson_samples "${PCJC_HUTCHINSON_SAMPLES:-8}" \
  --pcjc_lowrank_rank "${PCJC_LOWRANK_RANK:-4}" \
  --pcjc_sensitivity_lambda 0.5 \
  --pcjc_direction_lambda 1.0 \
  --pde_qat_weight_bits "${PDE_QAT_WEIGHT_BITS:-4}" \
  --pde_qat_activation_bits "${PDE_QAT_ACTIVATION_BITS:-8}" \
  --pde_qat_steps "${PDE_QAT_STEPS:-500}" \
  --pde_qat_lr "${PDE_QAT_LR:-1e-4}" \
  --tc_weight_bits "${TC_WEIGHT_BITS:-4}" \
  --tc_activation_bits "${TC_ACTIVATION_BITS:-8}" \
  --tc_gradient_bits "${TC_GRADIENT_BITS:-12}" \
  --tc_qat_steps "${TC_QAT_STEPS:-500}" \
  --tc_qat_lr "${TC_QAT_LR:-1e-4}" \
  --calib_steps "${CALIB_STEPS:-500}" \
  --calib_lr "${CALIB_LR:-5e-3}" \
  --timing_batch "${TIMING_BATCH:-256}" \
  --timing_warmup "${TIMING_WARMUP:-0}" \
  --timing_repeats "${TIMING_REPEATS:-1}" \
  2>&1 | tee "${OUT_DIR}/logs/navier_stokes2d_poseidon_l_strong_output.log"
