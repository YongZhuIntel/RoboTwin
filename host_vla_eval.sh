#!/usr/bin/env bash
set -euo pipefail

ROBOTWIN_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "${ROBOTWIN_ROOT}"
CONDA_ENV="${ROBOTWIN_CONDA_ENV:-robotwin_test}"
LINGBOT_VLA_ROOT="${LINGBOT_VLA_ROOT:-/llm/zhuyong/vla/lingbot-vla}"

unset PYTHONHOME
export PYTHONPATH="${ROBOTWIN_ROOT}:${LINGBOT_VLA_ROOT}"
export VK_ICD_FILENAMES="${VK_ICD_FILENAMES:-/usr/share/vulkan/icd.d/intel_icd.json}"
export MESA_VK_DEVICE_SELECT="${MESA_VK_DEVICE_SELECT:-8086:e210}"
export MESA_VK_DEVICE_SELECT_FORCE_DEFAULT_DEVICE="${MESA_VK_DEVICE_SELECT_FORCE_DEFAULT_DEVICE:-1}"
export VK_ADD_LAYER_PATH="${VK_ADD_LAYER_PATH:-/llm/zhuyong/RoboTwin/vk_layer_no_device_clock}"
export VK_INSTANCE_LAYERS="${VK_INSTANCE_LAYERS:-VK_LAYER_robotwin_no_device_clock}"
export ROBOTWIN_CAMERA_SHADER="${ROBOTWIN_CAMERA_SHADER:-default}"
export ROBOTWIN_CAMERA_NEAR="${ROBOTWIN_CAMERA_NEAR:-0.1}"
export ROBOTWIN_EXPERT_CHECK="${ROBOTWIN_EXPERT_CHECK:-0}"

exec conda run --no-capture-output -n "${CONDA_ENV}" \
    python "${ROBOTWIN_ROOT}/script/eval_policy.py" \
    --config "${ROBOTWIN_ROOT}/policy/Your_Policy/deploy_policy.yml" \
    --overrides policy_name policy.host_wrapper task_name click_bell \
    task_config demo_clean ckpt_setting default seed 0 \
    host "${HOST_SERVER_HOST:-127.0.0.1}" port "${HOST_ROBOTWIN_PORT:-8080}" \
    eval_video_log True "$@"
