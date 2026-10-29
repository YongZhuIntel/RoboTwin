export PYTHONPATH=""
export PYTHONHOME=""
export PYTHONPATH=/llm/zhuyong/RoboTwin:/llm/zhuyong/vla/lingbot-vla

# SAPIEN 在 Intel B60 上渲染需要的设置
# 只用 Intel Vulkan 驱动，且只暴露 PCI 总线 36 的那张卡（SAPIEN 3.0.0b1 解析不了总线号 cc）
export VK_ICD_FILENAMES=/usr/share/vulkan/icd.d/intel_icd.json
export MESA_VK_DEVICE_SELECT=8086:e210
export MESA_VK_DEVICE_SELECT_FORCE_DEFAULT_DEVICE=1
# 去掉 SAPIEN 多余的 shaderDeviceClock 请求，B60 的 Mesa 驱动不支持
export VK_ADD_LAYER_PATH=/llm/zhuyong/RoboTwin/vk_layer_no_device_clock
export VK_INSTANCE_LAYERS=VK_LAYER_robotwin_no_device_clock
# 光追管线会让 Mesa 驱动崩溃，改用光栅化渲染
export ROBOTWIN_CAMERA_SHADER=default

# cuRobo 依赖 CUDA，没有它就无法跑专家演示来校验种子是否可解，跳过校验
export ROBOTWIN_EXPERT_CHECK=0

# 额外参数会追加到 --overrides，例如只跑 1 个回合: bash linbot_vla_eval.sh test_num 1
python script/eval_policy.py \
  --config policy/Your_Policy/deploy_policy.yml \
  --overrides policy_name policy.lingbot_wrapper task_name click_bell task_config demo_clean ckpt_setting default seed 0 port 8080 eval_video_log True "$@"
