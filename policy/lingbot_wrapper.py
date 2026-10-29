import sys
import numpy as np

# 强制路径优先级，防止幽灵依赖
sys.path.insert(0, "/mnt/public/lwb/test_project/lingbot-vla")
from deploy.websocket_client_policy import WebsocketClientPolicy

def get_model(usr_args):
    port = usr_args.get("port", 8080)
    print(f"🔗 正在通过 WebSocket 连接大脑 (端口: {port})...")
    return WebsocketClientPolicy(host="127.0.0.1", port=port)

def reset_model(model):
    # 兼容 LingBot 底层重置逻辑
    model.reset("aloha-agilex")

def eval(TASK_ENV, model, observation):
    # 强制开启底层录像引擎
    TASK_ENV.eval_video_log = True
    
    # 1. 严格对齐 LingBot 的平铺图像与 Numpy 格式需求
    raw_obs = observation.get('observation', observation)
    cam_high = raw_obs['head_camera']['rgb']
    cam_left = raw_obs['left_camera']['rgb'] if 'left_camera' in raw_obs else raw_obs['wrist_camera']['rgb']
    cam_right = raw_obs['right_camera']['rgb'] if 'right_camera' in raw_obs else raw_obs['wrist_camera']['rgb']
    state = observation.get('qpos', raw_obs.get('qpos', np.zeros(14, dtype=np.float32)))
    
    # 2. 严格使用 RoboTwin 专属方法获取指令
    instruction = TASK_ENV.get_instruction()
    
    payload = {
        "observation.images.cam_high": cam_high,
        "observation.images.cam_left_wrist": cam_left,
        "observation.images.cam_right_wrist": cam_right,
        "observation.state": state,
        "task": instruction
    }
    
    # 3. 推理并解析动作字典
    response = model.infer(payload)
    action_data = response['action'] if isinstance(response, dict) else response
    actions = np.atleast_2d(action_data)
    
    # 4. 严格调用 RoboTwin 的多步执行方法 (兼容 Chunking)
    for act in actions:
        TASK_ENV.take_action(act)
