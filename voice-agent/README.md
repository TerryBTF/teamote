# voice_agent: 语音 → Claude → camera / VLA policy

```
 语音输入 ──► ElevenLabs STT ──text──► Claude (Agent SDK = Claude Code 当库用)
 语音输出 ◄── ElevenLabs TTS ◄─text──┘     │  进程内 MCP 工具
                                          ├─ camera_capture()            → image + frame_id + size
                                          └─ vla_execute(instruction,x,y,frame_id) → {success, message}
```

一个 Python 进程跑完全部流程。工具用 `create_sdk_mcp_server` 注册，属于进程内 MCP：不用另起 MCP server 进程，也不走 stdio。对 Claude 来说它们就是 MCP 工具，对你来说就是普通 async 函数。

## 运行

```bash
cd voice-agent
cp .env.example .env          # 填 ELEVENLABS_API_KEY；Claude 用已登录的 claude CLI 或 ANTHROPIC_API_KEY
uv sync --python 3.12
uv run voice-agent --text     # 先用键盘测：Claude + camera + DummyVLAPolicy
uv run voice-agent            # 语音模式：Enter 开始说话，Enter 结束
```

macOS 第一次运行会请求摄像头和麦克风权限，授权给终端即可。

## 相机来源：数据集模式（默认）

不接机器人也能测。`CAMERA_SOURCE=dataset` 时，`camera_capture` 会从 HF 数据集 `FN8211/Hackthon-OOD` 的 `observation.images.third_person` 里随机抽一帧（第一次用到某个 episode 时自动下载，之后走缓存）。

- 原图 224×224，放大到 672×672 后给 Claude 看。Claude 在 672 的图上给坐标，`vla_execute` 自动换算回 224 的原图坐标交给 policy（`req.target_xy`），日志里两种坐标都有。
- 同一轮对话里场景固定，用户每说一句新话才换一个新场景。
- `DATASET_FRAME_MODE=start` 只从每个 episode 开头几帧抽（机械臂还没挡住茶包），`random` 是任意一帧。
- 真机动作（暂代 VLA）：`VLA_POLICY=voice_agent.replay_policy:ReplayVLAPolicy`。`vla_execute(instruction, side)`：Claude 在 table 相机画面里认出想要的茶在盒子的左边还是右边，传 `side=left|right`；回放对应位置录好的轨迹（`VLA_REPLAY_SIDES=left=29,right=1`；数据集 task "1" 都是抓右边、task "2" 都是抓左边）。用 `scripts/replay_episode.py`：先慢速对齐首帧，再按 10 Hz 回放，✋/stop 立即停住保持姿态。盒子要摆在录制时的位置。teleop 运行时会拒绝执行。`VLA_REPLAY_DRY_RUN=1` 只算不动。
- 接机器人摄像头（真机用这个）：`CAMERA_SOURCE=station`。机器人的 USB 摄像头被 NormaCore Station 占用，不是 `/dev/video*`，所以从 Station 的 usbvideo 队列读帧。`STATION_CAMERAS=table=Trust,wrist=USB Camera` 按产品名匹配，第一个视角（table）是 `vla_execute` 指点用的；`camera_capture` 可以带 `view=wrist` 看夹爪视角。检查：`uv run python -m voice_agent.camera --save /tmp/cams`。摄像头重新插拔后要重启 Station。
- 接真摄像头：`CAMERA_SOURCE=webcam` 或 `--camera-source webcam`。

场景说明写在 `agent.py` 的 `SCENE_PROMPT` 里：右边纸盒里有绿茶和红茶两包，抓取点是标签最顶上的 "ah" logo 中心。

## 接 TeaMote 前端（手势 / 语音）

仓库根目录的网页 app 可以用这个 agent 当后端：`uv run --extra voice --extra claude python -m kitchen_agent.app`（`--planner claude` 是默认值），打开 http://localhost:8000。页面上切换"手势模式 / 语音模式"，两条路径最后都交给这里的 `RobotAgent`。说明见 `docs/07-kitchen-agent.md` 的 "Claude backend" 一节，桥接代码在 `src/kitchen_agent/app/claude_backend.py`。

## Trace 日志

每次启动程序会新建一个 `logs/<YYYYmmdd-HHMMSS>/` 文件夹（已 gitignore，可以用 `--log-dir` 或 `TRACE_DIR` 改位置）：

```
logs/20261203-142526/
├── trace.md          # 人能看的时间线，图片直接内嵌（VS Code 里 Markdown 预览打开）
├── events.jsonl      # 每个事件一行 JSON，方便写脚本分析
├── camera/           # 每次 camera_capture 拍的图：t001_<frame_id>.jpg
├── audio/            # t001_user.wav（麦克风原声）、t001_reply.wav（TTS 输出）
└── vla/t001_ab12cd/  # 每次 vla_execute：request.jpg（标出抓取点）、request.json、result.json
                      # 你的 VLAPolicy 也可以往 req.log_dir 里写每一步的图/动作
```

记录的事件：用户语音和转写（含 STT 延迟）、Claude 的 thinking 摘要、Claude 的回复、每次工具调用的参数和返回、每轮的 token 用量和费用、TTS 文本和延迟、VLA 请求和结果、错误。`claude_result` 里有 `session_id`，Claude Code 自己的完整 transcript 在 `~/.claude/projects/` 下对应的 `<session_id>.jsonl`。

## 你要实现的：VLA policy

见 `voice_agent/vla_policy.py`。继承 `VLAPolicy`，实现 `execute()`：

```python
# my_policy.py
from voice_agent.vla_policy import VLAPolicy, VLARequest, VLAResult

class SmolVLAPolicy(VLAPolicy):
    def load(self):
        ...  # 加载权重、连接 Station

    def execute(self, req: VLARequest, get_frame, should_stop) -> VLAResult:
        # req.instruction            Claude 写的指令，例如 "pick up the red cup"
        # req.target_xy              抓取点像素坐标 (x, y)，坐标系是 req.frame
        # req.target_xy_normalized   归一化到 0..1
        # req.image_size / req.frame Claude 指点时看到的那一帧（BGR）
        # get_frame()                取一帧新图（同一相机、同样缩放）
        # should_stop()              Ctrl+C 或退出时变为 True，必须检查
        # req.log_dir                这次调用的日志目录，可以存每一步的帧和动作
        ...
        return VLAResult(True, "grasped the red cup")

    def shutdown(self):
        ...  # 保持或回到 home 位，不要直接断扭矩让手臂掉下来
```

然后在 `.env` 里设置 `VLA_POLICY=my_policy:SmolVLAPolicy`。这个模块要能被 import：放在本目录下，或者设好 `PYTHONPATH`。

约定：
- `execute` 在 worker 线程里运行，可以阻塞。同一时间只会有一个 `execute` 在跑（基类负责串行化）。
- 抛出的异常会被捕获，变成 `success=False` 的结果返回给 Claude，不会让程序崩掉。
- `message` 会原样给 Claude 读，写清楚失败原因（比如 "gripper closed on nothing"），Claude 才能决定要不要重试。
- 安全限位（`--max-delta-ticks`、电流阈值）在你发 Station 指令的地方保留。

## 文件

| 文件 | 内容 |
|---|---|
| `main.py` | 主循环：listen → agent.ask → speak |
| `agent.py` | `ClaudeSDKClient` 会话、system prompt 和场景说明（`SCENE_PROMPT`）；禁用 Bash/Read 等内置工具 |
| `tools.py` | `camera_capture` / `vla_execute` 两个 MCP 工具 |
| `camera.py` | `Camera`（摄像头）和 `DatasetCamera`（从 HF 数据集随机抽帧），按 frame_id 缓存最近 20 帧 |
| `voice.py` | ElevenLabs Scribe STT + TTS（PCM 直接播放，不依赖 ffmpeg） |
| `vla_policy.py` | `VLAPolicy` 接口和 `DummyVLAPolicy` |
| `trace.py` | `RunLog`：每次运行的日志目录、events.jsonl、trace.md |

## 为什么用进程内 MCP（不是独立 MCP server，也不是自己写 function call 循环）

- Agent SDK 的 MCP 工具就是 Claude Code 自己的工具调用机制，比较稳定。图像结果、多轮上下文、工具循环都由 SDK 处理。
- 进程内不用管子进程和 stdio，相机句柄和 policy 对象可以直接共享，Ctrl+C 时也能直接停 policy。
- 如果以后想换成直接调 Messages API（延迟更低、少一层 CLI），`tools.py` 里的两个函数体可以原样搬过去。
- 模型通过 `CLAUDE_MODEL` 配置，默认 `claude-opus-5-5`。语音场景嫌慢可以换成 `claude-sonnet-5-5`。
