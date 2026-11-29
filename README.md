# Yolo-Sky

Windows 游戏窗口实时目标检测。通过 Windows Graphics Capture 采集所选窗口的 1920×1080 客户区，缩放至 1280×720 后补边，交给原版 `sky.onnx`（1280×1280）推理。窗口被遮挡时仍可采集；最小化或尺寸不符时暂停。检测框仅在游戏处于前台时显示，鼠标点击可穿透。

## 运行

1. 安装 Conda，并在项目目录执行 `conda env create -f environment.yml`。
2. 双击 `start-yolo.bat`，按提示选择游戏窗口。若脚本找不到 Conda，请在 Anaconda Prompt 中运行该 BAT。
3. 退出检测：在终端按 `Ctrl+C`。

默认目标为每秒 10 次预测，CPU（OpenVINO）优先，性能不足时由 DirectML 辅助。双显卡机器默认优先选择非 NVIDIA 适配器，以便为 hloc 留出独显。实际帧率取决于硬件、游戏负载和窗口是否持续输出新画面。默认置信度为 0.25，NMS IoU 为 0.50。

- 仅 CPU：`start-yolo.bat --gpu-max-fps 0`
- 手动选择 GPU：`start-yolo.bat --gpu-device 1`（按本机 DXGI 编号；`start-yolo-rtx.bat` 也指定编号 1，并非所有电脑的 RTX 都在此编号）。
- `sky-live.onnx` 是可选的小输入模型，仅在显式指定 `--fast` 时使用。
