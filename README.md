# Tele-world

Tele-world 是固定 episode 首帧、手部姿态条件的视频 rollout 独立推理项目，采用 `src/` 布局，按“代码 / 配置 / 脚本 / 文档 / 输出”分层，**已确认不含 action CFG**（详见 [docs/ACTION_CFG.md](docs/ACTION_CFG.md)）。从本仓库根目录安装即可，无需上级目录代码。

## 目录结构

```
Tele-world/
├── pyproject.toml             # 包名 tele-world；入口 tele-world-infer
├── requirements.txt           # 固定依赖
├── LICENSE
├── src/
│   └── teleworld/             # Python 可导入包
│       ├── cli.py             # argparse CLI
│       ├── episode.py         # episode 读取 / 手部控制
│       ├── geometry.py
│       ├── rollout.py         # 自回归 rollout 循环
│       ├── hand_pose_stats.json
│       └── runtime/           # 推理 / 模型 / 数据 / 工具 / 配置
├── configs/
│   └── humanego_edge_15hz.json
├── scripts/
│   └── verify.sh              # 无 action-CFG + 自包含 + 语法核验
├── docs/
│   └── ACTION_CFG.md
└── outputs/
    └── hangtowel/             # 示例输出（MP4 + JSON）
```

## 项目名与 Python 包名

项目名为 `Tele-world`，分发名为 `tele-world`，CLI 为 `tele-world-infer`。Python 导入名使用不带连字符的 `teleworld`。代码、类名、随附配置的 `auto_map`、内部 URI 和相对路径已同步更新。使用匹配 checkpoint 时请显式传入 `--config-file configs/humanego_edge_15hz.json`；其他导出的配置也需要使用 `teleworld` 命名空间。

## 安装

```bash
cd Tele-world
pip install -e .
```

CUDA 12.8 环境所需的固定 PyTorch / attention 包见 `requirements.txt`，需先从兼容的软件源安装，再执行 `pip install -e .`。

## 推理

从 Tele-world 目录运行，按实际路径替换外部模型与数据路径：

```bash
export LD_LIBRARY_PATH=''
CUDA_VISIBLE_DEVICES=0 tele-world-infer \
  --dataset-root /path/to/hangtowel/ep000000 \
  --checkpoint-path /path/to/iter_000200000/model \
  --config-file configs/humanego_edge_15hz.json \
  --processor-path /path/to/exported_processor \
  --vae-path /path/to/Wan2.2_VAE.pth \
  --output-dir ./outputs/hangtowel \
  --episode-indices 0 \
  --max-chunks 1 \
  --seed 0 --num-steps 30 \
  --guidance 1.0 --episode-guidance 1.0 --shift 5.0
```

也可用 `PYTHONPATH=src python -m teleworld` 代替 `tele-world-infer`。参数完整列表见 `tele-world-infer --help`。`--episode-guidance` 是保留的 episode 首帧 CFG；本包**没有** `--action_guidance` 参数。

`--dataset-root` 可以是单个 episode 目录或含唯一 episode ID 的任务目录。每个 episode 需要 `metadata.json`、其引用的标定 JSON、`observations/top_head.png` 和 `controls/hand_camera_poses.npz`。首帧必须为 640×480。省略 `--episode-indices` 时处理全部 episode；已存在的输出 MP4 会被跳过。

## 核验

```bash
bash scripts/verify.sh
```

该脚本检查 action-CFG token 不存在、无外部 `cosmos_framework` 导入、全部 Python 文件可编译并打印结果。
