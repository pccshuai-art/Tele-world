# Action CFG — 移除记录

Tele-world 是 Tele-world 的重组副本。目标是 **episode 首帧条件 + 动作条件输入** 的推理路径，**不含 action CFG**。

## 结论（已实际核查，非声明式）

对副本 tree（`src/`、`configs/`、`scripts/`、`docs/`）逐文件检索后确认：**Tele-world 源树本身就不包含 action CFG 逻辑**。因此这里的“去掉 action cfg”落在核验与防回归上，而不是虚构一次删除。核查于重组时执行，命令见 `scripts/verify.sh`。

检索项与实际结果：

| 检索项 | 结果 |
| --- | --- |
| `--action_guidance` / `action_guidance` | 0 处（`src/teleworld/cli.py` 无此参数） |
| `enable_action_condition_null` | 0 处（`configs/humanego_edge_15hz.json` 仅有 `enable_episode_condition_null: true`） |
| `drop_action` / `drop_action_condition` | 0 处 |
| `Action CFG` / `action_cfg` 字面量 | 0 处 |

## 与含 action CFG 的 WorldOracle 变体的区别

父仓库 `cosmos_framework` 的 WorldOracle action-CFG 变体（见 `codex_docs/2026-11-12_action_guidance_inference.md`）使用：

```
v = v_full + (s_episode - 1) * (v_full - v_drop_episode)
           + (s_action  - 1) * (v_full - v_drop_action)
```

并要求权重训练时开启 `enable_action_condition_null: true`、文本 `guidance` 固定为 1.0、每去噪步 NFE 为 3。

Tele-world 只保留第一项增量（episode CFG，由 `src/teleworld/runtime/inference/action.py` 的 `build_episode_condition_cfg_postprocess` 实现），保留动作条件输入（`--dataset-root` 中的 `controls/hand_camera_poses.npz` 经 `build_action_batch` 进入模型），**没有** 第二项 action-null 分支。每去噪步在 episode CFG 开启时 NFE 为 2，未开启时为 1。

## 保留的动作条件（有意不删）

- `src/teleworld/runtime/data/generator/action/` — 动作归一化/格式化/序列规划
- `src/teleworld/runtime/inference/action.py` — `build_action_batch`、`get_action_sample_data`、`build_episode_condition_cfg_postprocess`
- `src/teleworld/runtime/inference/args.py` 的 `ModelMode.FORWARD_DYNAMICS` 等动作模式
- `configs/humanego_edge_15hz.json` 的 `action_gen: true`、`max_action_dim: 64`、`state_ch/state_t`
- CLI 输出 JSON 的 `action_chunk_size` / `action_normalization` 字段

这些是动作**输入**，不是 action CFG；按需求保留。

## 防回归

`scripts/verify.sh` 会在副本内重新执行上述四个检索，任一命中即返回非零退出码，防止日后误把父仓库的 action-CFG 代码拷进来。
