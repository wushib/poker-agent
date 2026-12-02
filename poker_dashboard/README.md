# 本地对战与回放面板

这个面板用于验收 Poker Agent 的执行闭环，不用于根据少量手牌判断策略强弱。它是纯静态页面，数据只在本机浏览器中读取，不会上传。

## 1. 启动面板

在项目根目录、已激活的 `tf` 环境中运行：

```powershell
python -m http.server 8765 --bind 127.0.0.1 --directory poker_dashboard
```

浏览器打开：

```text
http://127.0.0.1:8765/
```

页面默认内置 `agent_runs/dashboard_match.jsonl` 的 20 手牌。也可以点击右上角“导入 JSONL”，直接读取新的运行记录；支持 JSONL、手牌数组 JSON，以及含 `hands` 字段的 JSON。

## 2. 用新的对战记录替换默认数据

如果希望每次打开页面就加载新的记录，运行：

```powershell
python poker_dashboard/export_match.py `
  --input agent_runs/你的记录.jsonl `
  --summary agent_runs/你的记录.summary.json `
  --output poker_dashboard/match-data.js
```

然后刷新浏览器。`--summary` 文件不存在也没关系，页面会直接根据逐手记录重新计算六项指标。

## 3. 推荐验收顺序

1. 先看顶部六项指标：完成率和筹码守恒应为 100%，兜底率与截断次数应尽量低。
2. 在“牌局”下拉框中打开任意一手。
3. 点击播放，或用左右方向键逐步回放；空格键用于播放/暂停。
4. 跳到绿色边框的模型步骤，检查合法动作、原始输出、解析结果、实际执行、兜底与耗时。
5. 检查“模型实际看到的输入”，确认其中没有对手底牌和未来公共牌。
6. 切换到“复盘视角”查看完整底牌。复盘底牌来自 `private_audit`，只用于结束后的审计，不会拼入模型输入。
7. 核对本手结算中的赢家、各座位最终筹码、筹码守恒和牌面唯一性。

## 4. 如何定位问题

| 现象 | 优先检查 |
| --- | --- |
| 原始输出不符合动作格式 | `raw_output` 与训练数据的目标格式 |
| 解析结果失败，但原始输出看似正常 | 动作适配器的金额、单位和正则规则 |
| 实际执行与原始输出不同 | `used_fallback` 和 `fallback_reason` |
| 模型决策明显缺少信息 | `model_input`、`visible_state` 与 `input_truncated` |
| 底池或筹码变化不合理 | 当前步骤的 `pot_after_bb`、`stack_after_bb` 和最终审计 |
| 回放顺序不合理 | `seq`、位置轮转和引擎动作顺序 |

收益曲线只是运行辅助信息。评估策略强弱需要后续的大样本对战、固定对手、置信区间和方差控制。
