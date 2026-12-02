# 最小六人桌 Poker Agent

这是与当前 `PokerSFT/final` 能力严格对齐的第一版 Agent。PokerBench 的本地语料是
六人桌、0.5/1bb 盲注、100bb 初始筹码的翻牌前决策数据，因此本版本不把模型用于
双人桌或翻牌后决策。

## 模块

- `poker_agent/engine.py`：发牌、位置、盲注、翻牌前行动、公共牌、边池与结算。
- `poker_agent/state_converter.py`：将玩家可见状态转换为 SFT 中文模板。
- `poker_agent/policies.py`：加载 SFT 模型；其他座位使用显式脚本策略。
- `poker_agent/action_adapter.py`：解析、合法性检查及确定性兜底。
- `poker_agent/replay.py`：按 seed 和动作逐事件重放并验证结果。

行动周期：

```text
引擎可见状态 -> PokerBenchStateConverter -> ModelPolicy
              -> ActionAdapter -> HandEngine.apply_action -> JSONL事件
```

## 第一版边界

- 固定六人桌，每手独立重置为100bb，按钮逐手轮转。
- 模型可选动作遵循 PokerBench 的求解器动作抽象：除SB外不提供 open-limp，
  all-in 候选只在多次加注后出现；它是实际扑克合法动作的策略子集。
- 模型只做翻牌前决策。
- 翻牌后由 `scripted_postflop_checkdown` 按正确顺序自动过牌至摊牌。
- 对手为简单、确定性且可复现的脚本策略，不代表真实玩家或GTO策略。
- 非法模型输出在允许过牌时兜底 `check`，否则兜底 `fold`；事件中会记录
  `used_fallback=true`，不会计为模型成功动作。
- 完整洞牌只保存在每手结束后的 `private_audit`，模型事件中的 `visible_state` 和
  `model_input` 只含自身洞牌，不含对手洞牌或未来公共牌。

## 运行

在已激活的 `tf` 环境中：

```cmd
python -m poker_agent --model-dir PokerSFT/final --hands 20 --seed 20261119 --output agent_runs/model_20.jsonl
```

若目标文件已存在，需要换文件名或明确添加 `--overwrite`。

逐手回放验证：

```cmd
python -m poker_agent.replay agent_runs/model_20.jsonl
```

运行规则测试：

```cmd
python -m unittest discover -s tests -v
```

## 日志

JSONL 中每行是一手完整牌，包含：

- seed、按钮位置和规则配置；
- 盲注、每个动作、行动来源、底池和行动后筹码；
- 模型原始输出、规范化动作、是否使用兜底及原因；
- 决策耗时、输入 token 数和是否发生输入截断；
- 模型当时的可见状态和实际 SFT 输入；
- flop/turn/river、摊牌牌力、赢家、派奖和最终筹码；
- 筹码守恒、牌唯一性、模型动作数和兜底数审计。

`*.summary.json` 汇总连续多手的模型动作分布、兜底率、净筹码和回放状态。

## 当前不应据此得出的结论

脚本对手和翻后 check-down 只用于验证系统闭环、规则与接口，不能用少量手牌的
`model_net_bb` 衡量模型扑克实力。实力评估需要更多手牌、可信对手策略和置信区间。
