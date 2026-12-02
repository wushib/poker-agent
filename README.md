<div align="center">

# ♠ Poker Agent

### 从领域预训练、扑克 SFT 到多智能体自博弈强化学习

[![Python](https://img.shields.io/badge/Python-3.10+-3776AB?logo=python&logoColor=white)](https://www.python.org/)
[![Dashboard](https://img.shields.io/badge/Dashboard-Static_Web-14b87a)](poker_dashboard/)
[![Replay](https://img.shields.io/badge/Replay-Deterministic-f4c95d)](poker_agent/replay.py)
[![Table](https://img.shields.io/badge/Poker-6--Max-111827)](POKER_AGENT_README.md)
[![Roadmap](https://img.shields.io/badge/Roadmap-Multi--Agent_RL-8b5cf6)](#项目演进蓝图)

一个面向本地模型的六人桌无限注德州扑克运行框架。项目把模型决策、规则引擎、动作校验、审计日志和浏览器回放串成完整闭环，方便检查智能体“看到了什么、输出了什么、最终执行了什么”。

</div>

![Poker Agent 本地对战与回放面板](poker_dashboard/preview.png)

## 项目亮点

| 能力 | 说明 |
| --- | --- |
| 🎮 六人桌对局 | 固定 6-max、0.5/1 BB、100 BB 初始筹码，按手轮转按钮位置 |
| 🤖 本地模型决策 | 将玩家可见状态转换为中文 SFT 模板，由本地模型生成翻牌前动作 |
| 🛡️ 动作安全层 | 解析并校验模型输出；非法输出采用确定性 fallback，完整记录原因 |
| 🔁 确定性回放 | 使用 seed 与逐事件日志重新执行牌局，验证结算、筹码守恒和牌面唯一性 |
| 🔍 决策审计 | 同时保存原始输出、解析结果、执行动作、耗时、token 数与输入截断状态 |
| 📊 浏览器 Dashboard | 无后端、无上传；本地查看指标、牌桌、决策详情、时间线和完整复盘视角 |

## 项目演进蓝图

这个项目的目标不只是让语言模型输出一个扑克动作，而是逐层建立一套**可训练、可执行、可审计、可自我进化**的扑克智能体系统。

```mermaid
flowchart LR
    A[中文语料预训练<br/>语言与知识底座] --> B[扑克指令微调<br/>状态到动作]
    B --> C[Agent 化<br/>环境·工具·约束]
    C --> D[轨迹采集与评估<br/>JSONL·回放·指标]
    D --> E[单智能体强化学习<br/>策略优化]
    E --> F[六人桌自博弈<br/>Multi-Agent RL]
    F --> G[对手池与联赛训练<br/>League / PSRO]
    G --> H[可信评估与部署<br/>泛化·稳定性·安全]

    classDef done fill:#123d30,stroke:#2bd68f,color:#e7fff6;
    classDef current fill:#4a3a16,stroke:#f4c95d,color:#fff8df;
    classDef future fill:#251b46,stroke:#9b7cff,color:#f3efff;
    class A,B,C,D done;
    class E current;
    class F,G,H future;
```

### Phase 1 · 通用语言底座

**目标：让小参数模型先具备稳定的中文生成和基础知识表达能力。**

- 使用中文 Wikipedia 等通用语料进行 causal language modeling 预训练。
- 建立 tokenizer、数据清洗、分片、训练恢复和 checkpoint 管理流程。
- 这一阶段解决“模型能否理解和生成中文”，但还不会可靠地做扑克决策。

对应入口：[`pretrain.py`](pretrain.py)

### Phase 2 · 扑克领域 SFT

**目标：把自然语言模型变成能够按照固定格式完成扑克决策的领域模型。**

- 将位置、手牌、历史动作、底池和合法动作组织为中文指令模板。
- 通过监督微调学习“状态 → 动作”的映射。
- 用独立测试集检查动作格式、标签一致性和基础决策准确率。
- 输出 Hugging Face 格式权重，供 Agent 运行时本地加载。

对应入口：[`sft.py`](sft.py)、[`evaluate_sft.py`](evaluate_sft.py)、[`SFT_README.md`](SFT_README.md)

### Phase 3 · 从模型到 Agent

**目标：让模型进入真实规则环境，而不是只在静态数据集上回答问题。**

模型之外增加四层约束：

1. **环境层**：`HandEngine` 管理发牌、下注、行动顺序、边池和结算。
2. **感知层**：`PokerBenchStateConverter` 只暴露当前玩家合法可见的信息。
3. **行动层**：`ActionAdapter` 解析模型文本、校验合法性并提供确定性 fallback。
4. **审计层**：逐事件记录模型输入、原始输出、执行动作、耗时和隐藏信息边界。

这一阶段回答的是：**模型能不能在一个完整牌局里安全、稳定、可复现地行动？**

### Phase 4 · 轨迹、回放与可视化评估

**目标：把每次运行变成可分析的训练证据，而不是只保留最终输赢。**

- 每手牌保存为结构化 JSONL trajectory。
- 使用相同 seed 和事件序列执行确定性 replay。
- 检查筹码守恒、牌面唯一性、隐藏信息泄漏、非法动作与 fallback。
- Dashboard 将轨迹还原成牌桌、决策详情和逐步时间线。
- 这些轨迹未来可以转化为离线 RL 数据、偏好数据或失败案例集。

### Phase 5 · 单智能体强化学习（规划中）

**目标：从“模仿数据标签”走向“直接优化长期牌局收益”。**

计划在固定对手池中训练一个座位的策略，候选方案包括 PPO、GRPO 或基于离线轨迹的策略优化。奖励不只考虑最终筹码，还需要组合：

- 每手牌或每局的净筹码 / EV；
- 动作合法性与格式稳定性；
- fallback、输入截断和异常终局惩罚；
- 对极端冒险、循环策略或奖励投机的约束。

这一阶段仍使用冻结对手，先验证奖励、训练稳定性和评估协议。

### Phase 6 · 多智能体自博弈强化学习（未来构想）

**目标：让六个座位在持续变化的策略分布中共同进化。**

```mermaid
flowchart TD
    P[当前策略 Policy] --> S[六人桌 Self-Play]
    O[历史策略池<br/>Frozen Opponents] --> S
    B[基线策略<br/>Scripted / SFT] --> S
    S --> T[多玩家轨迹]
    T --> R[奖励与优势估计]
    R --> U[策略更新]
    U --> P
    P -->|定期冻结| O
    O --> E[联赛评估]
    P --> E
    E --> M[胜率矩阵 · EV · 稳定性 · 可利用性]
```

关键设计设想：

- **参数共享起步**：六个座位共享一套策略，通过位置编码区分角色，降低训练成本。
- **对手池**：保留历史 checkpoint、规则策略和不同风格策略，避免只适应最新自己。
- **联赛训练**：按表现和克制关系采样对手，而不是永远进行同质镜像自博弈。
- **PSRO / population 思路**：持续寻找对当前策略群的最佳响应，降低循环克制和策略坍塌。
- **分座位评估**：分别报告 BTN、SB、BB、UTG、HJ、CO 的 EV，避免位置优势掩盖策略缺陷。
- **信息安全约束**：任何训练阶段都必须保持玩家视角隔离，复盘底牌不能进入在线策略输入。
- **版本化轨迹**：记录环境版本、策略版本、随机种子和奖励版本，保证训练结果可追溯。

### Phase 7 · 可信评估与部署（未来构想）

最终系统不会只看一组自博弈胜率，而会建立多层评估：

| 评估层 | 关注问题 |
| --- | --- |
| 规则正确性 | 是否存在非法动作、筹码错误、信息泄漏或无法回放的牌局？ |
| 策略稳定性 | 更换 seed、座位、对手和温度后表现是否稳定？ |
| 泛化能力 | 面对未参与训练的规则策略、历史策略和人类风格策略是否有效？ |
| 联赛表现 | 在对手群体中的收益矩阵、排名和策略多样性如何？ |
| 可利用性 | 是否存在被某类固定策略系统性利用的明显漏洞？ |
| 工程性能 | 推理延迟、吞吐量、显存占用和异常恢复是否满足实时运行？ |

> 多智能体强化学习、联赛训练和可利用性评估属于项目路线图，目前仓库实现重点仍是 SFT Agent 闭环、确定性回放与可视化审计。

## 从模型到前端的完整流程

```mermaid
flowchart LR
    A[牌局引擎<br/>HandEngine] --> B[玩家可见状态]
    B --> C[中文状态转换<br/>PokerBenchStateConverter]
    C --> D[本地模型<br/>ModelPolicy]
    D --> E[动作解析与校验<br/>ActionAdapter]
    E --> F[执行动作与结算]
    F --> G[JSONL 对局日志<br/>+ summary.json]
    G --> H[export_match.py]
    H --> I[match-data.js]
    I --> J[静态 Dashboard]
    J --> K[指标 · 牌桌 · 决策审计 · 逐步回放]
```

### 前端展示流程

1. **生成牌局**：Agent 将每手牌的完整事件写入 JSONL，并生成汇总指标。
2. **导出数据**：`export_match.py` 把 JSONL 与 summary 打包为浏览器可读取的 `match-data.js`。
3. **启动页面**：使用 Python 静态服务器打开 `poker_dashboard/`，无需数据库或后端 API。
4. **交互复盘**：选择牌局、播放时间线、切换玩家/复盘视角，并检查每次模型决策。

## 快速开始

### 1. 安装环境

建议使用 Python 3.10+。请先根据本机 CUDA 环境安装 PyTorch，再安装其余依赖：

```bash
python -m venv .venv

# Windows
.venv\Scripts\activate

# Linux / macOS
# source .venv/bin/activate

python -m pip install -r requirements-sft.txt
```

> 本仓库不包含大体积模型权重。运行 Agent 时，请把 `--model-dir` 指向本地可用的 Hugging Face 格式模型目录。

### 2. 运行对局

```bash
python -m poker_agent \
  --model-dir /path/to/your/model \
  --hands 20 \
  --seed 20261119 \
  --model-seat P0 \
  --output agent_runs/match.jsonl
```

Windows PowerShell 示例：

```powershell
python -m poker_agent `
  --model-dir D:\models\PokerSFT\final `
  --hands 20 `
  --seed 20261119 `
  --output agent_runs\match.jsonl
```

运行结束后会得到：

```text
agent_runs/
├── match.jsonl
└── match.summary.json
```

### 3. 验证确定性回放

```bash
python -m poker_agent.replay agent_runs/match.jsonl
```

### 4. 导出到前端

```bash
python poker_dashboard/export_match.py \
  --input agent_runs/match.jsonl \
  --summary agent_runs/match.summary.json \
  --output poker_dashboard/match-data.js
```

### 5. 启动 Dashboard

```bash
python -m http.server 8765 --bind 127.0.0.1 --directory poker_dashboard
```

浏览器打开：

```text
http://127.0.0.1:8765/
```

也可以点击页面右上角的 **“导入 JSONL”**，直接载入其他运行记录，无需重新生成 `match-data.js`。

## Dashboard 使用指南

### ① 总览指标

页面顶部集中展示：

- 牌局完成率
- 模型原始输出合法率
- fallback 比例
- 筹码守恒率
- 模型平均与 P95 决策耗时
- 输入截断次数

### ② 实时牌桌

牌桌区域按座位显示位置、筹码、当前动作和 Agent 标记。玩家视角只展示模型当时合法可见的信息，避免对手底牌或未来公共牌泄漏。

### ③ 单步决策检查

右侧 Decision Inspector 对每一步显示：

- 当前阶段、行动玩家与合法动作
- 模型原始输出和解析结果
- 最终执行动作
- 是否触发 fallback 及原因
- 决策耗时和输入审计
- 模型实际看到的 instruction 与 input

### ④ 时间线回放

底部时间线支持播放、暂停、前后单步、倍速和指定步骤跳转。模型步骤使用独立颜色标识，便于快速定位模型决策。

### ⑤ 玩家视角与复盘视角

- **玩家视角**：只显示 Agent 在决策当时能够看到的信息。
- **复盘视角**：牌局结束后读取 `private_audit`，展示完整底牌用于审计。

复盘信息不会被拼入模型输入。

## 系统架构

```text
poker_agent/
├── engine.py             # 发牌、下注、行动周期、公共牌、边池与结算
├── state_converter.py    # 可见状态 -> 中文 SFT 输入
├── policies.py           # 本地模型与脚本策略
├── action_adapter.py     # 输出解析、合法性检查与 fallback
├── replay.py             # 确定性回放及信息泄漏检查
├── runner.py             # 多手对局执行与汇总
└── hand_eval.py          # 手牌比较

poker_dashboard/
├── index.html            # 页面结构
├── styles.css            # 视觉系统与响应式布局
├── app.js                # 指标、牌桌、决策检查和时间线交互
├── export_match.py       # JSONL -> match-data.js
├── match-data.js         # 默认演示数据
└── preview.png           # Dashboard 预览
```

## 测试

规则与回放测试不要求加载模型权重：

```bash
python -m unittest discover -s tests -v
```

测试覆盖牌面唯一性、筹码守恒、动作合法性、回放一致性，以及模型视角中不包含隐藏牌或未来公共牌。

## 当前边界

- 当前模型只负责**翻牌前**决策；翻牌后使用确定性 check-down 完成系统闭环。
- 脚本对手用于接口、规则和回放验证，不代表真人或 GTO 策略。
- 少量牌局的净筹码不能直接用于评价模型扑克实力。
- 完整评估需要固定对手、大样本对局、多随机种子和置信区间。
- 大体积训练数据、检查点、优化器状态与模型权重未上传到本仓库。

## 更多文档

- [Poker Agent 设计与运行说明](POKER_AGENT_README.md)
- [Dashboard 独立使用说明](poker_dashboard/README.md)
- [SFT 训练说明](SFT_README.md)

