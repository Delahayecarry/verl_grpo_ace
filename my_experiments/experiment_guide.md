# 融合GRPO与ACE的数字交付智能决策体 —— 实验指南

## 目录

1. [实验目标](#1-实验目标)
2. [硬件与环境要求](#2-硬件与环境要求)
3. [verl 安装与配置](#3-verl-安装与配置)
4. [数据集构造](#4-数据集构造)
5. [模拟IFC环境搭建](#5-模拟ifc环境搭建)
6. [ACE Playbook实现](#6-ace-playbook实现)
7. [Reward Function设计](#7-reward-function设计)
8. [verl GRPO训练](#8-verl-grpo训练)
9. [五组基线实验](#9-五组基线实验)
10. [消融实验](#10-消融实验)
11. [数据收集与指标计算](#11-数据收集与指标计算)
12. [论文图表产出](#12-论文图表产出)

---

## 1. 实验目标

验证一个命题：**GRPO+ACE 融合架构在数字交付任务中优于各单独基线。**

需要产出的论文数据：

| 论文图表文件 | 内容 | 数据来源 |
|---|---|---|
| `fig_training_core` | 训练曲线（reward vs steps） | 训练日志 |
| `fig_task_metrics` | 三指标柱状图（方法对比） | 评估结果 |
| `fig_grpo_stats` | GRPO组内优势分布 | GRPO训练统计 |
| `fig_ablation_bar` | 消融实验柱状图 | 消融评估结果 |
| `fig_domain_radar` | 分域雷达图 | 分域评估结果 |
| `tab_training_metrics` | 训练指标表 | 训练日志 |
| `tab_ablation` | 消融实验表 | 消融评估结果 |
| `tab_domain_ablation` | 分域消融表 | 分域评估结果 |

三个核心指标（论文摘要定义）：

- **工具调用准确率 (Tool Call Accuracy)**：模型调用的API是否合法且参数正确
- **多步完成率 (Multi-step Completion Rate)**：任务是否最终完成
- **碰撞消解率 (Collision Resolution Rate)**：修改后碰撞数量的减少比例

---

## 2. 硬件与环境要求

### 推荐配置：1×A100-80G + LoRA

```
模型参数 (BF16):          28 GB
LoRA 梯度/优化器:          ~4 GB
KV Cache:                 ~4 GB
激活值:                    ~8 GB
────────────────────────────────
总计:                     ~44 GB    ← 80G卡绰绰有余
```

### 最低配置：1×A100-40G 或 1×4090-24G

使用 QLoRA (4bit量化 + LoRA)：

```
量化模型 (4bit):           ~7 GB
LoRA 参数:                 ~2 GB
KV Cache:                  ~3 GB
激活值:                    ~6 GB
────────────────────────────────
总计:                     ~18 GB
```

> 注意：4090 方案训练速度较慢，且 verl 对 QLoRA 支持有限。
> 如果只有消费级显卡，建议用 trl 或 LLaMA-Factory 替代 verl 做 GRPO。

### 各基线显存对比

| 方法 | 额外开销 | 说明 |
|------|---------|------|
| SFT | 无 | 标准微调，显存最少 |
| DPO | +ref model (~28GB) | 可用 LoRA 共享 base 规避 |
| PPO | +Critic网络 (~28GB) | 这正是 GRPO 要解决的问题 |
| GRPO | 无额外模型 | 组内统计替代 Critic |
| GRPO+ACE | +Playbook检索开销(可忽略) | 本文方法 |

### 软件依赖

```bash
# Python 3.10+
conda create -n grpo_ace python=3.10
conda activate grpo_ace

# 核心依赖
pip install verl                          # GRPO训练框架
pip install vllm                          # 推理引擎（verl rollout后端）
pip install torch torchvision             # PyTorch (CUDA 12.1+)
pip install transformers accelerate       # HuggingFace
pip install peft                          # LoRA
pip install sentence-transformers         # ACE Playbook 语义检索
pip install wandb                         # 实验追踪（可选）

# 模型下载
huggingface-cli download Qwen/Qwen3-14B-Instruct
```

---

## 3. verl 安装与配置

### 3.1 安装 verl

```bash
# 推荐从源码安装，获取 experimental/agent_loop 支持
git clone https://github.com/volcengine/verl.git
cd verl
pip install -e .
```

### 3.2 verl 核心概念

verl 的 GRPO 训练流程：

```
GRPOTrainer
    ├── RolloutManager          # 管理 rollout 生成
    │     └── AgentLoopWorker   # 每个 worker 跑一条 trajectory
    │           └── AgentLoop   # while not done: generate → tool → feedback
    ├── RewardManager           # 计算 reward
    └── PolicyUpdater           # GRPO 梯度更新
```

### 3.3 verl 的两种 AgentLoop

```python
# 单轮生成（不需要 tool calling）
from verl.experimental.agent_loop import SingleTurnAgentLoop

# 多轮 tool calling（本实验使用）
from verl.experimental.agent_loop import ToolAgentLoop
```

ToolAgentLoop 内置状态机：

```
PENDING → GENERATING → PROCESSING_TOOLS → INTERACTING → TERMINATED
                ↑              |
                └──────────────┘  (循环，直到模型不再调用工具或达到 max_turns)
```

这和 learn-claude-code s01 的 agent loop 完全同构：

```python
# s01 的 agent loop（教学版）
while True:
    response = LLM(messages, tools)
    if stop_reason != "tool_use":
        return                          # → TERMINATED
    result = execute_tool(action)       # → PROCESSING_TOOLS
    messages.append(result)             # → 回到 GENERATING
```

### 3.4 项目目录结构

```
experiment/
├── configs/
│   ├── grpo_train.yaml           # GRPO 训练配置
│   ├── tool_config.yaml          # 工具定义
│   └── baselines/
│       ├── sft.yaml
│       ├── dpo.yaml
│       ├── ppo.yaml
│       └── grpo_only.yaml
├── data/
│   ├── scenarios/
│   │   ├── train.jsonl           # 训练场景 (70条)
│   │   ├── eval.jsonl            # 验证场景 (15条)
│   │   └── test.jsonl            # 测试场景 (15条)
│   └── sft/
│       └── expert_traces.jsonl   # SFT用的专家轨迹
├── env/
│   ├── simulated_ifc.py          # 模拟IFC环境
│   └── scenarios.py              # 场景加载器
├── ace/
│   ├── playbook.py               # ACE Playbook
│   └── reflector.py              # 反思器
├── reward/
│   └── ifc_reward.py             # Reward函数
├── train/
│   ├── train_grpo_ace.py         # GRPO+ACE 训练脚本（主实验）
│   ├── train_sft.py              # SFT 基线
│   ├── train_dpo.py              # DPO 基线
│   ├── train_ppo.py              # PPO 基线
│   └── train_grpo_only.py        # GRPO-only 基线（消融）
├── eval/
│   ├── evaluate.py               # 统一评估脚本
│   └── collect_metrics.py        # 指标收集与图表生成
└── outputs/
    ├── checkpoints/              # 模型检查点
    ├── logs/                     # 训练日志
    └── results/                  # 评估结果 (CSV/JSON)
```

---

## 4. 数据集构造

### 4.1 场景格式

每条 scenario 是一个 JSON 对象：

```json
{
  "id": "s001",
  "type": "collision_resolution",
  "difficulty": "medium",
  "query": "B1层IfcSlab(#2847)与IfcPipeSegment(#5923)存在硬碰撞，管线需调整标高，但不得低于2.4m净高限值",
  "entities": {
    "slab_2847": {
      "type": "IfcSlab",
      "elevation": 3.0,
      "thickness": 0.3,
      "material": "C30"
    },
    "pipe_5923": {
      "type": "IfcPipeSegment",
      "elevation": 2.85,
      "diameter": 0.15,
      "system": "HVAC"
    }
  },
  "collisions": [["slab_2847", "pipe_5923"]],
  "constraints": {
    "pipe_5923.elevation": {"min": 2.4, "max": 3.2},
    "clearance_min": 0.05
  },
  "optimal_actions": [
    {"tool": "query_entity", "params": {"id": "slab_2847"}},
    {"tool": "query_entity", "params": {"id": "pipe_5923"}},
    {"tool": "check_collision", "params": {"ids": ["slab_2847", "pipe_5923"]}},
    {"tool": "modify_property", "params": {"id": "pipe_5923", "property": "elevation", "value": 2.65}}
  ],
  "reference_standards": ["GB50108"]
}
```

### 4.2 场景类型分布

| 类型 | 数量 | 说明 |
|------|------|------|
| collision_resolution | 25 | 管线碰撞消解 |
| change_order | 20 | 材料/尺寸变更 |
| spec_compliance | 20 | 规范合规校验 |
| spatial_arrangement | 20 | 空间排布优化 |
| multi_discipline | 15 | 跨专业协调（建筑+结构+MEP） |
| **总计** | **100** | 训练70/验证15/测试15 |

### 4.3 难度分级

每种类型包含三个难度等级：

- **简单 (easy)**：单构件单属性修改，1-2步完成
- **中等 (medium)**：多构件联动，需检索约束，3-5步完成
- **困难 (hard)**：跨专业冲突，多约束交织，5-8步完成

### 4.4 SFT 专家轨迹

为 SFT 基线准备专家级标注数据：

```json
{
  "scenario_id": "s001",
  "messages": [
    {"role": "user", "content": "B1层IfcSlab(#2847)与IfcPipeSegment(#5923)存在硬碰撞..."},
    {"role": "assistant", "content": null, "tool_calls": [{"name": "query_entity", "arguments": {"id": "slab_2847"}}]},
    {"role": "tool", "content": "{\"type\": \"IfcSlab\", \"elevation\": 3.0, ...}"},
    {"role": "assistant", "content": null, "tool_calls": [{"name": "query_entity", "arguments": {"id": "pipe_5923"}}]},
    {"role": "tool", "content": "{\"type\": \"IfcPipeSegment\", \"elevation\": 2.85, ...}"},
    {"role": "assistant", "content": null, "tool_calls": [{"name": "modify_property", "arguments": {"id": "pipe_5923", "property": "elevation", "value": 2.65}}]},
    {"role": "tool", "content": "{\"success\": true}"},
    {"role": "assistant", "content": "已将管线标高从2.85m调整至2.65m，低于楼板底标高2.7m，净空间距0.05m满足最小间距要求，碰撞已消除。"}
  ]
}
```

---

## 5. 模拟IFC环境搭建

### 5.1 核心实现

```python
# env/simulated_ifc.py

class SimulatedIFCEnv:
    """
    模拟IFC操作环境。
    不需要真实IFC文件，用结构化字典模拟构件及其关系。
    提供确定性反馈，保证实验可复现。
    """
    def __init__(self, scenario: dict):
        self.entities = {k: dict(v) for k, v in scenario["entities"].items()}  # 深拷贝
        self.collisions = list(scenario["collisions"])
        self.constraints = scenario["constraints"]
        self.optimal_actions = scenario.get("optimal_actions", [])
        self.action_log = []
        self.initial_collision_count = len(self.collisions)

    def get_tools(self) -> list:
        """返回工具定义列表，供模型调用"""
        return [
            {
                "name": "query_entity",
                "description": "查询IFC构件的属性信息",
                "parameters": {
                    "type": "object",
                    "properties": {"id": {"type": "string", "description": "构件ID"}},
                    "required": ["id"]
                }
            },
            {
                "name": "modify_property",
                "description": "修改IFC构件的某个属性值",
                "parameters": {
                    "type": "object",
                    "properties": {
                        "id": {"type": "string"},
                        "property": {"type": "string"},
                        "value": {"type": "number"}
                    },
                    "required": ["id", "property", "value"]
                }
            },
            {
                "name": "check_collision",
                "description": "检测指定构件之间是否存在碰撞",
                "parameters": {
                    "type": "object",
                    "properties": {
                        "ids": {"type": "array", "items": {"type": "string"}}
                    },
                    "required": ["ids"]
                }
            },
            {
                "name": "query_specification",
                "description": "检索工程规范条文",
                "parameters": {
                    "type": "object",
                    "properties": {
                        "standard_id": {"type": "string"},
                        "keyword": {"type": "string"}
                    },
                    "required": ["standard_id", "keyword"]
                }
            }
        ]

    def execute(self, tool_name: str, params: dict) -> dict:
        """执行工具调用，返回确定性结果"""
        self.action_log.append({"tool": tool_name, "params": params, "valid": True})

        if tool_name == "query_entity":
            entity = self.entities.get(params["id"])
            if entity:
                return {"success": True, "data": entity}
            self.action_log[-1]["valid"] = False
            return {"success": False, "error": f"Entity {params['id']} not found"}

        elif tool_name == "modify_property":
            entity = self.entities.get(params["id"])
            if not entity:
                self.action_log[-1]["valid"] = False
                return {"success": False, "error": "Entity not found"}
            prop = params["property"]
            value = params["value"]
            # 检查约束
            constraint_key = f"{params['id']}.{prop}"
            if constraint_key in self.constraints:
                c = self.constraints[constraint_key]
                if value < c.get("min", float("-inf")) or value > c.get("max", float("inf")):
                    self.action_log[-1]["valid"] = False
                    return {"success": False, "error": f"Value {value} violates constraint {c}"}
            entity[prop] = value
            # 重新计算碰撞
            self._recalculate_collisions()
            return {"success": True, "message": f"Set {params['id']}.{prop} = {value}"}

        elif tool_name == "check_collision":
            results = []
            for pair in self.collisions:
                if set(params["ids"]) & set(pair):
                    results.append(pair)
            return {"collision_count": len(results), "pairs": results}

        elif tool_name == "query_specification":
            return self._mock_specification(params["standard_id"], params["keyword"])

        self.action_log[-1]["valid"] = False
        return {"success": False, "error": f"Unknown tool: {tool_name}"}

    def _recalculate_collisions(self):
        """根据当前实体状态重新判断碰撞"""
        remaining = []
        for pair in self.collisions:
            e1 = self.entities.get(pair[0])
            e2 = self.entities.get(pair[1])
            if e1 and e2:
                clearance = self.constraints.get("clearance_min", 0.05)
                if self._has_collision(e1, e2, clearance):
                    remaining.append(pair)
        self.collisions = remaining

    def _has_collision(self, e1: dict, e2: dict, clearance: float) -> bool:
        """简化碰撞检测：基于标高和尺寸判断是否重叠"""
        elev1 = e1.get("elevation", 0)
        elev2 = e2.get("elevation", 0)
        thick1 = e1.get("thickness", 0) + e1.get("diameter", 0)
        thick2 = e2.get("thickness", 0) + e2.get("diameter", 0)
        gap = abs(elev1 - elev2) - (thick1 + thick2) / 2
        return gap < clearance

    def _mock_specification(self, standard_id: str, keyword: str) -> dict:
        """模拟规范检索（预设的规范条文片段）"""
        specs = {
            "GB50108": {
                "防水": "地下工程防水等级不应低于二级，防水层厚度不小于1.5mm",
                "净高": "地下室净高不应低于2.4m，设备管线区域不低于2.2m",
            },
            "GB50204": {
                "混凝土": "C30及以上混凝土结构，保护层厚度不小于25mm",
                "钢筋": "受力钢筋间距不应大于200mm",
            },
            "GB50010": {
                "变更": "混凝土等级变更需重新验算承载力",
                "材料": "材料代换应满足等强度或等刚度原则",
            },
        }
        std = specs.get(standard_id, {})
        for key, content in std.items():
            if keyword in key or key in keyword:
                return {"found": True, "standard": standard_id, "content": content}
        return {"found": False, "message": f"No match for '{keyword}' in {standard_id}"}

    def compute_metrics(self) -> dict:
        """计算论文三个核心指标"""
        total_actions = len(self.action_log)
        valid_actions = sum(1 for a in self.action_log if a["valid"])
        remaining_collisions = len(self.collisions)
        resolved = self.initial_collision_count - remaining_collisions

        return {
            "tool_accuracy": valid_actions / max(total_actions, 1),
            "task_completed": 1.0 if remaining_collisions == 0 else 0.0,
            "collision_resolution_rate": resolved / max(self.initial_collision_count, 1),
            "num_steps": total_actions,
            "num_valid_steps": valid_actions,
            "initial_collisions": self.initial_collision_count,
            "remaining_collisions": remaining_collisions,
        }
```

---

## 6. ACE Playbook实现

补充设计文档：
参见 `grpo_ace/ace_outer_service_design.md`，其中整理了适合当前 IFC 项目的 `ACE 外层服务流程图` 与 `参数表（推荐值 + 可调范围）`，可与本指南中的 GRPO 与 ACE 实验说明配套使用。

### 6.1 简化版Playbook

论文验证不需要完整的 ACE 工程，需要的是核心机制可运行：

```python
# ace/playbook.py

import json
from datetime import datetime
from sentence_transformers import SentenceTransformer
import numpy as np


class Playbook:
    """
    ACE 程序化记忆 —— 简化版。
    对应论文中层的"双态记忆库"和"自驱动策展循环"。
    """
    def __init__(self, path: str = "playbook.json"):
        self.path = path
        self.bullets = []       # [{id, content, helpful, harmful, embedding}]
        self.embedder = SentenceTransformer("all-MiniLM-L6-v2")
        self._load()

    def _load(self):
        try:
            with open(self.path) as f:
                data = json.load(f)
                self.bullets = data.get("bullets", [])
        except FileNotFoundError:
            self.bullets = []

    def save(self):
        # 保存时去掉 embedding（不可JSON序列化）
        saveable = []
        for b in self.bullets:
            s = {k: v for k, v in b.items() if k != "embedding"}
            saveable.append(s)
        with open(self.path, "w") as f:
            json.dump({"bullets": saveable, "count": len(saveable)}, f, indent=2, ensure_ascii=False)

    def retrieve(self, query: str, top_k: int = 3) -> str:
        """检索与当前任务最相关的经验条目（论文中Generator读取Playbook）"""
        if not self.bullets:
            return "(Playbook为空，暂无经验)"
        query_emb = self.embedder.encode(query)
        scored = []
        for b in self.bullets:
            if "embedding" not in b:
                b["embedding"] = self.embedder.encode(b["content"])
            sim = np.dot(query_emb, b["embedding"]) / (
                np.linalg.norm(query_emb) * np.linalg.norm(b["embedding"]) + 1e-8
            )
            scored.append((sim, b))
        scored.sort(key=lambda x: -x[0])
        results = scored[:top_k]
        lines = [f"- [置信度:{b['helpful']}/{b['harmful']}] {b['content']}" for _, b in results]
        return "\n".join(lines)

    def add_reflection(self, content: str, helpful: int = 1, harmful: int = 0):
        """Reflector 写入新条目"""
        bullet = {
            "id": f"reflection-{len(self.bullets):05d}",
            "content": content,
            "helpful": helpful,
            "harmful": harmful,
            "created_at": datetime.now().isoformat(),
        }
        self.bullets.append(bullet)

    def curate(self, similarity_threshold: float = 0.85):
        """
        Curator：语义去重 + 低质量剪枝。
        论文描述：确定性的非LLM算法进行语义去重。
        """
        if len(self.bullets) < 2:
            return
        # 1. 计算所有 embedding
        for b in self.bullets:
            if "embedding" not in b:
                b["embedding"] = self.embedder.encode(b["content"])
        # 2. 语义去重：合并相似度 > threshold 的条目
        to_remove = set()
        for i in range(len(self.bullets)):
            if i in to_remove:
                continue
            for j in range(i + 1, len(self.bullets)):
                if j in to_remove:
                    continue
                sim = np.dot(self.bullets[i]["embedding"], self.bullets[j]["embedding"]) / (
                    np.linalg.norm(self.bullets[i]["embedding"]) *
                    np.linalg.norm(self.bullets[j]["embedding"]) + 1e-8
                )
                if sim > similarity_threshold:
                    # 保留 helpful 更高的
                    if self.bullets[j]["helpful"] > self.bullets[i]["helpful"]:
                        to_remove.add(i)
                    else:
                        to_remove.add(j)
        # 3. 剪枝：移除 harmful > helpful 的条目
        for idx, b in enumerate(self.bullets):
            if b["harmful"] > b["helpful"]:
                to_remove.add(idx)
        self.bullets = [b for idx, b in enumerate(self.bullets) if idx not in to_remove]
```

### 6.2 Reflector（从GRPO轨迹提取经验）

```python
# ace/reflector.py

def extract_insights(best_traj: list, worst_traj: list, model, tokenizer) -> list:
    """
    论文核心协同点：GRPO高优势轨迹 → Reflector → Playbook。
    用 Qwen3-14B 自身做 Reflector。
    """
    prompt = f"""你是一个建筑工程领域的反思分析器。
对比以下两条决策轨迹，提取1-3条可复用的操作规则。

## 成功轨迹（高奖励）
{format_trajectory(best_traj)}

## 失败轨迹（低奖励）
{format_trajectory(worst_traj)}

## 要求
- 每条规则必须具体、可执行
- 用"当...时，应该..."的格式
- 关注工具调用顺序、参数选择、约束检查等操作细节

输出格式（JSON数组）：
[{{"content": "规则内容", "type": "success_pattern|failure_pattern"}}]
"""
    # 用当前模型生成（或用一个冻结的副本）
    output = model.generate(prompt)
    insights = parse_json(output)
    return insights
```

---

## 7. Reward Function设计

```python
# reward/ifc_reward.py

def compute_reward(trajectory: list, env) -> float:
    """
    综合奖励函数。
    对应论文中"生成的硬性结果直接转换为供强化学习计算回报的数值反馈"。
    """
    metrics = env.compute_metrics()

    # 加权组合
    reward = (
        0.25 * metrics["tool_accuracy"]           # 工具调用准确率
      + 0.35 * metrics["task_completed"]           # 多步完成率
      + 0.25 * metrics["collision_resolution_rate"] # 碰撞消解率
      + 0.15 * _efficiency_bonus(metrics["num_steps"])  # 效率奖励
    )
    return reward


def _efficiency_bonus(num_steps: int) -> float:
    """越少步骤完成越好，但不能低于最小合理步数"""
    if num_steps <= 3:
        return 1.0
    elif num_steps <= 6:
        return 0.8
    elif num_steps <= 10:
        return 0.5
    else:
        return 0.2


def compute_reward_per_step(trajectory: list, env) -> list:
    """
    步骤级奖励（用于 GiGPO 变体）。
    每个 tool call 单独计算即时奖励。
    """
    step_rewards = []
    for action in env.action_log:
        if action["valid"]:
            step_rewards.append(0.1)   # 有效调用得小奖励
        else:
            step_rewards.append(-0.1)  # 无效调用扣分
    # 最后一步额外加任务完成奖励
    if env.compute_metrics()["task_completed"]:
        step_rewards[-1] += 1.0
    return step_rewards
```

---

## 8. verl GRPO训练

### 8.1 训练配置

```yaml
# configs/grpo_train.yaml

model:
  name_or_path: Qwen/Qwen3-14B-Instruct
  dtype: bfloat16
  lora:
    enabled: true
    r: 32
    alpha: 64
    target_modules: ["q_proj", "k_proj", "v_proj", "o_proj"]
    dropout: 0.05

rollout:
  engine: vllm
  tensor_parallel_size: 1              # 单卡
  agent:
    agent_loop_class: verl.experimental.agent_loop.ToolAgentLoop
    tool_config_path: configs/tool_config.yaml
    max_user_turns: 8                  # 最多8轮tool调用
    max_parallel_calls: 4

algorithm:
  name: grpo
  group_size: 4                        # 每个场景采样4条轨迹
  clip_range: 0.2                      # 论文公式中的 ε
  kl_coeff: 0.01                       # 论文公式中的 β
  temperature: 0.7                     # 采样温度

training:
  num_epochs: 3
  micro_batch_size: 1
  gradient_accumulation_steps: 4
  learning_rate: 5e-5
  warmup_ratio: 0.1
  max_grad_norm: 1.0
  logging_steps: 10
  save_steps: 100
  eval_steps: 50

data:
  train_path: data/scenarios/train.jsonl
  eval_path: data/scenarios/eval.jsonl
```

### 8.2 工具配置

```yaml
# configs/tool_config.yaml

tools:
  - name: query_entity
    description: "查询IFC构件的属性、几何和拓扑关系"
    parameters:
      id:
        type: string
        description: "构件ID（如 slab_2847, pipe_5923）"

  - name: modify_property
    description: "修改IFC构件的某个属性值"
    parameters:
      id:
        type: string
        description: "构件ID"
      property:
        type: string
        description: "属性名称（如 elevation, thickness, material）"
      value:
        type: number
        description: "新的属性值"

  - name: check_collision
    description: "检测指定构件之间是否存在碰撞"
    parameters:
      ids:
        type: array
        items:
          type: string
        description: "要检测的构件ID列表"

  - name: query_specification
    description: "检索工程规范条文（如GB50204、GB50108等）"
    parameters:
      standard_id:
        type: string
        description: "规范编号"
      keyword:
        type: string
        description: "检索关键词"

  - name: query_playbook
    description: "从策略运行手册中检索相关操作经验"
    parameters:
      query:
        type: string
        description: "检索内容描述"
```

### 8.3 主训练脚本

```python
# train/train_grpo_ace.py

"""
GRPO+ACE 融合训练 —— 本文方法。

训练流程：
1. 对每个 scenario 用当前策略采样 G 条 trajectory
2. 对每条 trajectory 计算 reward
3. GRPO 组内标准化，计算相对优势，更新策略
4. ACE 协同：从高/低优势轨迹提取经验，更新 Playbook
5. 下一个 scenario 的 rollout 会读取更新后的 Playbook
"""

import json
import torch
from pathlib import Path

# verl 组件
from verl import GRPOTrainer
from verl.experimental.agent_loop import ToolAgentLoop

# 本项目组件
from env.simulated_ifc import SimulatedIFCEnv
from ace.playbook import Playbook
from ace.reflector import extract_insights
from reward.ifc_reward import compute_reward


def build_system_prompt(playbook: Playbook, scenario: dict) -> str:
    """构建 system prompt，注入 ACE Playbook 的相关经验（s05 Layer 1）"""
    playbook_context = playbook.retrieve(scenario["query"], top_k=3)
    return f"""你是一个数字交付智能决策体。你的任务是通过工具调用解决BIM构件的冲突和合规问题。

## 可用工具
- query_entity: 查询构件属性
- modify_property: 修改构件属性
- check_collision: 检测碰撞
- query_specification: 检索规范条文
- query_playbook: 检索历史操作经验

## 决策流程
1. 先查询相关构件的当前状态
2. 检索适用的工程规范
3. 分析问题并制定修改方案
4. 执行修改
5. 验证修改结果（检查碰撞是否消除）

## 历史操作经验
{playbook_context}

## 约束
- 所有修改必须满足规范要求
- 修改后必须验证碰撞是否消除
- 尽量用最少的步骤完成任务"""


def train_step(model, scenarios_batch, playbook, group_size=4):
    """单个训练步骤"""
    all_trajectories = []
    all_rewards = []

    for scenario in scenarios_batch:
        group_trajs = []
        group_rewards = []

        for g in range(group_size):
            # 每条轨迹用独立的 env 实例（s04模式：独立messages[]）
            env = SimulatedIFCEnv(scenario)
            system_prompt = build_system_prompt(playbook, scenario)

            # Rollout: ToolAgentLoop 内部执行 while 循环
            trajectory = rollout_one(model, system_prompt, scenario["query"], env)

            reward = compute_reward(trajectory, env)
            group_trajs.append(trajectory)
            group_rewards.append(reward)

        all_trajectories.append(group_trajs)
        all_rewards.append(group_rewards)

        # ---- ACE 协同：高优势轨迹 → Reflector → Playbook ----
        best_idx = max(range(group_size), key=lambda i: group_rewards[i])
        worst_idx = min(range(group_size), key=lambda i: group_rewards[i])
        reward_gap = group_rewards[best_idx] - group_rewards[worst_idx]

        if reward_gap > 0.1:  # 只有差异足够大时才提取经验
            insights = extract_insights(
                group_trajs[best_idx], group_trajs[worst_idx], model, tokenizer=None
            )
            for insight in insights:
                helpful = 1 if insight["type"] == "success_pattern" else 0
                harmful = 1 if insight["type"] == "failure_pattern" else 0
                playbook.add_reflection(insight["content"], helpful, harmful)

    # GRPO 梯度更新
    grpo_update(model, all_trajectories, all_rewards)

    return all_rewards


def main():
    # 加载数据
    scenarios = load_jsonl("data/scenarios/train.jsonl")
    playbook = Playbook("outputs/playbook.json")

    # 训练循环
    for epoch in range(3):
        epoch_rewards = []
        for batch in batch_scenarios(scenarios, batch_size=4):
            rewards = train_step(model, batch, playbook)
            epoch_rewards.extend(rewards)

        # 每个 epoch 做一次 Playbook 策展（去重+剪枝）
        playbook.curate(similarity_threshold=0.85)
        playbook.save()

        # 记录日志
        avg_reward = sum(sum(r) for r in epoch_rewards) / sum(len(r) for r in epoch_rewards)
        log(f"Epoch {epoch}: avg_reward={avg_reward:.4f}, playbook_size={len(playbook.bullets)}")

        # 评估
        eval_metrics = evaluate(model, "data/scenarios/eval.jsonl", playbook)
        log(f"Eval: {eval_metrics}")

    # 保存最终模型
    save_model(model, "outputs/checkpoints/grpo_ace_final")
```

### 8.4 训练启动命令

```bash
# 单卡训练
python train/train_grpo_ace.py \
    --config configs/grpo_train.yaml \
    --output_dir outputs/grpo_ace/

# 如果使用 verl 的分布式训练
torchrun --nproc_per_node=1 train/train_grpo_ace.py \
    --config configs/grpo_train.yaml

# 监控训练（可选）
wandb login
# 在 config 中添加 wandb 配置
```

---

## 9. 五组基线实验

### 9.1 SFT 基线

```bash
python train/train_sft.py \
    --model Qwen/Qwen3-14B-Instruct \
    --data data/sft/expert_traces.jsonl \
    --lora_r 32 \
    --epochs 3 \
    --output_dir outputs/sft/
```

训练数据：用 optimal_actions 构造的专家轨迹。

### 9.2 DPO 基线

```bash
python train/train_dpo.py \
    --model Qwen/Qwen3-14B-Instruct \
    --data data/dpo/preference_pairs.jsonl \
    --lora_r 32 \
    --beta 0.1 \
    --output_dir outputs/dpo/
```

训练数据：用 GRPO-only 跑出的高/低奖励轨迹对构造偏好数据。

### 9.3 PPO 基线

```bash
python train/train_ppo.py \
    --model Qwen/Qwen3-14B-Instruct \
    --reward_model reward/ifc_reward.py \
    --lora_r 32 \
    --output_dir outputs/ppo/
```

注意：PPO 需要额外的 Critic 网络，显存占用约为 GRPO 的 2 倍。

### 9.4 GRPO-only 基线（消融实验用）

```bash
python train/train_grpo_only.py \
    --config configs/baselines/grpo_only.yaml \
    --output_dir outputs/grpo_only/
```

和主实验的唯一区别：**system prompt 中不注入 Playbook 经验，不执行 ACE 更新。**

### 9.5 ACE-only 基线（消融实验用）

```bash
python train/train_ace_only.py \
    --model Qwen/Qwen3-14B-Instruct \
    --output_dir outputs/ace_only/
```

模型权重冻结，不做梯度更新。只通过 ACE 积累经验改善上下文。
对应论文引用的 Training-Free GRPO 思路。

---

## 10. 消融实验

### 10.1 消融设计

| 实验组 | GRPO | ACE | 验证的假设 |
|--------|------|-----|-----------|
| Full (GRPO+ACE) | ✓ | ✓ | 完整模型 |
| w/o ACE (GRPO-only) | ✓ | × | ACE的贡献 |
| w/o GRPO (ACE-only) | × | ✓ | GRPO的贡献 |
| w/o Curator | ✓ | ✓(无去重) | Curator去重的贡献 |
| w/o Reflector | ✓ | ✓(随机写入) | Reflector提炼的贡献 |

### 10.2 分域消融

对每种场景类型单独报告指标：

```
| 场景类型 | GRPO+ACE | GRPO-only | ACE-only | SFT |
|---------|----------|-----------|----------|-----|
| collision_resolution | | | | |
| change_order | | | | |
| spec_compliance | | | | |
| spatial_arrangement | | | | |
| multi_discipline | | | | |
```

这直接产出 `tab_domain_ablation.tex` 和 `fig_domain_radar.tex`。

---

## 11. 数据收集与指标计算

### 11.1 训练日志格式

每个训练步骤记录：

```json
{
  "step": 100,
  "epoch": 1,
  "avg_reward": 0.65,
  "avg_tool_accuracy": 0.82,
  "avg_completion_rate": 0.55,
  "avg_collision_resolution": 0.70,
  "grpo_advantage_mean": 0.12,
  "grpo_advantage_std": 0.34,
  "kl_divergence": 0.008,
  "policy_loss": -0.023,
  "playbook_size": 47,
  "learning_rate": 4.5e-5
}
```

### 11.2 评估脚本

```python
# eval/evaluate.py

def evaluate(model, test_path: str, playbook=None) -> dict:
    """在测试集上评估模型，收集三个核心指标"""
    scenarios = load_jsonl(test_path)
    results = []

    for scenario in scenarios:
        env = SimulatedIFCEnv(scenario)

        if playbook:
            system_prompt = build_system_prompt(playbook, scenario)
        else:
            system_prompt = build_system_prompt_no_ace(scenario)

        # 评估时不采样多条，只跑一条（temperature=0, greedy）
        trajectory = rollout_one(model, system_prompt, scenario["query"], env,
                                  temperature=0.0)
        metrics = env.compute_metrics()
        metrics["scenario_id"] = scenario["id"]
        metrics["scenario_type"] = scenario["type"]
        metrics["difficulty"] = scenario["difficulty"]
        results.append(metrics)

    # 汇总
    summary = {
        "tool_accuracy": mean([r["tool_accuracy"] for r in results]),
        "completion_rate": mean([r["task_completed"] for r in results]),
        "collision_resolution": mean([r["collision_resolution_rate"] for r in results]),
        "avg_steps": mean([r["num_steps"] for r in results]),
    }

    # 分域统计
    for stype in ["collision_resolution", "change_order", "spec_compliance",
                   "spatial_arrangement", "multi_discipline"]:
        subset = [r for r in results if r["scenario_type"] == stype]
        if subset:
            summary[f"{stype}_accuracy"] = mean([r["tool_accuracy"] for r in subset])
            summary[f"{stype}_completion"] = mean([r["task_completed"] for r in subset])
            summary[f"{stype}_collision"] = mean([r["collision_resolution_rate"] for r in subset])

    return summary, results
```

### 11.3 全部实验的批量评估

```bash
# eval/run_all_eval.sh

#!/bin/bash
METHODS=("sft" "dpo" "ppo" "grpo_only" "ace_only" "grpo_ace")

for method in "${METHODS[@]}"; do
    echo "Evaluating: $method"
    python eval/evaluate.py \
        --model outputs/${method}/checkpoint-final \
        --test_data data/scenarios/test.jsonl \
        --output outputs/results/${method}_results.json \
        --playbook outputs/${method}/playbook.json  # ACE方法才有
done

# 汇总所有结果
python eval/collect_metrics.py \
    --results_dir outputs/results/ \
    --output outputs/results/summary.csv
```

### 11.4 收集的完整数据清单

```
outputs/
├── results/
│   ├── sft_results.json             # SFT 逐条评估
│   ├── dpo_results.json             # DPO 逐条评估
│   ├── ppo_results.json             # PPO 逐条评估
│   ├── grpo_only_results.json       # GRPO-only 逐条评估
│   ├── ace_only_results.json        # ACE-only 逐条评估
│   ├── grpo_ace_results.json        # GRPO+ACE 逐条评估
│   ├── summary.csv                  # 汇总对比表
│   ├── ablation.csv                 # 消融实验表
│   └── domain_breakdown.csv         # 分域统计表
├── logs/
│   ├── grpo_ace_training.jsonl      # 训练曲线数据
│   ├── grpo_only_training.jsonl
│   └── ...
└── playbook.json                    # 最终 Playbook 快照
```

---

## 12. 论文图表产出

### 12.1 从实验数据到论文图表的映射

```python
# eval/collect_metrics.py

import pandas as pd
import matplotlib.pyplot as plt
import numpy as np


def generate_all_figures(results_dir: str, output_dir: str):
    """一键生成所有论文图表"""

    # ---- fig_training_core: 训练曲线 ----
    methods = ["sft", "ppo", "dpo", "grpo_only", "grpo_ace"]
    plt.figure(figsize=(10, 6))
    for method in methods:
        log = load_training_log(f"{results_dir}/../logs/{method}_training.jsonl")
        plt.plot(log["step"], log["avg_reward"], label=method)
    plt.xlabel("Training Steps")
    plt.ylabel("Average Reward")
    plt.legend()
    plt.savefig(f"{output_dir}/training_curve.pdf")

    # ---- fig_task_metrics: 三指标柱状图 ----
    summary = pd.read_csv(f"{results_dir}/summary.csv")
    metrics = ["tool_accuracy", "completion_rate", "collision_resolution"]
    # 分组柱状图
    ...

    # ---- fig_grpo_stats: GRPO组内优势分布 ----
    grpo_log = load_training_log(f"{results_dir}/../logs/grpo_ace_training.jsonl")
    plt.hist(grpo_log["grpo_advantage"], bins=50)
    ...

    # ---- fig_ablation_bar: 消融实验 ----
    ablation = pd.read_csv(f"{results_dir}/ablation.csv")
    ...

    # ---- fig_domain_radar: 分域雷达图 ----
    domain = pd.read_csv(f"{results_dir}/domain_breakdown.csv")
    ...
```

### 12.2 论文表格对应关系

| 论文表格文件 | 数据来源 | 内容 |
|---|---|---|
| `tab_training_metrics.tex` | `summary.csv` | 6种方法 × 3个指标 + 平均步数 |
| `tab_ablation.tex` | `ablation.csv` | Full / w/o ACE / w/o GRPO / w/o Curator / w/o Reflector |
| `tab_domain_ablation.tex` | `domain_breakdown.csv` | 5种场景类型 × 4种方法 × 3个指标 |

### 12.3 预期结果模式

如果假设成立，数据应呈现：

```
指标排序（从高到低）：
  GRPO+ACE > GRPO-only > PPO > DPO ≈ ACE-only > SFT

消融实验：
  Full > w/o ACE    → 证明 ACE 有贡献
  Full > w/o GRPO   → 证明 GRPO 有贡献
  Full > w/o Curator → 证明去重剪枝有贡献

分域表现：
  GRPO+ACE 在 multi_discipline（跨专业）场景优势最大
  → 因为跨专业任务最需要经验积累（ACE）+ 多路径探索（GRPO）
```

---

## 附录：关键命令速查

```bash
# 1. 环境准备
conda create -n grpo_ace python=3.10 && conda activate grpo_ace
pip install verl vllm torch transformers peft sentence-transformers

# 2. 数据准备
python data/generate_scenarios.py --output data/scenarios/ --count 100

# 3. 训练（按顺序）
python train/train_sft.py          --output_dir outputs/sft/
python train/train_dpo.py          --output_dir outputs/dpo/
python train/train_ppo.py          --output_dir outputs/ppo/
python train/train_grpo_only.py    --output_dir outputs/grpo_only/
python train/train_ace_only.py     --output_dir outputs/ace_only/
python train/train_grpo_ace.py     --output_dir outputs/grpo_ace/

# 4. 评估
bash eval/run_all_eval.sh

# 5. 出图
python eval/collect_metrics.py --results_dir outputs/results/ --figures_dir outputs/figures/

# 6. 复制到论文目录
cp outputs/figures/*.pdf ../paper_gra/figures/
cp outputs/results/summary.csv ../paper_gra/data/
```
