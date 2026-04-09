# GRPO+ACE Training for BIM Digital Delivery

基于 [verl](https://github.com/volcengine/verl) 框架的 GRPO+ACE 在线强化学习训练代码。

本仓库是论文 **"融合 GRPO 与 ACE 的数字交付智能决策体框架"** 的训练实验部分。

## 项目结构

```
my_experiments/
├── experiment_guide.md          # 完整实验指南（中文）
├── setup_env.sh                 # 一键环境配置
└── grpo_ace/
    ├── ace/                     # ACE 记忆引擎
    │   ├── playbook.py          #   Playbook 三级存储管理
    │   ├── reflector.py         #   反思器：从轨迹提取策略
    │   ├── curator.py           #   策展人：去重与置信度更新
    │   ├── retriever.py         #   检索器：注入相关经验
    │   └── prompt_builder.py    #   系统提示构建
    ├── env/                     # IFC 仿真环境
    │   ├── simulated_ifc.py     #   构件属性与碰撞检测模拟
    │   ├── ifc_tool.py          #   verl 工具接口封装
    │   └── scenarios.py         #   场景加载器
    ├── reward/
    │   └── ifc_reward.py        # 四维复合奖励函数
    ├── train/                   # 训练脚本
    │   ├── run_grpo_ace*.sh     #   GRPO+ACE 各规模配置
    │   ├── run_grpo_only.sh     #   GRPO 基线
    │   ├── train_sft.py         #   SFT 训练
    │   ├── train_dpo.py         #   DPO 训练
    │   └── merge_lora.py        #   LoRA 权重合并
    ├── eval/                    # 评估工具
    │   ├── evaluate.py          #   统一评估脚本
    │   ├── run_all_eval.sh      #   批量评估
    │   └── collect_metrics.py   #   指标汇总
    └── configs/                 # 训练配置
        ├── grpo_train.yaml      #   GRPO+ACE 主配置
        ├── ifc_tool_config.yaml #   工具定义
        └── baselines/           #   SFT/DPO/PPO/GRPO 基线配置
```

## 环境配置

```bash
# 依赖 verl 框架（https://github.com/volcengine/verl）
# 请先克隆 verl 并安装
git clone https://github.com/volcengine/verl.git
cd verl && pip install -e .

# 将本仓库放入 verl/my_experiments/ 下
# 或一键配置
bash my_experiments/setup_env.sh
```

## 训练流程

### 1. SFT 基线

```bash
python my_experiments/grpo_ace/train/train_sft.py \
    --model_name Qwen/Qwen3-4B-Instruct \
    --data_path /path/to/sft_data.jsonl \
    --output_dir outputs/sft
```

### 2. DPO 基线

```bash
python my_experiments/grpo_ace/train/train_dpo.py \
    --model_name outputs/sft/merged \
    --data_path /path/to/preference_pairs.jsonl \
    --output_dir outputs/dpo
```

### 3. GRPO + ACE 训练

```bash
export MODEL="${MODEL_ROOT}/sft_merged"
bash my_experiments/grpo_ace/train/run_grpo_ace_qwen3_4b_96gb.sh
```

### 4. 评估

```bash
export MODEL_ROOT="/path/to/models"
bash my_experiments/grpo_ace/eval/run_all_eval.sh
```

## 开源模型

| 方法 | 链接 |
|------|------|
| SFT | https://www.modelscope.cn/models/Cao121121/grpo-ace-sft |
| DPO | https://www.modelscope.cn/models/Cao121121/grpo-ace-dpo |
| GRPO | https://www.modelscope.cn/models/Cao121121/grpo-ace-grpo |
| GRPO+ACE | https://www.modelscope.cn/models/Cao121121/grpo-ace-grpoace |

> 训练与评估数据因涉及工程项目信息不予公开。

## 复合奖励函数

$$R = 0.25 \cdot R_{\text{tool}} + 0.35 \cdot R_{\text{comp}} + 0.25 \cdot R_{\text{clash}} + 0.15 \cdot R_{\text{eff}}$$

详见 `my_experiments/grpo_ace/reward/ifc_reward.py`。

## 致谢

- 训练框架：[verl](https://github.com/volcengine/verl) (ByteDance)
- 基座模型：[Qwen3-4B-Instruct](https://huggingface.co/Qwen/Qwen3-4B-Instruct)
- ACE 框架：[Agentic Context Engineering](https://arxiv.org/abs/2510.04618)

## License

Apache License 2.0
