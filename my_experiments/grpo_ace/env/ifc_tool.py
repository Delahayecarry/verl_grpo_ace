"""
IFC Tool —— verl BaseTool 实现。
将 SimulatedIFCEnv 封装为 verl 多轮 tool calling 接口。
每个 trajectory 对应一个独立的 env 实例。
"""

import json
import logging
import os
from typing import Any, Optional
from uuid import uuid4

from verl.tools.base_tool import BaseTool
from verl.tools.schemas import OpenAIFunctionToolSchema, ToolResponse
from verl.utils.rollout_trace import rollout_trace_op

logger = logging.getLogger(__name__)
logger.setLevel(os.getenv("VERL_LOGGING_LEVEL", "WARN"))


class IFCTool(BaseTool):
    """
    IFC数字交付多工具封装。
    一个 IFCTool 实例管理所有4个工具（query_entity, modify_property,
    check_collision, query_specification），通过 tool_name 分发。

    verl 框架中每个 tool schema 对应一个 BaseTool 实例，
    但我们用一个 "分发器" 模式处理多工具：
    在 tool_config.yaml 中注册多个 IFCTool 实例，name 不同但 class 相同。
    """

    def __init__(self, config: dict, tool_schema: OpenAIFunctionToolSchema):
        super().__init__(config, tool_schema)
        self._instances: dict[str, dict] = {}

    def get_openai_tool_schema(self) -> OpenAIFunctionToolSchema:
        return self.tool_schema

    async def create(
        self, instance_id: Optional[str] = None, **kwargs
    ) -> tuple[str, ToolResponse]:
        if instance_id is None:
            instance_id = str(uuid4())

        # 从 create_kwargs 获取场景数据
        create_kwargs = kwargs.get("create_kwargs", {})
        scenario = create_kwargs.get("scenario", {})

        # 懒导入避免循环依赖
        self._instances[instance_id] = {
            "scenario": scenario,
        }

        return instance_id, ToolResponse()

    @rollout_trace_op
    async def execute(
        self, instance_id: str, parameters: dict[str, Any], **kwargs
    ) -> tuple[ToolResponse, float, dict]:
        inst = self._instances.get(instance_id)
        if inst is None:
            return ToolResponse(text="Error: environment not initialized"), -0.1, {}

        scenario = inst.get("scenario", {})
        agent_data = kwargs.get("agent_data")
        env = self._get_env(agent_data=agent_data, scenario=scenario)
        if env is None:
            return ToolResponse(text="Error: environment not initialized"), -0.1, {}

        tool_name = self.name  # verl 按 tool schema name 分发

        result = env.execute(tool_name, parameters)
        metrics = env.compute_metrics()
        total_reward = (
            0.25 * metrics["tool_accuracy"]
            + 0.35 * metrics["task_completed"]
            + 0.25 * metrics["collision_resolution_rate"]
            + 0.15 * _efficiency_bonus(metrics["num_steps"])
        )

        if agent_data is not None:
            trajectory = agent_data.extra_fields.setdefault("ifc_trajectory", [])
            trajectory.append(
                {
                    "tool": tool_name,
                    "params": parameters,
                    "result": result,
                    "valid": env.action_log[-1]["valid"] if env.action_log else False,
                }
            )
            agent_data.extra_fields["ifc_scenario_id"] = env.scenario_id
            agent_data.extra_fields["ifc_metrics"] = metrics
            agent_data.extra_fields["ifc_reward"] = total_reward

        # 步骤级奖励
        step_reward = 0.0
        if env.action_log and env.action_log[-1]["valid"]:
            step_reward = 0.05
        else:
            step_reward = -0.05

        return (
            ToolResponse(text=json.dumps(result, ensure_ascii=False)),
            step_reward,
            {
                "tool_name": tool_name,
                "valid": env.action_log[-1]["valid"] if env.action_log else False,
                "metrics": metrics,
                "reward": total_reward,
            },
        )

    async def calc_reward(self, instance_id: str, **kwargs) -> float:
        inst = self._instances.get(instance_id)
        agent_data = kwargs.get("agent_data")
        scenario = inst.get("scenario", {}) if inst else {}
        env = self._get_env(agent_data=agent_data, scenario=scenario)
        if env is None:
            return 0.0

        metrics = env.compute_metrics()

        reward = (
            0.25 * metrics["tool_accuracy"]
            + 0.35 * metrics["task_completed"]
            + 0.25 * metrics["collision_resolution_rate"]
            + 0.15 * _efficiency_bonus(metrics["num_steps"])
        )
        return reward

    async def release(self, instance_id: str, **kwargs) -> None:
        self._instances.pop(instance_id, None)

    def _get_env(self, agent_data: Any, scenario: dict | None):
        if agent_data is None:
            return None

        env = getattr(agent_data, "_ifc_env", None)
        if env is not None:
            return env

        if not scenario:
            return None

        from my_experiments.grpo_ace.env.simulated_ifc import SimulatedIFCEnv

        env = SimulatedIFCEnv(scenario)
        setattr(agent_data, "_ifc_env", env)
        agent_data.extra_fields.setdefault("ifc_trajectory", [])
        agent_data.extra_fields["ifc_scenario_id"] = env.scenario_id
        return env


def _efficiency_bonus(num_steps: int) -> float:
    if num_steps <= 3:
        return 1.0
    elif num_steps <= 6:
        return 0.8
    elif num_steps <= 10:
        return 0.5
    else:
        return 0.2
