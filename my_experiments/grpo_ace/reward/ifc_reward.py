"""
Reward函数 —— 综合奖励计算。
对应论文中"生成的硬性结果直接转换为供强化学习计算回报的数值反馈"。
"""


def _format_reward_result(
    *,
    score: float,
    tool_accuracy: float,
    task_completed: float,
    collision_resolution_rate: float,
    num_steps: int,
    num_valid_steps: int = 0,
    initial_collisions: int = 0,
    remaining_collisions: int = 0,
    tool_reward_sum: float = 0.0,
    turn_reward_sum: float = 0.0,
) -> dict:
    """Keep reward_extra_info schema stable across all samples."""
    return {
        "score": float(score),
        "tool_accuracy": float(tool_accuracy),
        "task_completed": float(task_completed),
        "collision_resolution_rate": float(collision_resolution_rate),
        "num_steps": int(num_steps),
        "num_valid_steps": int(num_valid_steps),
        "initial_collisions": int(initial_collisions),
        "remaining_collisions": int(remaining_collisions),
        "tool_reward_sum": float(tool_reward_sum),
        "turn_reward_sum": float(turn_reward_sum),
    }


def compute_reward(trajectory: list, env) -> float:
    """
    综合奖励函数。

    Args:
        trajectory: 工具调用轨迹
        env: SimulatedIFCEnv实例（已执行完毕）

    Returns:
        [0, 1] 范围的奖励值
    """
    return _reward_from_metrics(env.compute_metrics())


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


def compute_reward_per_step(trajectory: list, env) -> list[float]:
    """
    步骤级奖励（用于GiGPO变体）。
    每个tool call单独计算即时奖励。
    """
    step_rewards = []
    for action in env.action_log:
        if action["valid"]:
            step_rewards.append(0.1)
        else:
            step_rewards.append(-0.1)
    # 最后一步额外加任务完成奖励
    if step_rewards and env.compute_metrics()["task_completed"]:
        step_rewards[-1] += 1.0
    return step_rewards


def compute_reward_breakdown(env) -> dict:
    """返回奖励的详细分解，用于日志和分析"""
    metrics = env.compute_metrics()
    return {
        "tool_accuracy": metrics["tool_accuracy"],
        "tool_accuracy_weighted": 0.25 * metrics["tool_accuracy"],
        "task_completed": metrics["task_completed"],
        "task_completed_weighted": 0.35 * metrics["task_completed"],
        "collision_resolution_rate": metrics["collision_resolution_rate"],
        "collision_resolution_weighted": 0.25 * metrics["collision_resolution_rate"],
        "efficiency": _efficiency_bonus(metrics["num_steps"]),
        "efficiency_weighted": 0.15 * _efficiency_bonus(metrics["num_steps"]),
        "total_reward": compute_reward([], env),
        "num_steps": metrics["num_steps"],
        "num_valid_steps": metrics["num_valid_steps"],
        "initial_collisions": metrics["initial_collisions"],
        "remaining_collisions": metrics["remaining_collisions"],
    }


def compute_score(
    data_source: str | None,
    solution_str: str,
    ground_truth: str,
    extra_info: dict | None = None,
    **kwargs,
) -> dict:
    """verl reward bridge: read rollout-side IFC metrics and return GRPO score."""
    del data_source, solution_str, ground_truth, kwargs

    extra_info = extra_info or {}
    metrics = extra_info.get("ifc_metrics")
    tool_reward_sum = float(sum(extra_info.get("tool_rewards") or []))
    turn_reward_sum = float(sum(extra_info.get("turn_scores") or []))

    if metrics is None:
        env = extra_info.get("_ifc_env")
        if env is not None:
            metrics = env.compute_metrics()

    if metrics is None:
        num_steps = len(extra_info.get("tool_rewards") or [])
        return _format_reward_result(
            score=tool_reward_sum,
            tool_accuracy=0.0,
            task_completed=0.0,
            collision_resolution_rate=0.0,
            num_steps=num_steps,
            num_valid_steps=0,
            initial_collisions=0,
            remaining_collisions=0,
            tool_reward_sum=tool_reward_sum,
            turn_reward_sum=turn_reward_sum,
        )

    return _format_reward_result(
        score=_reward_from_metrics(metrics),
        tool_accuracy=metrics["tool_accuracy"],
        task_completed=metrics["task_completed"],
        collision_resolution_rate=metrics["collision_resolution_rate"],
        num_steps=metrics["num_steps"],
        num_valid_steps=metrics["num_valid_steps"],
        initial_collisions=metrics["initial_collisions"],
        remaining_collisions=metrics["remaining_collisions"],
        tool_reward_sum=tool_reward_sum,
        turn_reward_sum=turn_reward_sum,
    )


def _reward_from_metrics(metrics: dict) -> float:
    return (
        0.25 * metrics["tool_accuracy"]
        + 0.35 * metrics["task_completed"]
        + 0.25 * metrics["collision_resolution_rate"]
        + 0.15 * _efficiency_bonus(metrics["num_steps"])
    )
