"""
模拟IFC操作环境。
不需要真实IFC文件，用结构化字典模拟构件及其关系。
提供确定性反馈，保证实验可复现。
"""

import copy


class SimulatedIFCEnv:
    def __init__(self, scenario: dict):
        self.scenario_id = scenario.get("id", "unknown")
        self.scenario_type = scenario.get("type", "unknown")
        self.entities = copy.deepcopy(scenario["entities"])
        self.collisions = list(scenario.get("collisions", []))
        self.constraints = scenario.get("constraints", {})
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
                    "properties": {
                        "id": {"type": "string", "description": "构件ID"}
                    },
                    "required": ["id"],
                },
            },
            {
                "name": "modify_property",
                "description": "修改IFC构件的某个属性值",
                "parameters": {
                    "type": "object",
                    "properties": {
                        "id": {"type": "string"},
                        "property": {"type": "string"},
                        "value": {"type": "number"},
                    },
                    "required": ["id", "property", "value"],
                },
            },
            {
                "name": "check_collision",
                "description": "检测指定构件之间是否存在碰撞",
                "parameters": {
                    "type": "object",
                    "properties": {
                        "ids": {
                            "type": "array",
                            "items": {"type": "string"},
                        }
                    },
                    "required": ["ids"],
                },
            },
            {
                "name": "query_specification",
                "description": "检索工程规范条文",
                "parameters": {
                    "type": "object",
                    "properties": {
                        "standard_id": {"type": "string"},
                        "keyword": {"type": "string"},
                    },
                    "required": ["standard_id", "keyword"],
                },
            },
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
            constraint_key = f"{params['id']}.{prop}"
            if constraint_key in self.constraints:
                c = self.constraints[constraint_key]
                if value < c.get("min", float("-inf")) or value > c.get(
                    "max", float("inf")
                ):
                    self.action_log[-1]["valid"] = False
                    return {
                        "success": False,
                        "error": f"Value {value} violates constraint {c}",
                    }
            entity[prop] = value
            self._recalculate_collisions()
            return {"success": True, "message": f"Set {params['id']}.{prop} = {value}"}

        elif tool_name == "check_collision":
            ids_set = set(params["ids"])
            results = []
            for pair in self.collisions:
                if ids_set & set(pair):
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
        """模拟规范检索"""
        specs = {
            "GB50108": {
                "防水": "地下工程防水等级不应低于二级，防水层厚度不小于1.5mm",
                "净高": "地下室净高不应低于2.4m，设备管线区域不低于2.2m",
                "管线": "管线穿越防水层应设置防水套管，套管应高出地面不小于50mm",
                "间距": "管线间距不应小于50mm，管线与墙体间距不小于30mm",
            },
            "GB50204": {
                "混凝土": "C30及以上混凝土结构，保护层厚度不小于25mm",
                "钢筋": "受力钢筋间距不应大于200mm",
                "模板": "模板支撑系统应进行专项施工方案设计",
                "浇筑": "混凝土浇筑应连续进行，间歇时间不应超过规定",
            },
            "GB50010": {
                "变更": "混凝土等级变更需重新验算承载力",
                "材料": "材料代换应满足等强度或等刚度原则",
                "承载力": "结构构件承载力计算应考虑荷载组合效应",
                "裂缝": "裂缝宽度限值不应超过0.3mm",
            },
            "GB50016": {
                "防火": "建筑防火间距不应小于规范要求",
                "疏散": "疏散通道宽度不应小于1.1m",
                "耐火": "耐火等级应根据建筑高度和使用功能确定",
            },
            "GB50243": {
                "风管": "风管安装标高应满足设计要求，偏差不超过±10mm",
                "支架": "风管支架间距不应大于3m",
                "保温": "风管保温层厚度应符合设计要求",
            },
            "GB50242": {
                "给排水": "给水管道试压应满足设计压力的1.5倍",
                "坡度": "排水管道坡度不应小于设计要求",
                "管径": "管径选择应根据流量计算确定",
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
            "collision_resolution_rate": resolved
            / max(self.initial_collision_count, 1),
            "num_steps": total_actions,
            "num_valid_steps": valid_actions,
            "initial_collisions": self.initial_collision_count,
            "remaining_collisions": remaining_collisions,
        }

    def reset(self, scenario: dict):
        """用新场景重置环境"""
        self.__init__(scenario)
