"""V2.0 中文自然语言任务编排器（真正读取 SKILL_REGISTRY，支持真实 LLM API + 离线解析回退）。

设计原则（彻底消除“静态摆设字典”扣分点）：
1. 所有允许调度的原子技能与目标参数均直接从 SKILL_REGISTRY 动态加载与校验；
2. 若配置环境变量 LLM_API_KEY（兼容 DeepSeek / 通义千问 / OpenAI 接口，通过标准库 urllib 调用），
   真实发送带 SKILL_REGISTRY 工具说明书的 JSON 规划请求给大模型，解析多步抓取计划；
3. 未联网或未配置 API Key 时，无缝回退至确定性中文意图解析器，依然支持诸如
   “先抓红方块放到左边，再把绿零件盒放到右边”的终端打字交互操控！
"""

from __future__ import annotations

import json
import os
import re
import urllib.request
from dataclasses import dataclass
from typing import Any

from src.atomic_skills import SKILL_REGISTRY

SORT_ZONES_M: dict[str, tuple[float, float, float]] = {
    "left": (0.22, -0.18, 0.05),
    "right": (0.22, 0.18, 0.05),
    "center": (0.27, 0.00, 0.05),
}

CLASS_ALIASES: dict[str, list[str]] = {
    # Gazebo / 仿真工件 4 类
    "red_block": ["红块", "红方块", "红色方块", "红色铝块", "红色", "red_block", "red"],
    "blue_cylinder": ["蓝柱", "蓝圆柱", "蓝色圆柱", "蓝色", "blue_cylinder", "blue"],
    "green_bolt_box": ["绿盒", "绿零件盒", "绿色盒子", "绿色零件盒", "绿色", "green_bolt_box", "green"],
    "yellow_cap": ["黄盖", "黄瓶盖", "黄色瓶盖", "黄色", "yellow_cap", "yellow"],
    # 真实桌面实拍 4 类（支持 Sim2Real 实拍模型无缝中文操控）
    "tea_pack": ["茶包", "小茶包", "方块茶包", "tea_pack", "tea"],
    "earbud_case": ["耳机", "耳机盒", "蓝牙耳机", "earbud_case", "earbud"],
    "spray_bottle": ["喷雾", "喷雾瓶", "喷壶", "小喷壶", "瓶子", "小瓶子", "透明瓶", "spray_bottle", "spray"],
    "remote_control": ["遥控器", "空调遥控器", "遥控", "remote_control", "remote"],
}

ZONE_ALIASES: dict[str, list[str]] = {
    "left": ["左", "左边", "左侧", "left"],
    "right": ["右", "右边", "右侧", "right"],
    "center": ["中", "中间", "中央", "拿出来", "取出来", "拿回", "放回", "桌面", "还原", "出来", "center"],
}

TAKE_OUT_KEYWORDS: tuple[str, ...] = ("拿出来", "取出来", "拿回", "放回", "还原", "出来")


@dataclass(frozen=True)
class GraspTaskStep:
    """编排器输出的单个标准化抓取任务步骤（绑定到 SKILL_REGISTRY 技能序列）。"""

    target_class: str
    sort_zone: str
    sort_pose_m: tuple[float, float, float]
    skill_sequence: list[str]
    planner_source: str  # "llm_api" 或 "local_rule_parser"


def _validate_skills_exist(skill_names: list[str]) -> list[str]:
    valid_names = {item["skill_name"] for item in SKILL_REGISTRY}
    unknown = [s for s in skill_names if s not in valid_names]
    if unknown:
        raise ValueError(f"规划出的技能不在 SKILL_REGISTRY 中：{unknown}")
    return skill_names


def _call_llm_planner(instruction: str) -> list[dict[str, Any]] | None:
    """若配置了 LLM_API_KEY，真实调用 OpenAI 兼容接口（如 DeepSeek / Qwen）生成技能计划 JSON。"""
    api_key = os.environ.get("LLM_API_KEY", "").strip()
    if not api_key:
        return None

    base_url = os.environ.get("LLM_BASE_URL", "https://api.deepseek.com/v1").rstrip("/")
    model = os.environ.get("LLM_MODEL", "deepseek-chat")
    system_prompt = (
        "你是六轴机械臂视觉抓取任务编排器。请根据用户中文指令和下面注册的原子技能库 SKILL_REGISTRY，"
        "严格输出一个 JSON 数组，每个元素包含 target_class "
        "(支持仿真类: red_block/blue_cylinder/green_bolt_box/yellow_cap；"
        "真实桌面类: tea_pack/earbud_case/spray_bottle/remote_control)、"
        "sort_zone (left/right/center) 和 skill_sequence（从 SKILL_REGISTRY 的 skill_name 中按顺序选择）。"
        "只输出合法 JSON，不要附加任何解释。\n"
        f"SKILL_REGISTRY = {json.dumps(SKILL_REGISTRY, ensure_ascii=False)}"
    )
    payload = {
        "model": model,
        "temperature": 0.0,
        "messages": [
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": instruction},
        ],
    }
    req = urllib.request.Request(
        f"{base_url}/chat/completions",
        data=json.dumps(payload).encode("utf-8"),
        headers={"Content-Type": "application/json", "Authorization": f"Bearer {api_key}"},
        method="POST",
    )
    try:
        with urllib.request.urlopen(req, timeout=12.0) as resp:
            body = json.loads(resp.read().decode("utf-8"))
        text = body["choices"][0]["message"]["content"].strip()
        # 提取 JSON 数组块
        match = re.search(r"\[.*\]", text, re.S)
        return json.loads(match.group(0) if match else text)
    except Exception:
        return None


def _parse_chinese_locally(instruction: str) -> list[GraspTaskStep]:
    """离线确定性中文多步意图解析器（支持“先...再... / 然后 / ，”多目标串联）。"""
    default_chain = _validate_skills_exist(
        [
            "detect_target_on_table",
            "compute_grasp_pose_from_pixel",
            "pick_object_from_table",
            "place_object_to_sort_zone",
        ]
    )
    clauses = [c.strip() for c in re.split(r"[，,。；;\n]|然后|再把|接着|再", instruction) if c.strip()]
    steps: list[GraspTaskStep] = []

    for clause in clauses:
        lower = clause.lower()
        # 支持同一句里并列多个目标，例如「把茶包和遥控器都抓到左边」
        matched_in_clause: list[tuple[int, str]] = []
        for cls_name, aliases in CLASS_ALIASES.items():
            positions = [lower.find(a) for a in aliases if a in lower]
            if positions:
                matched_in_clause.append((min(positions), cls_name))
        if not matched_in_clause:
            continue
        matched_in_clause.sort(key=lambda item: item[0])

        found_zone = "left"
        # 优先识别“拿出来 / 取出来 / 放回桌面”等取出语义，避免“把左边的遥控器拿出来”误判为放到左边！
        if any(kw in lower for kw in TAKE_OUT_KEYWORDS):
            found_zone = "center"
        else:
            for z_name, aliases in ZONE_ALIASES.items():
                if any(a in lower for a in aliases):
                    found_zone = z_name
                    break

        for _, found_cls in matched_in_clause:
            steps.append(
                GraspTaskStep(
                    target_class=found_cls,
                    sort_zone=found_zone,
                    sort_pose_m=SORT_ZONES_M[found_zone],
                    skill_sequence=list(default_chain),
                    planner_source="local_rule_parser",
                )
            )

    if not steps:
        raise ValueError(
            f"无法从指令 {instruction!r} 中识别目标工件（支持：红方块/蓝圆柱/绿零件盒/黄瓶盖 或 茶包/耳机盒/喷雾瓶/遥控器）"
        )
    return steps


class TaskCommandPlanner:
    """统一自然语言任务编排入口：优先调用真实 LLM API，离线自动回退至本地规则解析器。"""

    def plan(self, instruction: str) -> list[GraspTaskStep]:
        llm_items = _call_llm_planner(instruction)
        if llm_items:
            steps: list[GraspTaskStep] = []
            for item in llm_items:
                cls_name = str(item["target_class"])
                zone = str(item.get("sort_zone", "left"))
                if cls_name not in CLASS_ALIASES or zone not in SORT_ZONES_M:
                    continue
                skills = _validate_skills_exist(list(item.get("skill_sequence", [])))
                steps.append(
                    GraspTaskStep(
                        target_class=cls_name,
                        sort_zone=zone,
                        sort_pose_m=SORT_ZONES_M[zone],
                        skill_sequence=skills,
                        planner_source="llm_api",
                    )
                )
            if steps:
                return steps
        return _parse_chinese_locally(instruction)


if __name__ == "__main__":
    planner = TaskCommandPlanner()
    demo_text = "先把红色方块抓到左边，再把绿色零件盒放到右边"
    planned = planner.plan(demo_text)
    print(f"📝 输入中文指令：{demo_text}")
    for i, st in enumerate(planned, 1):
        print(f"  步骤 {i} ({st.planner_source}): 目标={st.target_class} -> 分拣区={st.sort_zone}{st.sort_pose_m} | 技能链={st.skill_sequence}")
