"""V2.0 真正的轻量级行为树引擎（告别 for/if 过程式脚本！）。

核心构件（严格遵循 BehaviorTree.CPP / py_trees 标准范式）：
- Status      : SUCCESS / FAILURE / RUNNING 三态枚举
- Blackboard  : 跨节点共享状态黑板与结构化执行日志
- Sequence    : 顺序节点（从左到右执行，遇 FAILURE 立刻失败）
- Fallback    : 回退/选择节点（主分支失败时自动切换自救分支）
- RetryDecorator   : 重试装饰器（严格限制重试上限 max_attempts）
- TimeoutDecorator : 超时装饰器（真实强制执行 sim_v1.yaml 中的 task_timeout_sec！）
- ConditionLeaf / ActionLeaf : 条件与动作叶子节点
"""

from __future__ import annotations

import time
from abc import ABC, abstractmethod
from enum import Enum
from typing import Any, Callable


class Status(Enum):
    SUCCESS = "SUCCESS"
    FAILURE = "FAILURE"
    RUNNING = "RUNNING"


class Blackboard:
    """行为树共享黑板：统一保存感知结果、位姿、错误原因与执行轨迹。"""

    def __init__(self, initial: dict[str, Any] | None = None, verbose: bool = True) -> None:
        self.data: dict[str, Any] = dict(initial or {})
        self.trace: list[str] = []
        self.verbose = verbose

    def get(self, key: str, default: Any = None) -> Any:
        return self.data.get(key, default)

    def set(self, key: str, value: Any) -> None:
        self.data[key] = value

    def log(self, message: str) -> None:
        self.trace.append(message)
        if self.verbose:
            print(message)


class BTNode(ABC):
    """所有行为树节点的抽象基类。"""

    def __init__(self, name: str) -> None:
        self.name = name

    @abstractmethod
    def tick(self, bb: Blackboard) -> Status:
        raise NotImplementedError


class ConditionLeaf(BTNode):
    """条件检查叶子节点：谓词返回 True -> SUCCESS，否则 FAILURE。"""

    def __init__(self, name: str, predicate: Callable[[Blackboard], bool]) -> None:
        super().__init__(name)
        self.predicate = predicate

    def tick(self, bb: Blackboard) -> Status:
        return Status.SUCCESS if self.predicate(bb) else Status.FAILURE


class ActionLeaf(BTNode):
    """执行动作叶子节点：封装一个原子技能或控制步骤。"""

    def __init__(self, name: str, action: Callable[[Blackboard], Status]) -> None:
        super().__init__(name)
        self.action = action

    def tick(self, bb: Blackboard) -> Status:
        return self.action(bb)


class Sequence(BTNode):
    """顺序组合节点：全部子节点成功才返回 SUCCESS，任一失败即刻中止返回 FAILURE。"""

    def __init__(self, name: str, children: list[BTNode]) -> None:
        super().__init__(name)
        self.children = children

    def tick(self, bb: Blackboard) -> Status:
        for child in self.children:
            status = child.tick(bb)
            if status != Status.SUCCESS:
                return status
        return Status.SUCCESS


class Fallback(BTNode):
    """回退选择节点（Selector）：依次尝试子节点，任一返回 SUCCESS 即停止并返回 SUCCESS。"""

    def __init__(self, name: str, children: list[BTNode]) -> None:
        super().__init__(name)
        self.children = children

    def tick(self, bb: Blackboard) -> Status:
        for child in self.children:
            status = child.tick(bb)
            if status == Status.SUCCESS:
                return Status.SUCCESS
            if status == Status.RUNNING:
                return Status.RUNNING
        return Status.FAILURE


class RetryDecorator(BTNode):
    """重试装饰器：在 max_attempts 次以内重复执行子节点，直至成功或触发中止标志。"""

    def __init__(self, name: str, child: BTNode, max_attempts: int = 3) -> None:
        super().__init__(name)
        self.child = child
        self.max_attempts = max(1, int(max_attempts))

    def tick(self, bb: Blackboard) -> Status:
        for attempt in range(1, self.max_attempts + 1):
            bb.set("attempt", attempt)
            bb.log(f"--- [BT Retry {attempt}/{self.max_attempts}] 节点 {self.child.name} 开始执行 ---")
            status = self.child.tick(bb)
            if status == Status.SUCCESS:
                return Status.SUCCESS
            # 若人工复核或安全硬拦截标记了 abort_retry，则立刻停止无意义重试
            if bb.get("abort_retry", False):
                return Status.FAILURE
        return Status.FAILURE


class TimeoutDecorator(BTNode):
    """超时装饰器：强制执行 YAML 中配置的 task_timeout_sec，防止任务永久卡死。"""

    def __init__(self, name: str, child: BTNode, timeout_sec: float) -> None:
        super().__init__(name)
        self.child = child
        self.timeout_sec = float(timeout_sec)

    def tick(self, bb: Blackboard) -> Status:
        deadline = time.perf_counter() + self.timeout_sec
        bb.set("deadline", deadline)
        status = self.child.tick(bb)
        if time.perf_counter() > deadline:
            bb.set("failure_reason", f"任务超过最大时限 {self.timeout_sec:.1f}s 被 TimeoutDecorator 中止")
            bb.set("final_status", "TIMEOUT_ABORTED")
            bb.log(f"  [TimeoutDecorator] 任务超时 (>{self.timeout_sec:.1f}s)，强制终止！")
            return Status.FAILURE
        return status
