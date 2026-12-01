"""Belief-aware task graph for cooperative dual-arm manipulation."""

from dataclasses import dataclass, field
from enum import Enum


class NodeState(str, Enum):
    BLOCKED = "blocked"
    READY = "ready"
    RUNNING = "running"
    SUCCEEDED = "succeeded"
    FAILED = "failed"


class ArmRole(str, Enum):
    NONE = "none"
    LEFT = "left"
    RIGHT = "right"
    DUAL = "dual"


@dataclass
class TaskNode:
    node_id: str
    dependencies: tuple[str, ...] = ()
    role: ArmRole = ArmRole.NONE
    minimum_belief: float = 0.65
    recovery_node: str | None = None
    enabled: bool = True
    state: NodeState = NodeState.BLOCKED
    belief: float = 1.0
    rollback_cost: float = 1.0
    resources: tuple[str, ...] = ()
    synchronization_group: str | None = None
    metadata: dict = field(default_factory=dict)


@dataclass(frozen=True)
class LocalRepairPlan:
    """Minimal dependency-closed repair transaction for a failed task node."""

    failed_node: str
    recovery_node: str | None
    invalidated_nodes: tuple[str, ...]
    preserved_succeeded_nodes: tuple[str, ...]
    released_resources: tuple[str, ...]
    synchronization_boundary: tuple[str, ...]
    rollback_cost: float


class CooperativeTaskGraph:
    """Executes a DAG and supports local rollback after execution failures."""

    def __init__(self, nodes):
        self.nodes = {node.node_id: node for node in nodes}
        if len(self.nodes) != len(nodes):
            raise ValueError("task node ids must be unique")
        self.history = []
        self.last_repair_plan = None
        self._validate_dependencies()
        self.refresh()

    def _validate_dependencies(self):
        for node in self.nodes.values():
            missing = set(node.dependencies) - self.nodes.keys()
            if missing:
                raise ValueError(f"{node.node_id} has missing dependencies: {sorted(missing)}")
            if node.recovery_node is not None and node.recovery_node not in self.nodes:
                raise ValueError(
                    f"{node.node_id} has missing recovery node: {node.recovery_node}"
                )
        visiting = set()
        visited = set()

        def visit(node_id):
            if node_id in visiting:
                raise ValueError("task dependencies must form a DAG")
            if node_id in visited:
                return
            visiting.add(node_id)
            for dependency in self.nodes[node_id].dependencies:
                visit(dependency)
            visiting.remove(node_id)
            visited.add(node_id)

        for node_id in self.nodes:
            visit(node_id)

    def refresh(self):
        for node in self.nodes.values():
            if node.state in {NodeState.RUNNING, NodeState.SUCCEEDED, NodeState.FAILED}:
                continue
            dependencies_met = all(
                self.nodes[item].state == NodeState.SUCCEEDED
                for item in node.dependencies
            )
            node.state = (
                NodeState.READY
                if node.enabled
                and dependencies_met
                and node.belief >= node.minimum_belief
                else NodeState.BLOCKED
            )

    def ready_nodes(self):
        self.refresh()
        return [node for node in self.nodes.values() if node.state == NodeState.READY]

    def update_belief(self, node_id, belief):
        node = self.nodes[node_id]
        node.belief = min(1.0, max(0.0, float(belief)))
        self.history.append(("belief", node_id, node.belief))
        self.refresh()

    def update_role(self, node_id, role, rationale="online capability update"):
        node = self.nodes[node_id]
        role = role if isinstance(role, ArmRole) else ArmRole(role)
        previous = node.role
        node.role = role
        node.metadata["role_update_rationale"] = str(rationale)
        node.metadata["previous_role"] = previous.value
        self.history.append(("role", node_id, previous.value, role.value))

    def rollback_depth(self, node_id):
        """Count downstream nodes invalidated by a local graph rollback."""
        affected = {node_id}
        changed = True
        while changed:
            changed = False
            for node in self.nodes.values():
                if node.node_id not in affected and affected.intersection(
                    node.dependencies
                ):
                    affected.add(node.node_id)
                    changed = True
        return len(affected) - 1

    def plan_local_repair(self, node_id, recovery_node_id=None):
        """Return the least dependency-closed rollback containing ``node_id``.

        Descendants must be invalidated because their preconditions depend on
        the failed result. Successful nodes outside this closure are preserved.
        Nodes in the same synchronization group are exposed as a transaction
        boundary so an executor can hold all coupled resources atomically.
        """
        if node_id not in self.nodes:
            raise ValueError(f"unknown failed node: {node_id}")
        failed = self.nodes[node_id]
        selected_recovery = recovery_node_id or failed.recovery_node
        if selected_recovery is not None and selected_recovery not in self.nodes:
            raise ValueError(f"unknown recovery node: {selected_recovery}")

        affected = {node_id}
        frontier = [node_id]
        while frontier:
            dependency = frontier.pop()
            for node in self.nodes.values():
                if node.node_id not in affected and dependency in node.dependencies:
                    affected.add(node.node_id)
                    frontier.append(node.node_id)

        synchronization_boundary = set()
        groups = {
            self.nodes[item].synchronization_group
            for item in affected
            if self.nodes[item].synchronization_group is not None
        }
        for node in self.nodes.values():
            if node.synchronization_group in groups:
                synchronization_boundary.add(node.node_id)

        preserved = {
            node.node_id for node in self.nodes.values()
            if node.state == NodeState.SUCCEEDED and node.node_id not in affected
        }
        released_resources = {
            resource for item in affected for resource in self.nodes[item].resources
        }
        rollback_cost = sum(
            max(0.0, float(self.nodes[item].rollback_cost)) for item in affected
        )
        return LocalRepairPlan(
            failed_node=node_id,
            recovery_node=selected_recovery,
            invalidated_nodes=tuple(sorted(affected)),
            preserved_succeeded_nodes=tuple(sorted(preserved)),
            released_resources=tuple(sorted(released_resources)),
            synchronization_boundary=tuple(sorted(synchronization_boundary)),
            rollback_cost=rollback_cost,
        )

    def start(self, node_id):
        self.refresh()
        node = self.nodes[node_id]
        if node.state != NodeState.READY:
            raise RuntimeError(f"task node is not ready: {node_id}")
        node.state = NodeState.RUNNING
        self.history.append(("start", node_id))

    def complete(self, node_id):
        node = self.nodes[node_id]
        if node.state not in {NodeState.READY, NodeState.RUNNING}:
            raise RuntimeError(f"task node cannot complete: {node_id}")
        node.state = NodeState.SUCCEEDED
        self.history.append(("complete", node_id))
        self.refresh()

    def fail(self, node_id, reason, recovery_node_id=None):
        node = self.nodes[node_id]
        if node.state not in {NodeState.READY, NodeState.RUNNING}:
            raise RuntimeError(f"task node cannot fail: {node_id}")
        node.state = NodeState.FAILED
        node.metadata["failure_reason"] = str(reason)
        self.history.append(("fail", node_id, str(reason)))
        selected_recovery = recovery_node_id or node.recovery_node
        self.last_repair_plan = self.plan_local_repair(
            node_id, selected_recovery
        )
        node.metadata["local_repair_plan"] = self.last_repair_plan
        self.history.append(("repair_plan", self.last_repair_plan))
        if selected_recovery is None:
            self.refresh()
            return None
        if selected_recovery not in self.nodes:
            raise ValueError(f"unknown recovery node: {selected_recovery}")
        recovery = self.nodes[selected_recovery]
        recovery.enabled = True
        recovery.state = NodeState.READY
        recovery.metadata["failed_node"] = node_id
        recovery.metadata["failure_reason"] = str(reason)
        return recovery

    def reset_from(self, node_id):
        """Invalidate a node and all downstream work before local replanning."""
        plan = self.plan_local_repair(node_id)
        for affected_id in plan.invalidated_nodes:
            self.nodes[affected_id].state = NodeState.BLOCKED
        self.history.append((
            "reset", node_id, plan.invalidated_nodes, plan.rollback_cost,
        ))
        self.refresh()
        return plan

    def resume_after_recovery(self, recovery_node_id, failed_node_id):
        """Commit a recovery node and resume the interrupted transaction."""
        recovery = self.nodes[recovery_node_id]
        failed = self.nodes[failed_node_id]
        if recovery.state != NodeState.RUNNING:
            raise RuntimeError("recovery node is not running")
        if failed.state not in {
            NodeState.READY, NodeState.RUNNING, NodeState.FAILED,
        }:
            raise RuntimeError("interrupted node cannot be resumed")
        recovery.state = NodeState.SUCCEEDED
        recovery.enabled = False
        failed.state = NodeState.RUNNING
        failed.metadata["recovery_count"] = int(
            failed.metadata.get("recovery_count", 0)
        ) + 1
        self.history.append((
            "resume", recovery_node_id, failed_node_id,
            failed.metadata["recovery_count"],
        ))
        self.refresh()


def build_cooperative_transport_graph():
    """Build the main dual-arm transport task with active recovery branches."""
    return CooperativeTaskGraph([
        TaskNode("observe_scene", minimum_belief=0.55, resources=("rgbd",)),
        TaskNode("estimate_object_pose", ("observe_scene",), minimum_belief=0.70,
                 recovery_node="active_reobserve"),
        TaskNode("assign_arm_roles", ("estimate_object_pose",)),
        TaskNode("plan_dual_pregrasp", ("assign_arm_roles",), role=ArmRole.DUAL,
                 resources=("left_arm", "right_arm"),
                 synchronization_group="bimanual_manipulation",
                 recovery_node="reassign_roles"),
        TaskNode("dual_grasp", ("plan_dual_pregrasp",), role=ArmRole.DUAL,
                 rollback_cost=2.0, resources=("left_arm", "right_arm", "object"),
                 synchronization_group="bimanual_manipulation",
                 recovery_node="reassign_roles"),
        TaskNode("verify_grasp", ("dual_grasp",), role=ArmRole.DUAL,
                 recovery_node="active_reobserve"),
        TaskNode("cooperative_lift", ("verify_grasp",), role=ArmRole.DUAL,
                 rollback_cost=2.5, resources=("left_arm", "right_arm", "object"),
                 synchronization_group="bimanual_manipulation",
                 recovery_node="stabilize_object"),
        TaskNode("cooperative_transport", ("cooperative_lift",), role=ArmRole.DUAL,
                 rollback_cost=3.0, resources=("left_arm", "right_arm", "object"),
                 synchronization_group="bimanual_manipulation",
                 recovery_node="stabilize_object"),
        TaskNode("place_object", ("cooperative_transport",), role=ArmRole.DUAL,
                 recovery_node="reassign_roles"),
        TaskNode("retreat_arms", ("place_object",), role=ArmRole.DUAL,
                 recovery_node="reassign_roles"),
        TaskNode("verify_completion", ("retreat_arms",), minimum_belief=0.75,
                 recovery_node="active_reobserve"),
        TaskNode("active_reobserve", minimum_belief=0.0, enabled=False),
        TaskNode("reassign_roles", minimum_belief=0.0, enabled=False),
        TaskNode(
            "stabilize_object", role=ArmRole.DUAL,
            minimum_belief=0.0, enabled=False,
        ),
    ])


def build_single_arm_pick_place_graph():
    """Build a role-adaptive pick-place graph using the shared task model."""
    return CooperativeTaskGraph([
        TaskNode("observe_scene", minimum_belief=0.55, resources=("rgbd",)),
        TaskNode(
            "estimate_object_pose", ("observe_scene",), minimum_belief=0.70,
            recovery_node="active_reobserve", resources=("rgbd",),
        ),
        TaskNode("select_arm", ("estimate_object_pose",)),
        TaskNode("approach_pick", ("select_arm",), recovery_node="reassign_arm"),
        TaskNode("descend_pick", ("approach_pick",), recovery_node="reassign_arm"),
        TaskNode("close_gripper", ("descend_pick",), rollback_cost=1.5),
        TaskNode("lift_object", ("close_gripper",), rollback_cost=2.0),
        TaskNode("transfer_object", ("lift_object",), rollback_cost=2.5),
        TaskNode("place_object", ("transfer_object",), rollback_cost=2.0),
        TaskNode("open_gripper", ("place_object",)),
        TaskNode("retreat_arm", ("open_gripper",)),
        TaskNode(
            "verify_completion", ("retreat_arm",), minimum_belief=0.75,
            recovery_node="active_reobserve", resources=("rgbd",),
        ),
        TaskNode("active_reobserve", minimum_belief=0.0, enabled=False),
        TaskNode("reassign_arm", minimum_belief=0.0, enabled=False),
    ])
