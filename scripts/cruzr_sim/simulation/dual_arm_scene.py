"""Build the MuJoCo scene used by the cooperative transport task."""

import json
from pathlib import Path
import xml.etree.ElementTree as ET

import mujoco
import numpy as np

from .robot_model import (
    ASSET_XML,
    BASE_INITIAL_X,
    BASE_INITIAL_Y,
    BASE_INITIAL_YAW,
    BASE_MJCF,
    URDF_FILE,
    WORLD_XML,
    ROBOT_VISUAL_GEOM_COUNT,
    add_cruzr_s2_visual_details,
    apply_cruzr_s2_appearance,
    insert_before_close,
    move_base,
    prepare_robot_scene,
)
from cruzr_sim.control.dynamic_gripper import (
    build_gripper_model_xml,
    build_gripper_worldbody_xml,
)


COLLISION_OBJECT = 2
COLLISION_GRIPPER = 4
COLLISION_ENVIRONMENT = 8
COLLISION_LEFT_ARM = 16
COLLISION_RIGHT_ARM = 32
COLLISION_DRIVE_WHEEL = 64

DUAL_SCENE_MJCF = "/tmp/cruzr_s2_dual_arm_transport.xml"
SCENE_DEFINITION = (
    Path(__file__).resolve().parents[1]
    / "scenes"
    / "dual_arm_transport_scene.xml"
)
MAP_OBSTACLES = Path(__file__).resolve().parents[3] / "data" / "my_traj1" / "map_obstacles.json"
MAP_OBSTACLE_ORIGIN = np.array([-1.75, -0.05])
MAP_OBSTACLE_YAW = 0.0
MAP_WALLS = (
    ("map_wall_west", -5.8, 4.3, 0.1, 30.4),
    ("map_wall_east", 18.2, 4.3, 0.1, 30.4),
    ("map_wall_south", 6.2, -26.1, 12.0, 0.1),
    ("map_wall_north", 6.2, 34.7, 12.0, 0.1),
)
LEFT_GRIPPER_PREFIX = "dual_left"
RIGHT_GRIPPER_PREFIX = "dual_right"
REPLACED_FINGER_BODIES = {
    "L_finger1_link", "L_finger2_link",
    "R_finger1_link", "R_finger2_link",
}


def _map_obstacle_pose(obstacle):
    cosine, sine = np.cos(MAP_OBSTACLE_YAW), np.sin(MAP_OBSTACLE_YAW)
    rotation = np.array([[cosine, -sine], [sine, cosine]])
    position = MAP_OBSTACLE_ORIGIN + rotation @ (
        np.array([obstacle["x"], obstacle["y"]]) - MAP_OBSTACLE_ORIGIN
    )
    quaternion = np.array([
        np.cos(MAP_OBSTACLE_YAW / 2), 0.0, 0.0,
        np.sin(MAP_OBSTACLE_YAW / 2),
    ])
    return position, quaternion

def mujoco_id(model, object_type, name):
    object_id = mujoco.mj_name2id(model, object_type, name)
    if object_id < 0:
        raise ValueError(f"MuJoCo object not found: {name}")
    return object_id


def _multiply_quaternions(a, b):
    return np.array([
        a[0] * b[0] - a[1] * b[1] - a[2] * b[2] - a[3] * b[3],
        a[0] * b[1] + a[1] * b[0] + a[2] * b[3] - a[3] * b[2],
        a[0] * b[2] - a[1] * b[3] + a[2] * b[0] + a[3] * b[1],
        a[0] * b[3] + a[1] * b[2] - a[2] * b[1] + a[3] * b[0],
    ])


def _task_world_xml(workpiece=None, simple_two_tables=False):
    scene_root = ET.parse(SCENE_DEFINITION).getroot()
    scene_worldbody = scene_root.find("worldbody")
    if scene_worldbody is None:
        raise RuntimeError(f"scene has no worldbody: {SCENE_DEFINITION}")
    if workpiece is not None:
        body = scene_worldbody.find("body[@name='blue_cube']")
        geom = body.find("geom[@name='blue_cube_geom']")
        ballast = body.find("geom[@name='blue_cube_ballast']")
        body.set("pos", " ".join(f"{value:.6f}" for value in workpiece.position))
        body.set("quat", " ".join(f"{value:.8f}" for value in workpiece.quaternion))
        geom.set("size", " ".join(f"{value:.6f}" for value in workpiece.half_size))
        geom.set("mass", f"{0.60 * workpiece.mass:.6f}")
        geom.set("friction", f"{workpiece.friction:.6f} 0.05 0.02")
        ballast_radius = 0.35 * min(workpiece.half_size[1:])
        ballast.set("pos", f"0 0 {-0.70 * workpiece.half_size[2]:.6f}")
        ballast.set("size", f"{ballast_radius:.6f}")
        ballast.set("mass", f"{0.40 * workpiece.mass:.6f}")
    if MAP_OBSTACLES.exists() and not simple_two_tables:
        for index, obstacle in enumerate(json.loads(MAP_OBSTACLES.read_text(encoding="utf-8"))):
            name = f"map_obstacle_{index:02d}"
            position, quaternion = _map_obstacle_pose(obstacle)
            body = ET.SubElement(
                scene_worldbody, "body", name=name,
                pos=f"{position[0]:.4f} {position[1]:.4f} 0.25",
                quat=" ".join(f"{value:.8f}" for value in quaternion),
            )
            ET.SubElement(
                body, "geom", name=f"{name}_geom", type="box",
                size=f"{obstacle['sx']:.4f} {obstacle['sy']:.4f} 0.25",
                rgba="0.38 0.42 0.46 1", friction="0.9 0.02 0.002",
            )
    if not simple_two_tables:
        for name, x, y, sx, sy in MAP_WALLS:
            wall = ET.SubElement(
                scene_worldbody, "body", name=name, pos=f"{x} {y} 0.5",
            )
            ET.SubElement(
                wall, "geom", name=f"{name}_geom", type="box",
                size=f"{sx} {sy} 0.5", rgba="0.28 0.31 0.35 1",
                friction="0.9 0.02 0.002",
            )
    scene_xml = chr(10).join(
        ET.tostring(element, encoding="unicode")
        for element in scene_worldbody
    )
    return WORLD_XML + scene_xml


def _add_drive_wheel_colliders(text):
    root = ET.fromstring(text)
    bodies = {body.get("name"): body for body in root.iter("body")}
    for side in ("left", "right"):
        body = bodies[f"driving_wheel_{side}_link"]
        ET.SubElement(
            body, "geom",
            name=f"driving_wheel_{side}_collision",
            type="cylinder",
            size="0.14 0.035",
            density="0",
            friction="1.2 0.02 0.002",
            rgba="0 0 0 0",
        )
    return ET.tostring(root, encoding="unicode")


def build_dual_arm_scene(workpiece=None, simple_two_tables=False):
    urdf_model = mujoco.MjModel.from_xml_path(str(URDF_FILE))
    robot_geom_count = urdf_model.ngeom
    mujoco.mj_saveLastXML(str(BASE_MJCF), urdf_model)
    text = BASE_MJCF.read_text(encoding="utf-8")
    text = insert_before_close(text, "asset", ASSET_XML)
    text = add_cruzr_s2_visual_details(text)
    robot_geom_count += ROBOT_VISUAL_GEOM_COUNT
    gripper_bodies = (
        build_gripper_worldbody_xml(LEFT_GRIPPER_PREFIX)
        + build_gripper_worldbody_xml(RIGHT_GRIPPER_PREFIX)
    )
    text = insert_before_close(
        text, "worldbody",
        _task_world_xml(workpiece, simple_two_tables) + gripper_bodies,
    )
    root = ET.fromstring(text)
    worldbody = root.find("worldbody")
    if not simple_two_tables:
        right_table = worldbody.find("body[@name='right_table']")
        if right_table is not None:
            worldbody.remove(right_table)
    text = ET.tostring(root, encoding="unicode")
    gripper_models = (
        build_gripper_model_xml(LEFT_GRIPPER_PREFIX)
        + build_gripper_model_xml(RIGHT_GRIPPER_PREFIX)
    )
    table_contacts = '<pair geom1="blue_cube_geom" geom2="left_table_top"/>'
    if simple_two_tables:
        table_contacts += '<pair geom1="blue_cube_geom" geom2="right_table_top"/>'
    text = text.replace(
        "</mujoco>",
        gripper_models + chr(10) + f"<contact>{table_contacts}</contact>\n</mujoco>",
        1,
    )
    text = _add_drive_wheel_colliders(text)
    robot_geom_count += 2
    Path(DUAL_SCENE_MJCF).write_text(text, encoding="utf-8")

    model = mujoco.MjModel.from_xml_path(DUAL_SCENE_MJCF)
    data = mujoco.MjData(model)
    apply_cruzr_s2_appearance(model, robot_geom_count)
    for geom_id in range(model.ngeom):
        body_name = mujoco.mj_id2name(
            model, mujoco.mjtObj.mjOBJ_BODY, model.geom_bodyid[geom_id]
        ) or ""
        if body_name in REPLACED_FINGER_BODIES:
            model.geom_rgba[geom_id, 3] = 0.0
    scene_state = prepare_robot_scene(model, data, robot_geom_count)
    move_base(
        model, scene_state,
        BASE_INITIAL_X - 0.50, BASE_INITIAL_Y - 0.05, BASE_INITIAL_YAW,
    )
    if MAP_OBSTACLES.exists() and not simple_two_tables:
        for index, obstacle in enumerate(json.loads(MAP_OBSTACLES.read_text(encoding="utf-8"))):
            body_id = mujoco_id(
                model, mujoco.mjtObj.mjOBJ_BODY, f"map_obstacle_{index:02d}"
            )
            position, quaternion = _map_obstacle_pose(obstacle)
            model.body_pos[body_id] = (position[0], position[1], 0.25)
            model.body_quat[body_id] = quaternion
    if not simple_two_tables:
        for name, x, y, _, _ in MAP_WALLS:
            wall_id = mujoco_id(model, mujoco.mjtObj.mjOBJ_BODY, name)
            model.body_pos[wall_id] = (x, y, 0.5)
            model.body_quat[wall_id] = (1.0, 0.0, 0.0, 0.0)

    object_geom = mujoco_id(model, mujoco.mjtObj.mjOBJ_GEOM, "blue_cube_geom")
    left_arm_geoms = []
    right_arm_geoms = []
    environment_geoms = []
    gripper_geoms = []
    drive_wheel_geoms = []
    object_geoms = []
    for geom_id in range(model.ngeom):
        geom_name = mujoco.mj_id2name(
            model, mujoco.mjtObj.mjOBJ_GEOM, geom_id
        ) or ""
        body_name = mujoco.mj_id2name(
            model, mujoco.mjtObj.mjOBJ_BODY, model.geom_bodyid[geom_id]
        ) or ""
        if body_name == "blue_cube":
            object_geoms.append(geom_id)
        if geom_name == "blue_cube_ballast":
            continue
        if geom_name.startswith("driving_wheel_") and geom_name.endswith("_collision"):
            drive_wheel_geoms.append(geom_id)
        elif geom_name.startswith((LEFT_GRIPPER_PREFIX, RIGHT_GRIPPER_PREFIX)):
            gripper_geoms.append(geom_id)
        elif geom_id >= robot_geom_count and body_name == "blue_cube":
            continue
        elif body_name in {"left_table", "right_table"} or geom_name in {"left_table_collision", "right_table_collision"}:
            environment_geoms.append(geom_id)
        elif geom_id >= robot_geom_count and geom_id != object_geom:
            if geom_name != "transport_goal" and body_name not in {"left_table", "right_table"}:
                environment_geoms.append(geom_id)
        elif geom_name == "floor":
            environment_geoms.append(geom_id)
        elif body_name in REPLACED_FINGER_BODIES:
            continue
        elif body_name.startswith("L_"):
            left_arm_geoms.append(geom_id)
        elif body_name.startswith("R_"):
            right_arm_geoms.append(geom_id)

    if not left_arm_geoms or not right_arm_geoms:
        raise RuntimeError("could not identify both Cruzr arm collision groups")

    for geom_id in range(model.ngeom):
        model.geom_contype[geom_id] = 0
        model.geom_conaffinity[geom_id] = 0
    for geom_id in left_arm_geoms:
        model.geom_contype[geom_id] = COLLISION_LEFT_ARM
        model.geom_conaffinity[geom_id] = (
            COLLISION_OBJECT | COLLISION_ENVIRONMENT | COLLISION_RIGHT_ARM
        )
    for geom_id in right_arm_geoms:
        model.geom_contype[geom_id] = COLLISION_RIGHT_ARM
        model.geom_conaffinity[geom_id] = (
            COLLISION_OBJECT | COLLISION_ENVIRONMENT | COLLISION_LEFT_ARM
        )
    for geom_id in gripper_geoms:
        model.geom_contype[geom_id] = COLLISION_GRIPPER
        model.geom_conaffinity[geom_id] = COLLISION_OBJECT | COLLISION_ENVIRONMENT
    for geom_id in drive_wheel_geoms:
        model.geom_contype[geom_id] = COLLISION_DRIVE_WHEEL
        model.geom_conaffinity[geom_id] = COLLISION_ENVIRONMENT
    for geom_id in object_geoms:
        model.geom_contype[geom_id] = COLLISION_OBJECT
        model.geom_conaffinity[geom_id] = (
            COLLISION_GRIPPER | COLLISION_ENVIRONMENT
            | COLLISION_LEFT_ARM | COLLISION_RIGHT_ARM
        )
    for geom_id in environment_geoms:
        model.geom_contype[geom_id] = COLLISION_ENVIRONMENT
        model.geom_conaffinity[geom_id] = (
            COLLISION_OBJECT | COLLISION_GRIPPER
            | COLLISION_LEFT_ARM | COLLISION_RIGHT_ARM | COLLISION_DRIVE_WHEEL
        )

    mujoco.mj_setConst(model, data)
    model.opt.timestep = 0.002
    model.opt.iterations = 120
    model.opt.noslip_iterations = 12
    mujoco.mj_forward(model, data)
    return (
        model, data, object_geom,
        left_arm_geoms, right_arm_geoms, environment_geoms,
    )


def advance_mobile_base(
    model, data, robot_qpos, base_xy, delta_x=0.0, delta_y=0.0, delta_yaw=0.0,
    wheel_radius=0.14, wheel_track=0.42,
):
    scene_bodies = {
        "left_table", "right_table", "blue_cube", "dynamic_obstacle",
        "dual_left_gripper_target", "dual_left_gripper_mount",
        "dual_right_gripper_target", "dual_right_gripper_mount",
    }
    for body_id in range(1, model.nbody):
        body_name = mujoco.mj_id2name(
            model, mujoco.mjtObj.mjOBJ_BODY, body_id
        ) or ""
        if (
            model.body_parentid[body_id] == 0
            and body_name not in scene_bodies
            and not body_name.startswith("map_obstacle_")
            and not body_name.startswith("map_wall_")
        ):
            offset = model.body_pos[body_id, :2] - base_xy
            cosine, sine = np.cos(delta_yaw), np.sin(delta_yaw)
            rotation = np.array([[cosine, -sine], [sine, cosine]])
            model.body_pos[body_id, :2] = rotation @ offset + base_xy
            model.body_pos[body_id, 0] += float(delta_x)
            model.body_pos[body_id, 1] += float(delta_y)
            yaw_quaternion = np.array([
                np.cos(delta_yaw / 2), 0.0, 0.0,
                np.sin(delta_yaw / 2),
            ])
            model.body_quat[body_id] = _multiply_quaternions(
                yaw_quaternion, model.body_quat[body_id]
            )
    for geom_id in range(model.ngeom):
        geom_name = mujoco.mj_id2name(
            model, mujoco.mjtObj.mjOBJ_GEOM, geom_id
        ) or ""
        if model.geom_bodyid[geom_id] == 0 and geom_name != "floor":
            offset = model.geom_pos[geom_id, :2] - base_xy
            model.geom_pos[geom_id, :2] = rotation @ offset + base_xy
            model.geom_pos[geom_id, 0] += float(delta_x)
            model.geom_pos[geom_id, 1] += float(delta_y)
            model.geom_quat[geom_id] = _multiply_quaternions(
                yaw_quaternion, model.geom_quat[geom_id]
            )
    distance = float(np.hypot(delta_x, delta_y))
    if delta_x < 0.0 or (abs(delta_x) < 1e-12 and delta_y < 0.0):
        distance = -distance
    wheel_steps = {
        "driving_wheel_left_joint": (
            distance - 0.5 * wheel_track * delta_yaw
        ) / wheel_radius,
        "driving_wheel_right_joint": (
            distance + 0.5 * wheel_track * delta_yaw
        ) / wheel_radius,
    }
    for joint_name, wheel_step in wheel_steps.items():
        joint_id = mujoco.mj_name2id(
            model, mujoco.mjtObj.mjOBJ_JOINT, joint_name
        )
        qpos_adr = model.jnt_qposadr[joint_id]
        robot_qpos[qpos_adr] += wheel_step
        data.qpos[qpos_adr] = robot_qpos[qpos_adr]
    base_xy[0] += float(delta_x)
    base_xy[1] += float(delta_y)
    mujoco.mj_forward(model, data)
