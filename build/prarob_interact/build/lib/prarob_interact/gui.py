#!/usr/bin/env python3
from nicegui import ui, run, app
import threading
import rclpy
from rclpy.node import Node
from sensor_msgs.msg import JointState as JointStateMsg
from trajectory_msgs.msg import JointTrajectory, JointTrajectoryPoint
import numpy as np

from prarob_interact.kinematics import Kinematics

JOINT_NAMES = ['joint1', 'joint2', 'joint3']
JOINT_MIN = [-2.827, -2.827, -2.827]
JOINT_MAX = [2.827, 2.827, 2.827]
JOINT_COUNT = 3


_robot_node = None


class RobotNode(Node):
    def __init__(self):
        super().__init__('prarob_gui_node')
        self._lock = threading.Lock()
        self._joints = [0.0] * JOINT_COUNT
        self.create_subscription(JointStateMsg, '/joint_states', self._joint_cb, 10)
        self._pub = self.create_publisher(JointTrajectory, '/arm_controller/joint_trajectory', 10)

    def _joint_cb(self, msg: JointStateMsg):
        with self._lock:
            self._joints = list(msg.position[:JOINT_COUNT])

    def get_joints(self) -> list:
        with self._lock:
            return list(self._joints)

    def move_joints(self, positions: list, duration: float = 2.0):
        msg = JointTrajectory()
        msg.joint_names = JOINT_NAMES
        pt = JointTrajectoryPoint()
        pt.positions = np.clip(positions, JOINT_MIN, JOINT_MAX).tolist()
        pt.time_from_start.sec = int(duration)
        pt.time_from_start.nanosec = int((duration % 1) * 1e9)
        msg.points.append(pt)
        self._pub.publish(msg)


def _init_ros():
    global _robot_node
    if not rclpy.ok():
        rclpy.init()
    _robot_node = RobotNode()
    threading.Thread(target=rclpy.spin, args=(_robot_node,), daemon=True).start()


_agent = None
_agent_lock = threading.Lock()


def _get_agent():
    global _agent
    with _agent_lock:
        if _agent is None:
            from prarob_interact.agent import create_agent
            from prarob_interact.ros2_introspection import scan_ros2_environment
            _agent = create_agent(streaming=False, ros2_state=scan_ros2_environment())
        return _agent


def _invoke_agent(query: str) -> str:
    return _get_agent().invoke(query)


def layout():
    with ui.header().classes('bg-indigo-700 text-white items-center gap-3 px-6'):
        ui.button('ROSA Chat', on_click=lambda: ui.navigate.to('/')).props('flat color=white')
        ui.button('Direct Kinematics', on_click=lambda: ui.navigate.to('/control')).props('flat color=white')
        ui.button('Inverse Kinematics', on_click=lambda: ui.navigate.to('/control_ik')).props('flat color=white')


@ui.page('/')
def chat_page():
    layout()

    history: list = app.storage.user.setdefault('chat_history', [])

    with ui.column().classes('w-full max-w-3xl mx-auto p-6 gap-4'):
        ui.label('ROSA').classes('text-2xl font-bold')

        chat_area = ui.scroll_area().classes('w-full h-96 border rounded-lg bg-gray-50 p-3')

        with chat_area:
            for msg in history:
                if msg['role'] == 'user':
                    with ui.row().classes('w-full justify-end'):
                        ui.label(msg['text']).classes(
                            'bg-indigo-100 rounded-lg px-3 py-2 max-w-xs text-right')
                else:
                    with ui.row().classes('w-full justify-start'):
                        ui.label(msg['text']).classes(
                            'bg-white border rounded-lg px-3 py-2 max-w-lg whitespace-pre-wrap')

        with ui.row().classes('w-full gap-2 items-end'):
            txt = ui.textarea(placeholder='e.g. "Move the robot to the home position"') \
                    .classes('flex-1').props('rows=2 outlined dense')
            send_btn = ui.button('Send').props('color=primary')

        async def on_send():
            query = txt.value.strip()
            if not query:
                return
            txt.value = ''
            send_btn.disable()
            history.append({'role': 'user', 'text': query})
            with chat_area:
                with ui.row().classes('w-full justify-end'):
                    ui.label(query).classes(
                        'bg-indigo-100 rounded-lg px-3 py-2 max-w-xs text-right')
            response = await run.io_bound(_invoke_agent, query)
            history.append({'role': 'rosa', 'text': response})
            with chat_area:
                with ui.row().classes('w-full justify-start'):
                    ui.label(response).classes(
                        'bg-white border rounded-lg px-3 py-2 max-w-lg whitespace-pre-wrap')
            send_btn.enable()

        send_btn.on('click', on_send)
        txt.on('keydown.ctrl.enter', on_send)


@ui.page('/control')
def control_page():
    layout()
    kin = Kinematics()

    jv = [{'v': 0.0} for _ in range(JOINT_COUNT)]

    with ui.column().classes('w-full max-w-3xl mx-auto p-6 gap-6'):
        ui.label('Manual Control – Direct Kinematics').classes('text-2xl font-bold')

        with ui.card().classes('w-full p-4'):
            ui.label('Target Joint Values').classes('text-lg font-semibold mb-3')
            for i in range(JOINT_COUNT):
                with ui.row().classes('w-full items-center gap-3 mb-2'):
                    ui.label(f'J{i + 1}').classes('w-6 font-mono font-bold text-indigo-600')
                    (ui.slider(min=JOINT_MIN[i], max=JOINT_MAX[i], step=0.001)
                        .bind_value(jv[i], 'v')
                        .classes('flex-1'))
                    (ui.number(step=0.001, min=JOINT_MIN[i], max=JOINT_MAX[i])
                        .bind_value(jv[i], 'v')
                        .classes('w-28')
                        .props('dense outlined'))

            with ui.row().classes('w-full items-center gap-4 mt-4'):
                move_btn = ui.button('Move Robot').props('color=primary')
                status = ui.label('').classes('text-sm text-gray-500')

            def on_move():
                if _robot_node is None:
                    status.text = 'ROS2 not initialised'
                    return
                positions = [jv[i]['v'] for i in range(JOINT_COUNT)]
                _robot_node.move_joints(positions)
                status.text = f"Sent: {[f'{p:.3f}' for p in positions]}"

            move_btn.on('click', on_move)

        with ui.card().classes('w-full p-4'):
            ui.label('End-Effector Pose (DK of target values)').classes('text-lg font-semibold mb-3')
            ee_labels = {}
            with ui.grid(columns=6).classes('w-full gap-2'):
                for name in ('X', 'Y', 'Z', 'Roll', 'Pitch', 'Yaw'):
                    with ui.column().classes('items-center border rounded p-2'):
                        ui.label(name).classes('text-xs text-gray-500 font-semibold')
                        ee_labels[name] = ui.label('—').classes('font-mono text-base')

        with ui.card().classes('w-full p-4'):
            ui.label('Current Joint States (live)').classes('text-lg font-semibold mb-3')
            js_labels = []
            with ui.grid(columns=4).classes('w-full gap-2'):
                for i in range(JOINT_COUNT):
                    with ui.column().classes('items-center border rounded p-2'):
                        ui.label(f'Joint {i + 1}').classes('text-xs text-gray-500 font-semibold')
                        lbl = ui.label('—').classes('font-mono text-base')
                        js_labels.append(lbl)

        def refresh():
            q = [jv[i]['v'] for i in range(JOINT_COUNT)]
            result = kin.get_dk(q)
            if isinstance(result, str):
                for lbl in ee_labels.values():
                    lbl.text = 'N/A'
            else:
                for name, val in zip(('X', 'Y', 'Z', 'Roll', 'Pitch', 'Yaw'), result):
                    ee_labels[name].text = f'{val:.4f}'
            if _robot_node:
                joints = _robot_node.get_joints()
                for i, lbl in enumerate(js_labels):
                    lbl.text = f'{joints[i]:.3f}'

        ui.timer(0.2, refresh)


@ui.page('/control_ik')
def control_ik_page():
    layout()
    kin = Kinematics()

    with ui.column().classes('w-full max-w-3xl mx-auto p-6 gap-6'):
        ui.label('Manual Control – Inverse Kinematics').classes('text-2xl font-bold')

        with ui.card().classes('w-full p-4'):
            ui.label('Target End-Effector Pose').classes('text-lg font-semibold mb-3')
            pose_inputs = {}
            fields = [
                ('X (m)',      'x',     0.0),
                ('Y (m)',      'y',     0.0),
                ('Z (m)',      'z',     0.5),
                ('Roll (rad)', 'roll',  0.0),
                ('Pitch (rad)','pitch', 0.0),
                ('Yaw (rad)',  'yaw',   0.0),
            ]
            with ui.grid(columns=3).classes('w-full gap-3'):
                for label, key, default in fields:
                    with ui.column().classes('gap-1'):
                        ui.label(label).classes('text-sm font-semibold text-gray-600')
                        pose_inputs[key] = ui.number(value=default, step=0.01) \
                            .props('dense outlined')

            with ui.row().classes('w-full items-center gap-4 mt-4'):
                move_btn = ui.button('Move Robot (IK)').props('color=primary')
                status = ui.label('').classes('text-sm text-gray-500')

            def on_move_ik():
                if _robot_node is None:
                    status.text = 'ROS2 not initialised'
                    return
                pose = [pose_inputs[k].value for k in ('x', 'y', 'z', 'roll', 'pitch', 'yaw')]
                result = kin.get_ik(pose)
                if (isinstance(result, str)
                        or result is None
                        or (hasattr(result, '__len__') and len(result) == 0)):
                    status.text = 'IK failed – pose unreachable or not yet implemented'
                    return
                joints = list(result)
                _robot_node.move_joints(joints)
                status.text = f"Sent IK: {[f'{j:.3f}' for j in joints]}"

            move_btn.on('click', on_move_ik)

        with ui.card().classes('w-full p-4'):
            ui.label('Current Joint States (live)').classes('text-lg font-semibold mb-3')
            js_labels = []
            with ui.grid(columns=4).classes('w-full gap-2'):
                for i in range(JOINT_COUNT):
                    with ui.column().classes('items-center border rounded p-2'):
                        ui.label(f'Joint {i + 1}').classes('text-xs text-gray-500 font-semibold')
                        lbl = ui.label('—').classes('font-mono text-base')
                        js_labels.append(lbl)

        def refresh():
            if _robot_node:
                joints = _robot_node.get_joints()
                for i, lbl in enumerate(js_labels):
                    lbl.text = f'{joints[i]:.3f}'

        ui.timer(0.2, refresh)


def main():
    _init_ros()
    ui.run(reload=False, storage_secret='prarob_gui')
