"""
Train Biped to Walk DIRECTLY in PyBullet
=========================================
The robot learns in the SAME physics where it will be tested.
No sim-to-sim transfer gap.

Usage:
  python biped_bullet_train.py train        # train
  python biped_bullet_train.py train 2000   # train 2000 episodes
  python biped_bullet_train.py resume       # resume training
  python biped_bullet_train.py watch        # watch best policy
"""

import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
from torch.distributions import Normal
import pybullet as p
import pybullet_data
import os, sys, json, time, math
from pathlib import Path
from collections import deque

SAVE_DIR = Path("bullet_model")
SAVE_DIR.mkdir(exist_ok=True)


# =============================================================================
# URDF
# =============================================================================

URDF = """<?xml version="1.0"?>
<robot name="biped">
  <link name="torso">
    <inertial><origin xyz="0 0 0.25"/><mass value="35.0"/>
      <inertia ixx="0.7" ixy="0" ixz="0" iyy="0.7" iyz="0" izz="0.25"/></inertial>
    <visual><origin xyz="0 0 0.25"/><geometry><box size="0.22 0.15 0.50"/></geometry>
      <material name="b"><color rgba="0.15 0.35 0.80 1"/></material></visual>
    <collision><origin xyz="0 0 0.25"/><geometry><box size="0.22 0.15 0.50"/></geometry></collision>
  </link>

  <link name="head">
    <inertial><mass value="4.0"/><inertia ixx="0.04" ixy="0" ixz="0" iyy="0.04" iyz="0" izz="0.04"/></inertial>
    <visual><geometry><sphere radius="0.10"/></geometry>
      <material name="s"><color rgba="0.95 0.80 0.65 1"/></material></visual>
    <collision><geometry><sphere radius="0.10"/></geometry></collision>
  </link>
  <joint name="neck" type="fixed"><parent link="torso"/><child link="head"/><origin xyz="0 0 0.56"/></joint>

  <link name="lthigh">
    <inertial><origin xyz="0 0 -0.21"/><mass value="8.0"/>
      <inertia ixx="0.14" ixy="0" ixz="0" iyy="0.14" iyz="0" izz="0.02"/></inertial>
    <visual><origin xyz="0 0 -0.21"/><geometry><capsule radius="0.055" length="0.32"/></geometry>
      <material name="lb"><color rgba="0.25 0.55 0.90 1"/></material></visual>
    <collision><origin xyz="0 0 -0.21"/><geometry><capsule radius="0.055" length="0.32"/></geometry></collision>
  </link>

  <link name="lshank">
    <inertial><origin xyz="0 0 -0.19"/><mass value="4.0"/>
      <inertia ixx="0.06" ixy="0" ixz="0" iyy="0.06" iyz="0" izz="0.01"/></inertial>
    <visual><origin xyz="0 0 -0.19"/><geometry><capsule radius="0.042" length="0.30"/></geometry>
      <material name="b2"><color rgba="0.10 0.40 0.75 1"/></material></visual>
    <collision><origin xyz="0 0 -0.19"/><geometry><capsule radius="0.042" length="0.30"/></geometry></collision>
  </link>

  <link name="lfoot">
    <inertial><origin xyz="0.04 0 -0.015"/><mass value="1.3"/>
      <inertia ixx="0.005" ixy="0" ixz="0" iyy="0.008" iyz="0" izz="0.005"/></inertial>
    <visual><origin xyz="0.04 0 -0.015"/><geometry><box size="0.22 0.085 0.04"/></geometry>
      <material name="g"><color rgba="0.85 0.70 0.10 1"/></material></visual>
    <collision><origin xyz="0.04 0 -0.015"/><geometry><box size="0.22 0.085 0.04"/></geometry></collision>
  </link>

  <link name="rthigh">
    <inertial><origin xyz="0 0 -0.21"/><mass value="8.0"/>
      <inertia ixx="0.14" ixy="0" ixz="0" iyy="0.14" iyz="0" izz="0.02"/></inertial>
    <visual><origin xyz="0 0 -0.21"/><geometry><capsule radius="0.055" length="0.32"/></geometry>
      <material name="r"><color rgba="0.85 0.20 0.20 1"/></material></visual>
    <collision><origin xyz="0 0 -0.21"/><geometry><capsule radius="0.055" length="0.32"/></geometry></collision>
  </link>

  <link name="rshank">
    <inertial><origin xyz="0 0 -0.19"/><mass value="4.0"/>
      <inertia ixx="0.06" ixy="0" ixz="0" iyy="0.06" iyz="0" izz="0.01"/></inertial>
    <visual><origin xyz="0 0 -0.19"/><geometry><capsule radius="0.042" length="0.30"/></geometry>
      <material name="r2"><color rgba="0.75 0.12 0.12 1"/></material></visual>
    <collision><origin xyz="0 0 -0.19"/><geometry><capsule radius="0.042" length="0.30"/></geometry></collision>
  </link>

  <link name="rfoot">
    <inertial><origin xyz="0.04 0 -0.015"/><mass value="1.3"/>
      <inertia ixx="0.005" ixy="0" ixz="0" iyy="0.008" iyz="0" izz="0.005"/></inertial>
    <visual><origin xyz="0.04 0 -0.015"/><geometry><box size="0.22 0.085 0.04"/></geometry>
      <material name="g2"><color rgba="0.85 0.70 0.10 1"/></material></visual>
    <collision><origin xyz="0.04 0 -0.015"/><geometry><box size="0.22 0.085 0.04"/></geometry></collision>
  </link>

  <joint name="lhip" type="revolute">
    <parent link="torso"/>
    <child link="lthigh"/>
    <origin xyz="0 0.09 0"/>
    <axis xyz="0 1 0"/>
    <limit lower="-1.2" upper="1.5" effort="200" velocity="12"/>
    <dynamics damping="3.0" friction="0.3"/>
  </joint>

  <joint name="lknee" type="revolute">
    <parent link="lthigh"/><child link="lshank"/><origin xyz="0 0 -0.42"/>
    <axis xyz="0 1 0"/><limit lower="-2.8" upper="-0.02" effort="200" velocity="14"/>
    <dynamics damping="2.5" friction="0.2"/></joint>

  <joint name="lankle" type="revolute">
    <parent link="lshank"/><child link="lfoot"/><origin xyz="0 0 -0.38"/>
    <axis xyz="0 1 0"/><limit lower="-0.8" upper="1.0" effort="140" velocity="16"/>
    <dynamics damping="1.5" friction="0.1"/></joint>

  <joint name="rhip" type="revolute">
    <parent link="torso"/>
    <child link="rthigh"/>
    <origin xyz="0 -0.09 0"/>
    <axis xyz="0 1 0"/>
    <limit lower="-1.2" upper="1.5" effort="200" velocity="12"/>
    <dynamics damping="3.0" friction="0.3"/>
  </joint>

  <joint name="rknee" type="revolute">
    <parent link="rthigh"/><child link="rshank"/><origin xyz="0 0 -0.42"/>
    <axis xyz="0 1 0"/><limit lower="-2.8" upper="-0.02" effort="200" velocity="14"/>
    <dynamics damping="2.5" friction="0.2"/></joint>

  <joint name="rankle" type="revolute">
    <parent link="rshank"/><child link="rfoot"/><origin xyz="0 0 -0.38"/>
    <axis xyz="0 1 0"/><limit lower="-0.8" upper="1.0" effort="140" velocity="16"/>
    <dynamics damping="1.5" friction="0.1"/></joint>

</robot>"""


# =============================================================================
# PYBULLET ENVIRONMENT
# =============================================================================

class BulletBipedEnv:
    OBS_DIM = 34  # Increased for better temporal awareness
    ACT_DIM = 6
    JOINT_NAMES = ["lhip", "lknee", "lankle", "rhip", "rknee", "rankle"]
    
    # Target walking gait pattern
    GAIT_PATTERN = {
        "lhip":   [0.0, -0.8, -0.3, 0.0, 0.6, 0.8, 0.3, 0.0],    # 8-phase cycle
        "lknee":  [-0.1, 0.05, 1.2, 2.0, 1.5, 0.3, -0.1, -0.1],
        "lankle": [0.0, -0.3, -0.4, -0.2, 0.1, 0.4, 0.3, 0.0],
        "rhip":   [0.0, 0.6, 0.8, 0.3, 0.0, -0.8, -0.3, 0.0],
        "rknee":  [-0.1, 0.3, 0.5, 1.0, 2.0, 1.5, 0.3, -0.1],
        "rankle": [0.0, 0.4, 0.3, 0.0, -0.2, -0.4, -0.3, 0.0],
    }

    def __init__(self, gui=False, realtime=False):
        self.gui      = gui
        self.realtime = realtime
        self.client   = -1
        self.robot    = -1
        self.plane    = -1
        self.joints   = {}
        self.foot_links = {}
        self.dt       = 1.0 / 240.0
        self.ctrl_skip = 8
        self.max_steps = 1000
        self.step_count = 0
        self._urdf_path = str(SAVE_DIR / "_biped.urdf")
        self.gait_cycle_time = 1.0
        self._write_urdf()

    def _write_urdf(self):
        with open(self._urdf_path, "w") as f:
            f.write(URDF)

    def connect(self):
        if self.client >= 0 and p.isConnected(self.client):
            return self.client

        if self.gui:
            try:
                self.client = p.connect(p.GUI)
                p.configureDebugVisualizer(p.COV_ENABLE_GUI, 0)
                p.configureDebugVisualizer(p.COV_ENABLE_SHADOWS, 1)
            except Exception:
                self.client = p.connect(p.DIRECT)
        else:
            self.client = p.connect(p.DIRECT)

        if self.client < 0 or not p.isConnected(self.client):
            raise RuntimeError("PyBullet failed to create a physics server connection.")

        p.setAdditionalSearchPath(pybullet_data.getDataPath(), physicsClientId=self.client)
        p.setGravity(0, 0, -9.81, physicsClientId=self.client)
        p.setTimeStep(self.dt, physicsClientId=self.client)

        self.plane = p.loadURDF("plane.urdf", physicsClientId=self.client)
        p.changeDynamics(self.plane, -1, lateralFriction=1.0,
                         restitution=0.0, physicsClientId=self.client)

        if self.gui:
            p.changeVisualShape(self.plane, -1,
                                rgbaColor=[0.18, 0.18, 0.22, 1],
                                physicsClientId=self.client)

        return self.client

    def reset(self) -> np.ndarray:
        if self.client < 0 or not p.isConnected(self.client):
            self.connect()

        if self.robot >= 0:
            try:
                p.removeBody(self.robot, physicsClientId=self.client)
            except Exception:
                pass

        start_pos = [0, 0, 0.92]
        start_orn = p.getQuaternionFromEuler([0, 0, 0])
        self.robot = p.loadURDF(
            self._urdf_path,
            basePosition=start_pos,
            baseOrientation=start_orn,
            flags=p.URDF_USE_INERTIA_FROM_FILE,
            physicsClientId=self.client)

        p.changeDynamics(self.robot, -1, lateralFriction=0.8,
                         physicsClientId=self.client)

        self.joints = {}
        self.foot_links = {}
        for i in range(p.getNumJoints(self.robot, physicsClientId=self.client)):
            info = p.getJointInfo(self.robot, i, physicsClientId=self.client)
            name = info[1].decode()
            link_name = info[12].decode()
            if info[2] == p.JOINT_REVOLUTE:
                self.joints[name] = i
            if "foot" in link_name or "foot" in name:
                side = "left" if "l" in name else "right"
                self.foot_links[side] = i
            p.changeDynamics(self.robot, i, lateralFriction=0.8,
                             physicsClientId=self.client)

        # SQUATTED initial pose - knees BENT, ready to walk
        init_angles = {
            "lhip": 0.15,
            "lknee": -1.2,    # Bent knee!
            "lankle": 0.3,    # Ankle slightly forward
            "rhip": 0.15,
            "rknee": -1.2,    # Bent knee!
            "rankle": 0.3,
        }
        
        for name, angle in init_angles.items():
            if name in self.joints:
                p.resetJointState(self.robot, self.joints[name],
                                  angle, 0.0, physicsClientId=self.client)

        # Disable default motors
        for name, idx in self.joints.items():
            p.setJointMotorControl2(
                self.robot, idx,
                p.VELOCITY_CONTROL,
                targetVelocity=0,
                force=0,
                physicsClientId=self.client)

        # Settle in squatted position
        for _ in range(80):
            for name, angle in init_angles.items():
                if name in self.joints:
                    current_pos = p.getJointState(self.robot, self.joints[name],
                                                  physicsClientId=self.client)[0]
                    # Use weak position control just for settling
                    p.setJointMotorControl2(
                        self.robot, self.joints[name],
                        p.POSITION_CONTROL,
                        targetPosition=angle,
                        positionGain=0.15,
                        velocityGain=0.1,
                        force=80,
                        physicsClientId=self.client)
            p.stepSimulation(physicsClientId=self.client)

        self.step_count = 0
        self._prev_x = 0.0
        self._prev_action = np.zeros(self.ACT_DIM)
        self._start_time = time.time()
        self._step_phase = 0  # Track where we are in gait cycle
        return self._get_obs()

    def step(self, action: np.ndarray):
        action = np.clip(action, -1.0, 1.0)

        # Get gait reference for current phase
        phase = (self.step_count * self.ctrl_skip * self.dt / self.gait_cycle_time) % 1.0
        gait_ref = self._get_gait_reference(phase)
        
        # Combine learned action with gait reference (30% gait, 70% learned)
        action = 0.7 * action + 0.3 * gait_ref

        max_torques = np.array([200., 200., 140., 200., 200., 140.])
        torques = action * max_torques

        for _ in range(self.ctrl_skip):
            for i, name in enumerate(self.JOINT_NAMES):
                if name in self.joints:
                    p.setJointMotorControl2(
                        self.robot,
                        self.joints[name],
                        p.TORQUE_CONTROL,
                        force=torques[i],
                        physicsClientId=self.client)
            p.stepSimulation(physicsClientId=self.client)

        self.step_count += 1

        obs  = self._get_obs()
        done = self._is_done()
        rew  = self._reward(action, done)

        self._prev_action = action.copy()

        if self.realtime and self.gui:
            elapsed_sim  = self.step_count * self.ctrl_skip * self.dt
            elapsed_wall = time.time() - self._start_time
            if elapsed_sim > elapsed_wall:
                time.sleep(elapsed_sim - elapsed_wall)

        return obs, rew, done

    def _get_gait_reference(self, phase):
        """Returns normalized joint targets based on gait phase"""
        idx = int(phase * 8) % 8
        ref = np.zeros(6)
        for i, name in enumerate(self.JOINT_NAMES):
            ref[i] = self.GAIT_PATTERN[name][idx]
        return np.clip(ref, -1, 1)

    def _get_obs(self) -> np.ndarray:
        pos, orn = p.getBasePositionAndOrientation(
            self.robot, physicsClientId=self.client)
        euler = p.getEulerFromQuaternion(orn)
        vel, ang_vel = p.getBaseVelocity(
            self.robot, physicsClientId=self.client)

        jpos = np.zeros(6)
        jvel = np.zeros(6)
        for i, name in enumerate(self.JOINT_NAMES):
            if name in self.joints:
                state = p.getJointState(self.robot, self.joints[name],
                                        physicsClientId=self.client)
                jpos[i] = state[0]
                jvel[i] = state[1]

        l_contact = len(p.getContactPoints(
            self.robot, self.plane,
            linkIndexA=self.foot_links.get("left", -1),
            physicsClientId=self.client)) > 0 if "left" in self.foot_links else False
        r_contact = len(p.getContactPoints(
            self.robot, self.plane,
            linkIndexA=self.foot_links.get("right", -1),
            physicsClientId=self.client)) > 0 if "right" in self.foot_links else False

        t = self.step_count * self.ctrl_skip * self.dt
        phase = (t / self.gait_cycle_time) % 1.0
        
        # Get gait reference for temporal awareness
        gait_ref = self._get_gait_reference(phase)

        obs = np.array([
            pos[2] - 0.88,
            euler[0], euler[1],
            vel[0], vel[1], vel[2],
            ang_vel[0], ang_vel[1], ang_vel[2],
            jpos[0], jpos[1], jpos[2],
            jpos[3], jpos[4], jpos[5],
            jvel[0], jvel[1], jvel[2],
            jvel[3], jvel[4], jvel[5],
            float(l_contact),
            float(r_contact),
            np.sin(2*np.pi*phase),
            np.cos(2*np.pi*phase),
            # Include gait reference as observation
            gait_ref[0], gait_ref[1], gait_ref[2],
            gait_ref[3], gait_ref[4], gait_ref[5],
            self._prev_action[0],
            self._prev_action[3],
            pos[0] / 10.0,
        ], dtype=np.float32)

        return obs

    def _reward(self, action, done):
        pos, orn = p.getBasePositionAndOrientation(
            self.robot, physicsClientId=self.client)
        euler = p.getEulerFromQuaternion(orn)
        vel, _ = p.getBaseVelocity(
            self.robot, physicsClientId=self.client)

        rew = 0.0
        
        # 1. Forward velocity (target 1.2 m/s for more dynamic walking)
        vx = vel[0]
        target_speed = 1.2
        rew += 3.0 * np.exp(-2.0 * (vx - target_speed)**2)

        # 2. Alive bonus
        rew += 0.5

        # 3. Height maintenance (allow some crouching)
        height = pos[2]
        rew += 1.5 * np.exp(-15.0 * (height - 0.85)**2)

        # 4. Upright posture
        rew += 0.8 * np.exp(-5.0 * (euler[0]**2 + euler[1]**2))

        # 5. Minimize lateral velocity
        rew -= 0.5 * abs(vel[1])

        # 6. Smooth actions
        action_diff = action - self._prev_action
        rew -= 0.08 * np.sum(action_diff**2)

        # 7. Energy efficiency
        jvel = np.zeros(6)
        for i, name in enumerate(self.JOINT_NAMES):
            if name in self.joints:
                state = p.getJointState(self.robot, self.joints[name],
                                        physicsClientId=self.client)
                jvel[i] = state[1]
        power = np.sum(np.abs(action * jvel))
        rew -= 0.015 * power

        # 8. Foot alternation - CRUCIAL for walking
        l_contact = len(p.getContactPoints(
            self.robot, self.plane,
            linkIndexA=self.foot_links.get("left", -1),
            physicsClientId=self.client)) > 0 if "left" in self.foot_links else False
        r_contact = len(p.getContactPoints(
            self.robot, self.plane,
            linkIndexA=self.foot_links.get("right", -1),
            physicsClientId=self.client)) > 0 if "right" in self.foot_links else False

        # Reward alternating foot contact (walking pattern)
        if l_contact != r_contact:  # One foot on ground
            rew += 0.8
        if l_contact and r_contact:  # Both feet (stable but not walking)
            rew += 0.2

        # 9. KNEE BENDING REWARD - explicitly encourage knees to bend
        knee_left = 0
        knee_right = 0
        if "lknee" in self.joints:
            knee_left = p.getJointState(self.robot, self.joints["lknee"],
                                        physicsClientId=self.client)[0]
        if "rknee" in self.joints:
            knee_right = p.getJointState(self.robot, self.joints["rknee"],
                                         physicsClientId=self.client)[0]
        
        # Reward when knees are bent (negative joint angle = bent)
        rew += 0.3 * np.exp(-0.5 * (knee_left + 0.8)**2)
        rew += 0.3 * np.exp(-0.5 * (knee_right + 0.8)**2)

        # 10. HIP MOVEMENT REWARD - encourage hips to swing
        hip_left = 0
        hip_right = 0
        if "lhip" in self.joints:
            hip_left = p.getJointState(self.robot, self.joints["lhip"],
                                       physicsClientId=self.client)[1]  # velocity
        if "rhip" in self.joints:
            hip_right = p.getJointState(self.robot, self.joints["rhip"],
                                        physicsClientId=self.client)[1]
        
        rew += 0.2 * (abs(hip_left) + abs(hip_right))

        # 11. Fall penalty
        if done:
            rew -= 10.0

        return float(rew)

    def _is_done(self):
        pos, orn = p.getBasePositionAndOrientation(
            self.robot, physicsClientId=self.client)
        euler = p.getEulerFromQuaternion(orn)

        if pos[2] < 0.45:          return True
        if pos[2] > 1.6:           return True
        if abs(euler[0]) > 0.8:    return True
        if abs(euler[1]) > 0.8:    return True
        if self.step_count >= self.max_steps: return True
        return False

    def get_base_info(self):
        pos, orn = p.getBasePositionAndOrientation(
            self.robot, physicsClientId=self.client)
        vel, _ = p.getBaseVelocity(
            self.robot, physicsClientId=self.client)
        return pos, vel

    def close(self):
        if self.client >= 0:
            try: p.disconnect(self.client)
            except: pass
        self.client = -1
        self.robot = -1
        self.plane = -1
        self.joints = {}
        self.foot_links = {}
        if os.path.exists(self._urdf_path):
            try: os.remove(self._urdf_path)
            except: pass


# =============================================================================
# NEURAL NETWORKS (LARGER for better walking policy)
# =============================================================================

class Actor(nn.Module):
    def __init__(self, od=34, ad=6):        # ← Changed to 34
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(od, 256), nn.ELU(),
            nn.Linear(256, 256), nn.ELU(),
            nn.Linear(256, 128), nn.ELU())
        self.mu = nn.Linear(128, ad)
        self.log_std = nn.Parameter(torch.ones(ad) * -0.7)
        self._init()

    def _init(self):
        for m in self.modules():
            if isinstance(m, nn.Linear):
                nn.init.orthogonal_(m.weight, gain=np.sqrt(2))
                nn.init.zeros_(m.bias)
        nn.init.orthogonal_(self.mu.weight, gain=0.01)

    def forward(self, x):
        h  = self.net(x)
        mu = torch.tanh(self.mu(h))
        ls = torch.clamp(self.log_std, -3.0, -0.4)
        return mu, ls

    def act(self, x):
        mu, ls = self(x)
        std = ls.exp()
        dist = Normal(mu, std)
        a = dist.sample()
        a = torch.clamp(a, -1, 1)
        lp = dist.log_prob(a).sum(-1)
        return a, lp

    def act_greedy(self, x):
        mu, _ = self(x)
        return mu

    def evaluate(self, x, a):
        mu, ls = self(x)
        std = ls.exp()
        dist = Normal(mu, std)
        lp = dist.log_prob(a).sum(-1)
        ent = dist.entropy().sum(-1)
        return lp, ent


class Critic(nn.Module):
    def __init__(self, od=34):              # ← Changed to 34
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(od, 256), nn.ELU(),
            nn.Linear(256, 256), nn.ELU(),
            nn.Linear(256, 128), nn.ELU(),
            nn.Linear(128, 1))
        for m in self.modules():
            if isinstance(m, nn.Linear):
                nn.init.orthogonal_(m.weight, gain=np.sqrt(2))
                nn.init.zeros_(m.bias)

    def forward(self, x):
        return self.net(x).squeeze(-1)
# =============================================================================
# NORMALIZER
# =============================================================================

class Normalizer:
    def __init__(self, dim):
        self.mean = np.zeros(dim, np.float64)
        self.var  = np.ones(dim, np.float64)
        self.n    = 1e-4

    def update(self, x):
        self.n += 1
        a = 1.0 / self.n
        m = self.mean.copy()
        self.mean = (1-a)*self.mean + a*x
        self.var  = (1-a)*self.var  + a*(x-m)*(x-self.mean)
        return self.normalize(x)

    def normalize(self, x):
        return ((x - self.mean) /
                (np.sqrt(np.clip(self.var, 1e-6, None)) + 1e-8)).astype(np.float32)

    def state_dict(self):
        return {"m": self.mean.tolist(), "v": self.var.tolist(), "n": self.n}

    def load_state_dict(self, d):
        self.mean = np.array(d["m"], np.float64)
        self.var  = np.array(d["v"], np.float64)
        self.n    = d["n"]


# =============================================================================
# PPO BUFFER
# =============================================================================

class RolloutBuffer:
    def __init__(self, size, od, ad):
        self.obs = np.zeros((size, od), np.float32)
        self.act = np.zeros((size, ad), np.float32)
        self.rew = np.zeros(size, np.float32)
        self.val = np.zeros(size, np.float32)
        self.lp  = np.zeros(size, np.float32)
        self.don = np.zeros(size, np.float32)
        self.adv = np.zeros(size, np.float32)
        self.ret = np.zeros(size, np.float32)
        self.cap = size
        self.ptr = 0

    def push(self, o, a, r, v, l, d):
        i = self.ptr
        self.obs[i]=o; self.act[i]=a; self.rew[i]=r
        self.val[i]=v; self.lp[i]=l; self.don[i]=d
        self.ptr += 1

    def compute_gae(self, last_val, gamma=0.99, lam=0.95):
        gae = 0.0
        n = self.ptr
        for t in reversed(range(n)):
            nv = last_val if t == n-1 else self.val[t+1]
            nd = 0.0      if t == n-1 else self.don[t+1]
            delta = self.rew[t] + gamma*nv*(1-nd) - self.val[t]
            gae = delta + gamma*lam*(1-nd)*gae
            self.adv[t] = gae
            self.ret[t] = gae + self.val[t]

    def get_batches(self, bs):
        n = self.ptr
        idx = np.random.permutation(n)
        adv = self.adv[:n]
        adv = (adv - adv.mean()) / (adv.std() + 1e-8)
        for s in range(0, n, bs):
            b = idx[s:min(s+bs, n)]
            yield (torch.FloatTensor(self.obs[b]),
                   torch.FloatTensor(self.act[b]),
                   torch.FloatTensor(self.lp[b]),
                   torch.FloatTensor(adv[b]),
                   torch.FloatTensor(self.ret[b]))

    def clear(self):
        self.ptr = 0


# =============================================================================
# SAVE / LOAD
# =============================================================================

def save_model(tag, actor, critic, opt, norm, history):
    path = SAVE_DIR / f"{tag}.pt"
    torch.save({
        "actor": actor.state_dict(),
        "critic": critic.state_dict(),
        "opt": opt.state_dict(),
        "norm": norm.state_dict(),
        "history": history,
    }, path)
    with open(SAVE_DIR / "history.json", "w") as f:
        json.dump(history, f, indent=2)
    return path

def load_model(tag="best", device="cpu"):
    path = SAVE_DIR / f"{tag}.pt"
    if not path.exists():
        return None
    ck = torch.load(path, map_location=device, weights_only=False)
    actor = Actor().to(device)
    critic = Critic().to(device)
    actor.load_state_dict(ck["actor"])
    critic.load_state_dict(ck["critic"])
    opt = optim.Adam(list(actor.parameters())+list(critic.parameters()),
                     lr=3e-4, eps=1e-5)
    opt.load_state_dict(ck["opt"])
    norm = Normalizer(34)
    norm.load_state_dict(ck["norm"])
    h = ck["history"]
    print(f"  Loaded '{tag}': {h['episodes']:,} episodes, "
          f"best eval: {h['best_eval']:.1f}")
    return dict(actor=actor, critic=critic, opt=opt, norm=norm, history=h)


# =============================================================================
# TRAINING
# =============================================================================

def train_ppo(num_episodes=1000, resume_tag=None):
    device = "cpu"
    rollout_len = 2048
    ppo_epochs  = 10
    batch_size  = 256
    clip_eps    = 0.2
    lr           = 3e-4

    comp = None
    if resume_tag:
        comp = load_model(resume_tag, device)

    if comp:
        actor, critic, opt = comp["actor"], comp["critic"], comp["opt"]
        norm = comp["norm"]
        history = comp["history"]
        start_ep = history["episodes"]
    else:
        actor = Actor().to(device)
        critic = Critic().to(device)
        opt = optim.Adam(list(actor.parameters())+list(critic.parameters()),
                         lr=lr, eps=1e-5)
        norm = Normalizer(34)
        history = dict(episodes=0, total_steps=0, best_eval=-999.,
                       ep_rewards=[], eval_rewards=[])
        start_ep = 0

    env = BulletBipedEnv(gui=False)
    env.connect()
    buf = RolloutBuffer(rollout_len, 34, 6)

    target_ep = start_ep + num_episodes
    t0 = time.time()
    ep_reward_window = deque(maxlen=50)

    print(f"\n  {'='*60}")
    print(f"  Training in PyBullet DIRECT mode")
    print(f"  Episodes: {start_ep} → {target_ep}")
    print(f"  {'='*60}\n")

    while history["episodes"] < target_ep:
        obs = env.reset()
        ep_rew = 0.0
        episodes_this_rollout = []

        while buf.ptr < buf.cap:
            on = norm.update(obs)
            ot = torch.FloatTensor(on).unsqueeze(0).to(device)

            with torch.no_grad():
                action, log_prob = actor.act(ot)
                value = critic(ot).item()

            act_np = action.squeeze(0).cpu().numpy()
            lp_val = log_prob.item()

            next_obs, reward, done = env.step(act_np)
            buf.push(on, act_np, reward, value, lp_val, float(done))
            history["total_steps"] += 1

            ep_rew += reward

            if done:
                history["episodes"] += 1
                history["ep_rewards"].append(float(ep_rew))
                ep_reward_window.append(ep_rew)
                episodes_this_rollout.append(ep_rew)

                obs = env.reset()
                ep_rew = 0.0
            else:
                obs = next_obs

        on = norm.normalize(obs)
        ot = torch.FloatTensor(on).unsqueeze(0).to(device)
        with torch.no_grad():
            last_v = critic(ot).item()
        buf.compute_gae(last_v)

        for _ in range(ppo_epochs):
            for ob, ac, lpo, adv, ret in buf.get_batches(batch_size):
                ob  = ob.to(device);  ac  = ac.to(device)
                lpo = lpo.to(device); adv = adv.to(device)
                ret = ret.to(device)

                lpn, ent = actor.evaluate(ob, ac)
                ratio = torch.exp(lpn - lpo)
                s1 = ratio * adv
                s2 = torch.clamp(ratio, 1-clip_eps, 1+clip_eps) * adv
                a_loss = -torch.min(s1, s2).mean()
                c_loss = nn.functional.mse_loss(critic(ob), ret)
                loss = a_loss + 0.5*c_loss - 0.01*ent.mean()

                opt.zero_grad()
                loss.backward()
                nn.utils.clip_grad_norm_(
                    list(actor.parameters())+list(critic.parameters()), 0.5)
                opt.step()

        buf.clear()

        avg_r = np.mean(ep_reward_window) if ep_reward_window else 0
        elapsed = time.time() - t0
        eps_done = history["episodes"] - start_ep
        eps_sec = eps_done / max(elapsed, 1)
        eta = max(0, (target_ep - history["episodes"]) / max(eps_sec, 0.01))

        if episodes_this_rollout:
            mr = np.mean(episodes_this_rollout)
            print(f"  Ep {history['episodes']:>6,}/{target_ep:,} | "
                  f"Rwd {mr:>7.1f} | "
                  f"50avg {avg_r:>7.1f} | "
                  f"Steps {history['total_steps']:>9,} | "
                  f"ETA {eta/60:.1f}m")

        if history["episodes"] % 50 < len(episodes_this_rollout):
            eval_r = evaluate(actor, norm, env, device, n=5)
            history["eval_rewards"].append(float(eval_r))
            print(f"\n  ★ EVAL: {eval_r:.1f}  (best: {history['best_eval']:.1f})")
            if eval_r > history["best_eval"]:
                history["best_eval"] = eval_r
                save_model("best", actor, critic, opt, norm, history)
                print(f"  💾 New best saved!\n")
            else:
                print()

        if history["episodes"] % 100 < len(episodes_this_rollout):
            save_model("latest", actor, critic, opt, norm, history)

    save_model("latest", actor, critic, opt, norm, history)
    env.close()

    print(f"\n  {'='*60}")
    print(f"  Training done! {history['episodes']:,} episodes")
    print(f"  Best eval reward: {history['best_eval']:.1f}")
    print(f"  Run:  python {sys.argv[0]} watch")
    print(f"  {'='*60}\n")


def evaluate(actor, norm, env, device, n=5):
    rewards = []
    for _ in range(n):
        obs = env.reset()
        ep_r = 0.0
        while True:
            on = norm.normalize(obs)
            ot = torch.FloatTensor(on).unsqueeze(0).to(device)
            with torch.no_grad():
                act = actor.act_greedy(ot).squeeze(0).numpy()
            obs, r, done = env.step(act)
            ep_r += r
            if done:
                break
        rewards.append(ep_r)
    return float(np.mean(rewards))


# =============================================================================
# WATCH
# =============================================================================

def watch(tag="best"):
    comp = load_model(tag)
    if comp is None:
        print(f"  No model found! Train first: python {sys.argv[0]} train")
        return

    actor = comp["actor"].eval()
    norm  = comp["norm"]

    env = BulletBipedEnv(gui=True, realtime=True)
    env.connect()

    fall_count = 0
    last_trail_x = None

    p.addUserDebugText(
        f"RL Policy ({comp['history']['episodes']:,} eps trained)",
        [0.5, 0, 1.7], textColorRGB=[0.2, 1, 0.5],
        textSize=2.0, lifeTime=0, physicsClientId=env.client)

    print(f"\n  Watching trained policy (close window or Q to stop)\n")

    if not p.isConnected(env.client):
        env.connect()

    obs = env.reset()
    while True:
        try:
            if not p.isConnected(env.client):
                break
            keys = p.getKeyboardEvents(physicsClientId=env.client)
            if ord('q') in keys:
                break
        except:
            break

        on = norm.normalize(obs)
        ot = torch.FloatTensor(on).unsqueeze(0)
        with torch.no_grad():
            act = actor.act_greedy(ot).squeeze(0).numpy()

        obs, rew, done = env.step(act)

        try:
            pos, vel = env.get_base_info()
            speed = math.hypot(vel[0], vel[1])

            p.resetDebugVisualizerCamera(
                cameraDistance=3.0, cameraYaw=50, cameraPitch=-18,
                cameraTargetPosition=[pos[0], 0, pos[2]-0.1],
                physicsClientId=env.client)

            if env.step_count % 90 == 0:
                print(f"  x={pos[0]:5.2f}m | speed={speed:.2f}m/s | "
                      f"falls={fall_count}")
        except:
            break

        if done:
            fall_count += 1

            if not p.isConnected(env.client):
                break

            obs = env.reset()

    env.close()
    print(f"\n  Done! Falls: {fall_count}")


# =============================================================================
# MAIN
# =============================================================================

if __name__ == "__main__":
    args = sys.argv[1:]
    mode = args[0] if args else "help"

    if mode == "train":
        n = int(args[1]) if len(args)>1 else 1000
        train_ppo(num_episodes=n, resume_tag=None)

    elif mode == "resume":
        n = int(args[1]) if len(args)>1 else 500
        train_ppo(num_episodes=n, resume_tag="latest")

    elif mode == "watch":
        tag = args[1] if len(args)>1 else "best"
        watch(tag)

    else:
        print(f"""
  Usage:
    python {sys.argv[0]} train           Train 1000 episodes
    python {sys.argv[0]} train 3000      Train 3000 episodes
    python {sys.argv[0]} resume          Resume for 500 more episodes
    python {sys.argv[0]} resume 2000     Resume for 2000 more episodes
    python {sys.argv[0]} watch           Watch best model walk
    python {sys.argv[0]} watch latest    Watch latest model walk

  Typical:
    python {sys.argv[0]} train 1000      (~15 min)
    python {sys.argv[0]} watch           (check if walking)
    python {sys.argv[0]} resume 2000     (if not good, train more)
    python {sys.argv[0]} watch           (check again)
        """)