"""Robot arm kinematic models for manipulation planning."""

import numpy as np
from typing import Tuple, List, Optional, Union
from abc import ABC, abstractmethod
import logging

logger = logging.getLogger(__name__)


class RobotArm(ABC):
    """Abstract base class for robot arm models."""
    
    def __init__(self, name: str = "robot_arm"):
        """Initialize robot arm.
        
        Args:
            name: Name identifier for the robot arm.
        """
        self.name = name
        self.joint_limits: List[Tuple[float, float]] = []
        self.joint_velocities: List[float] = []
        self.joint_accelerations: List[float] = []
        
    @abstractmethod
    def forward_kinematics(self, joint_angles: np.ndarray) -> np.ndarray:
        """Compute end-effector position from joint angles.
        
        Args:
            joint_angles: Array of joint angles in radians.
            
        Returns:
            End-effector position as [x, y] or [x, y, z].
        """
        pass
        
    @abstractmethod
    def inverse_kinematics(self, target_position: np.ndarray) -> List[np.ndarray]:
        """Compute joint angles to reach target position.
        
        Args:
            target_position: Target end-effector position.
            
        Returns:
            List of possible joint angle solutions.
        """
        pass
        
    def is_valid_configuration(self, joint_angles: np.ndarray) -> bool:
        """Check if joint configuration is within limits.
        
        Args:
            joint_angles: Joint angles to validate.
            
        Returns:
            True if configuration is valid.
        """
        if len(self.joint_limits) == 0:
            return True
            
        for i, (min_angle, max_angle) in enumerate(self.joint_limits):
            if i >= len(joint_angles):
                break
            if not (min_angle <= joint_angles[i] <= max_angle):
                return False
        return True
        
    def get_jacobian(self, joint_angles: np.ndarray) -> np.ndarray:
        """Compute manipulator Jacobian matrix.
        
        Args:
            joint_angles: Current joint angles.
            
        Returns:
            Jacobian matrix.
        """
        # Numerical Jacobian computation
        eps = 1e-6
        jacobian = np.zeros((2, len(joint_angles)))
        
        current_pos = self.forward_kinematics(joint_angles)
        
        for i in range(len(joint_angles)):
            perturbed_angles = joint_angles.copy()
            perturbed_angles[i] += eps
            perturbed_pos = self.forward_kinematics(perturbed_angles)
            jacobian[:, i] = (perturbed_pos - current_pos) / eps
            
        return jacobian


class RobotArm2D(RobotArm):
    """2D planar robot arm model."""
    
    def __init__(
        self, 
        link_lengths: List[float], 
        joint_limits: Optional[List[Tuple[float, float]]] = None,
        name: str = "robot_arm_2d"
    ):
        """Initialize 2D robot arm.
        
        Args:
            link_lengths: List of link lengths.
            joint_limits: Optional joint angle limits [(min, max), ...].
            name: Robot arm name.
        """
        super().__init__(name)
        self.link_lengths = np.array(link_lengths)
        self.num_joints = len(link_lengths)
        
        if joint_limits is None:
            # Default limits: full rotation for each joint
            self.joint_limits = [(-np.pi, np.pi) for _ in range(self.num_joints)]
        else:
            self.joint_limits = joint_limits
            
        logger.info(f"Initialized {self.name} with {self.num_joints} joints")
        
    def forward_kinematics(self, joint_angles: np.ndarray) -> np.ndarray:
        """Compute 2D end-effector position.
        
        Args:
            joint_angles: Joint angles in radians.
            
        Returns:
            End-effector position [x, y].
            
        Raises:
            ValueError: If joint_angles length doesn't match number of joints.
        """
        if len(joint_angles) != self.num_joints:
            raise ValueError(f"Expected {self.num_joints} joint angles, got {len(joint_angles)}")
            
        x, y = 0.0, 0.0
        cumulative_angle = 0.0
        
        for i, (length, angle) in enumerate(zip(self.link_lengths, joint_angles)):
            cumulative_angle += angle
            x += length * np.cos(cumulative_angle)
            y += length * np.sin(cumulative_angle)
            
        return np.array([x, y])
        
    def inverse_kinematics(self, target_position: np.ndarray) -> List[np.ndarray]:
        """Compute inverse kinematics for 2D arm.
        
        Args:
            target_position: Target [x, y] position.
            
        Returns:
            List of valid joint angle solutions.
        """
        if len(target_position) != 2:
            raise ValueError("Target position must be 2D [x, y]")
            
        x, y = target_position
        solutions = []
        
        if self.num_joints == 2:
            # Analytical solution for 2-joint arm
            l1, l2 = self.link_lengths
            r = np.sqrt(x**2 + y**2)
            
            # Check if target is reachable
            if r > l1 + l2 or r < abs(l1 - l2):
                logger.warning(f"Target position {target_position} is not reachable")
                return solutions
                
            # Two possible solutions (elbow up/down)
            cos_q2 = (r**2 - l1**2 - l2**2) / (2 * l1 * l2)
            cos_q2 = np.clip(cos_q2, -1.0, 1.0)
            
            q2_up = np.arccos(cos_q2)
            q2_down = -q2_up
            
            for q2 in [q2_up, q2_down]:
                q1 = np.arctan2(y, x) - np.arctan2(l2 * np.sin(q2), l1 + l2 * np.cos(q2))
                solution = np.array([q1, q2])
                
                if self.is_valid_configuration(solution):
                    solutions.append(solution)
                    
        else:
            # Numerical solution for multi-joint arms
            solutions = self._numerical_ik(target_position)
            
        return solutions
        
    def _numerical_ik(self, target_position: np.ndarray, max_iterations: int = 100) -> List[np.ndarray]:
        """Numerical inverse kinematics using Jacobian pseudo-inverse.
        
        Args:
            target_position: Target position.
            max_iterations: Maximum iterations for convergence.
            
        Returns:
            List of converged solutions.
        """
        solutions = []
        
        # Try multiple initial guesses
        initial_guesses = [
            np.zeros(self.num_joints),
            np.array([np.pi/4] * self.num_joints),
            np.array([-np.pi/4] * self.num_joints),
            np.random.uniform(-np.pi, np.pi, self.num_joints)
        ]
        
        for initial_guess in initial_guesses:
            joint_angles = initial_guess.copy()
            
            for _ in range(max_iterations):
                current_pos = self.forward_kinematics(joint_angles)
                error = target_position - current_pos
                
                if np.linalg.norm(error) < 1e-6:
                    if self.is_valid_configuration(joint_angles):
                        solutions.append(joint_angles.copy())
                    break
                    
                jacobian = self.get_jacobian(joint_angles)
                
                # Damped least squares
                damping = 0.01
                jacobian_pinv = jacobian.T @ np.linalg.inv(
                    jacobian @ jacobian.T + damping * np.eye(2)
                )
                
                delta_angles = jacobian_pinv @ error
                joint_angles += delta_angles
                
                # Clamp to joint limits
                for i, (min_angle, max_angle) in enumerate(self.joint_limits):
                    joint_angles[i] = np.clip(joint_angles[i], min_angle, max_angle)
                    
        return solutions
        
    def get_workspace_boundary(self, num_points: int = 100) -> np.ndarray:
        """Compute workspace boundary points.
        
        Args:
            num_points: Number of boundary points to compute.
            
        Returns:
            Array of boundary points [x, y].
        """
        boundary_points = []
        
        # Sample joint space and compute corresponding positions
        for i in range(num_points):
            angles = np.random.uniform(
                [limit[0] for limit in self.joint_limits],
                [limit[1] for limit in self.joint_limits]
            )
            pos = self.forward_kinematics(angles)
            boundary_points.append(pos)
            
        return np.array(boundary_points)


class RobotArm3D(RobotArm):
    """3D robot arm model using DH parameters."""
    
    def __init__(
        self,
        dh_parameters: List[Tuple[float, float, float, float]],
        joint_limits: Optional[List[Tuple[float, float]]] = None,
        name: str = "robot_arm_3d"
    ):
        """Initialize 3D robot arm with DH parameters.
        
        Args:
            dh_parameters: List of (a, alpha, d, theta) DH parameters.
            joint_limits: Optional joint limits.
            name: Robot arm name.
        """
        super().__init__(name)
        self.dh_params = dh_parameters
        self.num_joints = len(dh_parameters)
        
        if joint_limits is None:
            self.joint_limits = [(-np.pi, np.pi) for _ in range(self.num_joints)]
        else:
            self.joint_limits = joint_limits
            
        logger.info(f"Initialized {self.name} with {self.num_joints} joints")
        
    def forward_kinematics(self, joint_angles: np.ndarray) -> np.ndarray:
        """Compute 3D end-effector position using DH parameters.
        
        Args:
            joint_angles: Joint angles in radians.
            
        Returns:
            End-effector position [x, y, z].
        """
        if len(joint_angles) != self.num_joints:
            raise ValueError(f"Expected {self.num_joints} joint angles, got {len(joint_angles)}")
            
        # Start with identity transformation
        T = np.eye(4)
        
        for i, (a, alpha, d, theta_offset) in enumerate(self.dh_params):
            theta = joint_angles[i] + theta_offset
            
            # DH transformation matrix
            cos_theta = np.cos(theta)
            sin_theta = np.sin(theta)
            cos_alpha = np.cos(alpha)
            sin_alpha = np.sin(alpha)
            
            T_i = np.array([
                [cos_theta, -sin_theta * cos_alpha, sin_theta * sin_alpha, a * cos_theta],
                [sin_theta, cos_theta * cos_alpha, -cos_theta * sin_alpha, a * sin_theta],
                [0, sin_alpha, cos_alpha, d],
                [0, 0, 0, 1]
            ])
            
            T = T @ T_i
            
        return T[:3, 3]  # Return position part
        
    def inverse_kinematics(self, target_position: np.ndarray) -> List[np.ndarray]:
        """Compute inverse kinematics for 3D arm.
        
        Args:
            target_position: Target [x, y, z] position.
            
        Returns:
            List of valid joint angle solutions.
        """
        if len(target_position) != 3:
            raise ValueError("Target position must be 3D [x, y, z]")
            
        # Use numerical IK for 3D case
        return self._numerical_ik(target_position)
        
    def _numerical_ik(self, target_position: np.ndarray, max_iterations: int = 100) -> List[np.ndarray]:
        """Numerical inverse kinematics for 3D arm."""
        solutions = []
        
        # Try multiple initial guesses
        initial_guesses = [
            np.zeros(self.num_joints),
            np.array([np.pi/4] * self.num_joints),
            np.array([-np.pi/4] * self.num_joints),
            np.random.uniform(-np.pi, np.pi, self.num_joints)
        ]
        
        for initial_guess in initial_guesses:
            joint_angles = initial_guess.copy()
            
            for _ in range(max_iterations):
                current_pos = self.forward_kinematics(joint_angles)
                error = target_position - current_pos
                
                if np.linalg.norm(error) < 1e-6:
                    if self.is_valid_configuration(joint_angles):
                        solutions.append(joint_angles.copy())
                    break
                    
                jacobian = self.get_jacobian(joint_angles)
                
                # Damped least squares
                damping = 0.01
                jacobian_pinv = jacobian.T @ np.linalg.inv(
                    jacobian @ jacobian.T + damping * np.eye(3)
                )
                
                delta_angles = jacobian_pinv @ error
                joint_angles += delta_angles
                
                # Clamp to joint limits
                for i, (min_angle, max_angle) in enumerate(self.joint_limits):
                    joint_angles[i] = np.clip(joint_angles[i], min_angle, max_angle)
                    
        return solutions
        
    def get_jacobian(self, joint_angles: np.ndarray) -> np.ndarray:
        """Compute 3D manipulator Jacobian matrix."""
        eps = 1e-6
        jacobian = np.zeros((3, len(joint_angles)))
        
        current_pos = self.forward_kinematics(joint_angles)
        
        for i in range(len(joint_angles)):
            perturbed_angles = joint_angles.copy()
            perturbed_angles[i] += eps
            perturbed_pos = self.forward_kinematics(perturbed_angles)
            jacobian[:, i] = (perturbed_pos - current_pos) / eps
            
        return jacobian
