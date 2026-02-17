"""DH (Denavit-Hartenberg) parameters for robot modeling."""

import numpy as np
from typing import List, Tuple, Optional
from dataclasses import dataclass


@dataclass
class DHParameter:
    """Denavit-Hartenberg parameter for a single joint.
    
    Attributes:
        a: Link length (distance along x-axis)
        alpha: Link twist (rotation around x-axis)
        d: Link offset (distance along z-axis)
        theta: Joint angle (rotation around z-axis)
    """
    a: float
    alpha: float
    d: float
    theta: float


class DHParameters:
    """Manager for DH parameters of a robot arm."""
    
    def __init__(self, dh_params: List[DHParameter]):
        """Initialize DH parameters.
        
        Args:
            dh_params: List of DH parameters for each joint.
        """
        self.dh_params = dh_params
        self.num_joints = len(dh_params)
        
    @classmethod
    def create_standard_6dof(cls) -> "DHParameters":
        """Create standard 6-DOF robot DH parameters.
        
        Returns:
            DHParameters instance for 6-DOF arm.
        """
        # Standard 6-DOF robot parameters (example)
        dh_params = [
            DHParameter(a=0.0, alpha=np.pi/2, d=0.1625, theta=0.0),
            DHParameter(a=-0.425, alpha=0.0, d=0.0, theta=0.0),
            DHParameter(a=-0.3922, alpha=0.0, d=0.0, theta=0.0),
            DHParameter(a=0.0, alpha=np.pi/2, d=0.1333, theta=0.0),
            DHParameter(a=0.0, alpha=-np.pi/2, d=0.0997, theta=0.0),
            DHParameter(a=0.0, alpha=0.0, d=0.0996, theta=0.0),
        ]
        return cls(dh_params)
        
    @classmethod
    def create_simple_3dof(cls) -> "DHParameters":
        """Create simple 3-DOF robot DH parameters.
        
        Returns:
            DHParameters instance for 3-DOF arm.
        """
        dh_params = [
            DHParameter(a=0.0, alpha=np.pi/2, d=0.1, theta=0.0),
            DHParameter(a=0.3, alpha=0.0, d=0.0, theta=0.0),
            DHParameter(a=0.2, alpha=0.0, d=0.0, theta=0.0),
        ]
        return cls(dh_params)
        
    def get_transformation_matrix(self, joint_angles: np.ndarray) -> np.ndarray:
        """Compute transformation matrix for given joint angles.
        
        Args:
            joint_angles: Joint angles in radians.
            
        Returns:
            4x4 transformation matrix.
        """
        T = np.eye(4)
        
        for i, dh_param in enumerate(self.dh_params):
            theta = joint_angles[i] + dh_param.theta
            
            cos_theta = np.cos(theta)
            sin_theta = np.sin(theta)
            cos_alpha = np.cos(dh_param.alpha)
            sin_alpha = np.sin(dh_param.alpha)
            
            T_i = np.array([
                [cos_theta, -sin_theta * cos_alpha, sin_theta * sin_alpha, dh_param.a * cos_theta],
                [sin_theta, cos_theta * cos_alpha, -cos_theta * sin_alpha, dh_param.a * sin_theta],
                [0, sin_alpha, cos_alpha, dh_param.d],
                [0, 0, 0, 1]
            ])
            
            T = T @ T_i
            
        return T
        
    def get_joint_positions(self, joint_angles: np.ndarray) -> List[np.ndarray]:
        """Get positions of all joints.
        
        Args:
            joint_angles: Joint angles in radians.
            
        Returns:
            List of joint positions [x, y, z].
        """
        positions = []
        T = np.eye(4)
        
        for i, dh_param in enumerate(self.dh_params):
            theta = joint_angles[i] + dh_param.theta
            
            cos_theta = np.cos(theta)
            sin_theta = np.sin(theta)
            cos_alpha = np.cos(dh_param.alpha)
            sin_alpha = np.sin(dh_param.alpha)
            
            T_i = np.array([
                [cos_theta, -sin_theta * cos_alpha, sin_theta * sin_alpha, dh_param.a * cos_theta],
                [sin_theta, cos_theta * cos_alpha, -cos_theta * sin_alpha, dh_param.a * sin_theta],
                [0, sin_alpha, cos_alpha, dh_param.d],
                [0, 0, 0, 1]
            ])
            
            T = T @ T_i
            positions.append(T[:3, 3])
            
        return positions
