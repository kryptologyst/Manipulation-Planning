"""Mathematical utilities for manipulation planning."""

import numpy as np
from typing import Tuple, Union


def normalize_angle(angle: float) -> float:
    """Normalize angle to [-π, π].
    
    Args:
        angle: Input angle in radians.
        
    Returns:
        Normalized angle in [-π, π].
    """
    return np.arctan2(np.sin(angle), np.cos(angle))


def wrap_angle(angle: float, min_angle: float = -np.pi) -> float:
    """Wrap angle to [min_angle, min_angle + 2π).
    
    Args:
        angle: Input angle in radians.
        min_angle: Minimum angle of range.
        
    Returns:
        Wrapped angle.
    """
    return min_angle + ((angle - min_angle) % (2 * np.pi))


def rotation_matrix(angle: float, axis: str = 'z') -> np.ndarray:
    """Create rotation matrix for given angle and axis.
    
    Args:
        angle: Rotation angle in radians.
        axis: Rotation axis ('x', 'y', or 'z').
        
    Returns:
        3x3 rotation matrix.
    """
    cos_a = np.cos(angle)
    sin_a = np.sin(angle)
    
    if axis == 'x':
        return np.array([
            [1, 0, 0],
            [0, cos_a, -sin_a],
            [0, sin_a, cos_a]
        ])
    elif axis == 'y':
        return np.array([
            [cos_a, 0, sin_a],
            [0, 1, 0],
            [-sin_a, 0, cos_a]
        ])
    elif axis == 'z':
        return np.array([
            [cos_a, -sin_a, 0],
            [sin_a, cos_a, 0],
            [0, 0, 1]
        ])
    else:
        raise ValueError(f"Invalid axis: {axis}")


def homogeneous_transform(rotation: np.ndarray, translation: np.ndarray) -> np.ndarray:
    """Create homogeneous transformation matrix.
    
    Args:
        rotation: 3x3 rotation matrix.
        translation: 3D translation vector.
        
    Returns:
        4x4 homogeneous transformation matrix.
    """
    T = np.eye(4)
    T[:3, :3] = rotation
    T[:3, 3] = translation
    return T


def quaternion_to_rotation_matrix(quaternion: np.ndarray) -> np.ndarray:
    """Convert quaternion to rotation matrix.
    
    Args:
        quaternion: Quaternion as [w, x, y, z].
        
    Returns:
        3x3 rotation matrix.
    """
    w, x, y, z = quaternion
    
    return np.array([
        [1 - 2*(y**2 + z**2), 2*(x*y - w*z), 2*(x*z + w*y)],
        [2*(x*y + w*z), 1 - 2*(x**2 + z**2), 2*(y*z - w*x)],
        [2*(x*z - w*y), 2*(y*z + w*x), 1 - 2*(x**2 + y**2)]
    ])


def rotation_matrix_to_quaternion(rotation: np.ndarray) -> np.ndarray:
    """Convert rotation matrix to quaternion.
    
    Args:
        rotation: 3x3 rotation matrix.
        
    Returns:
        Quaternion as [w, x, y, z].
    """
    trace = np.trace(rotation)
    
    if trace > 0:
        s = np.sqrt(trace + 1.0) * 2
        w = 0.25 * s
        x = (rotation[2, 1] - rotation[1, 2]) / s
        y = (rotation[0, 2] - rotation[2, 0]) / s
        z = (rotation[1, 0] - rotation[0, 1]) / s
    elif rotation[0, 0] > rotation[1, 1] and rotation[0, 0] > rotation[2, 2]:
        s = np.sqrt(1.0 + rotation[0, 0] - rotation[1, 1] - rotation[2, 2]) * 2
        w = (rotation[2, 1] - rotation[1, 2]) / s
        x = 0.25 * s
        y = (rotation[0, 1] + rotation[1, 0]) / s
        z = (rotation[0, 2] + rotation[2, 0]) / s
    elif rotation[1, 1] > rotation[2, 2]:
        s = np.sqrt(1.0 + rotation[1, 1] - rotation[0, 0] - rotation[2, 2]) * 2
        w = (rotation[0, 2] - rotation[2, 0]) / s
        x = (rotation[0, 1] + rotation[1, 0]) / s
        y = 0.25 * s
        z = (rotation[1, 2] + rotation[2, 1]) / s
    else:
        s = np.sqrt(1.0 + rotation[2, 2] - rotation[0, 0] - rotation[1, 1]) * 2
        w = (rotation[1, 0] - rotation[0, 1]) / s
        x = (rotation[0, 2] + rotation[2, 0]) / s
        y = (rotation[1, 2] + rotation[2, 1]) / s
        z = 0.25 * s
        
    return np.array([w, x, y, z])


def interpolate_poses(pose1: np.ndarray, pose2: np.ndarray, t: float) -> np.ndarray:
    """Interpolate between two poses.
    
    Args:
        pose1: First pose [x, y, z, qw, qx, qy, qz].
        pose2: Second pose [x, y, z, qw, qx, qy, qz].
        t: Interpolation parameter [0, 1].
        
    Returns:
        Interpolated pose.
    """
    # Linear interpolation for position
    pos1 = pose1[:3]
    pos2 = pose2[:3]
    interpolated_pos = pos1 + t * (pos2 - pos1)
    
    # Spherical interpolation for quaternion
    quat1 = pose1[3:]
    quat2 = pose2[3:]
    
    # Normalize quaternions
    quat1 = quat1 / np.linalg.norm(quat1)
    quat2 = quat2 / np.linalg.norm(quat2)
    
    # SLERP
    dot = np.dot(quat1, quat2)
    
    # If dot product is negative, slerp will take the shorter path
    if dot < 0.0:
        quat2 = -quat2
        dot = -dot
        
    if dot > 0.9995:
        # Linear interpolation for very close quaternions
        interpolated_quat = quat1 + t * (quat2 - quat1)
    else:
        theta = np.arccos(np.abs(dot))
        sin_theta = np.sin(theta)
        
        interpolated_quat = (
            np.sin((1 - t) * theta) / sin_theta * quat1 +
            np.sin(t * theta) / sin_theta * quat2
        )
        
    return np.concatenate([interpolated_pos, interpolated_quat])


def compute_jacobian_numerical(
    robot_arm, 
    config: np.ndarray, 
    eps: float = 1e-6
) -> np.ndarray:
    """Compute manipulator Jacobian numerically.
    
    Args:
        robot_arm: Robot arm model.
        config: Joint configuration.
        eps: Perturbation step size.
        
    Returns:
        Jacobian matrix.
    """
    current_pos = robot_arm.forward_kinematics(config)
    jacobian = np.zeros((len(current_pos), len(config)))
    
    for i in range(len(config)):
        perturbed_config = config.copy()
        perturbed_config[i] += eps
        
        perturbed_pos = robot_arm.forward_kinematics(perturbed_config)
        jacobian[:, i] = (perturbed_pos - current_pos) / eps
        
    return jacobian
