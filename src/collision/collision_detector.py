"""Collision detection for manipulation planning."""

import numpy as np
from typing import List, Tuple, Optional, Dict, Any
import logging
from dataclasses import dataclass

logger = logging.getLogger(__name__)


@dataclass
class Obstacle:
    """Simple obstacle representation."""
    position: np.ndarray
    radius: float
    obstacle_type: str = "sphere"


class CollisionDetector:
    """Collision detection for robot configurations."""
    
    def __init__(self, robot_arm, config: Optional[Dict[str, Any]] = None):
        """Initialize collision detector.
        
        Args:
            robot_arm: Robot arm model.
            config: Optional configuration dictionary.
        """
        self.robot_arm = robot_arm
        self.config = config or {}
        
        # Safety margins
        self.link_radius = self.config.get("link_radius", 0.05)
        self.end_effector_radius = self.config.get("end_effector_radius", 0.1)
        
        logger.info(f"Initialized collision detector for {robot_arm.name}")
        
    def is_collision_free(
        self, 
        config: np.ndarray, 
        obstacles: List[Obstacle]
    ) -> bool:
        """Check if configuration is collision-free.
        
        Args:
            config: Joint configuration to check.
            obstacles: List of obstacles in workspace.
            
        Returns:
            True if configuration is collision-free.
        """
        # Check joint limits
        if not self.robot_arm.is_valid_configuration(config):
            return False
            
        # Check self-collision
        if self._check_self_collision(config):
            return False
            
        # Check obstacle collision
        if self._check_obstacle_collision(config, obstacles):
            return False
            
        return True
        
    def _check_self_collision(self, config: np.ndarray) -> bool:
        """Check for self-collision between robot links."""
        # Simplified self-collision check
        # In practice, this would use more sophisticated methods
        
        # Get joint positions
        if hasattr(self.robot_arm, 'dh_params'):
            # 3D arm with DH parameters
            joint_positions = self.robot_arm.get_joint_positions(config)
        else:
            # 2D arm - compute joint positions
            joint_positions = self._compute_2d_joint_positions(config)
            
        # Check distances between non-adjacent links
        for i in range(len(joint_positions) - 2):
            for j in range(i + 2, len(joint_positions)):
                distance = np.linalg.norm(joint_positions[i] - joint_positions[j])
                min_distance = 2 * self.link_radius
                
                if distance < min_distance:
                    return True
                    
        return False
        
    def _check_obstacle_collision(self, config: np.ndarray, obstacles: List[Obstacle]) -> bool:
        """Check collision with obstacles."""
        if not obstacles:
            return False
            
        # Get joint positions
        if hasattr(self.robot_arm, 'dh_params'):
            joint_positions = self.robot_arm.get_joint_positions(config)
        else:
            joint_positions = self._compute_2d_joint_positions(config)
            
        # Check each link against obstacles
        for i in range(len(joint_positions) - 1):
            link_start = joint_positions[i]
            link_end = joint_positions[i + 1]
            
            for obstacle in obstacles:
                if self._check_link_obstacle_collision(link_start, link_end, obstacle):
                    return True
                    
        # Check end-effector
        end_effector_pos = self.robot_arm.forward_kinematics(config)
        for obstacle in obstacles:
            distance = np.linalg.norm(end_effector_pos - obstacle.position)
            if distance < (self.end_effector_radius + obstacle.radius):
                return True
                
        return False
        
    def _check_link_obstacle_collision(
        self, 
        link_start: np.ndarray, 
        link_end: np.ndarray, 
        obstacle: Obstacle
    ) -> bool:
        """Check collision between link segment and obstacle."""
        # Distance from point to line segment
        distance = self._point_to_line_distance(obstacle.position, link_start, link_end)
        
        return distance < (self.link_radius + obstacle.radius)
        
    def _point_to_line_distance(
        self, 
        point: np.ndarray, 
        line_start: np.ndarray, 
        line_end: np.ndarray
    ) -> float:
        """Compute distance from point to line segment."""
        # Vector from line_start to line_end
        line_vec = line_end - line_start
        line_len = np.linalg.norm(line_vec)
        
        if line_len < 1e-6:
            # Degenerate line segment
            return np.linalg.norm(point - line_start)
            
        # Vector from line_start to point
        point_vec = point - line_start
        
        # Project point onto line
        t = np.dot(point_vec, line_vec) / (line_len ** 2)
        t = np.clip(t, 0.0, 1.0)
        
        # Closest point on line segment
        closest_point = line_start + t * line_vec
        
        # Distance from point to closest point on line
        return np.linalg.norm(point - closest_point)
        
    def _compute_2d_joint_positions(self, config: np.ndarray) -> List[np.ndarray]:
        """Compute joint positions for 2D arm."""
        positions = [np.array([0.0, 0.0])]  # Base position
        
        x, y = 0.0, 0.0
        cumulative_angle = 0.0
        
        for i, (length, angle) in enumerate(zip(self.robot_arm.link_lengths, config)):
            cumulative_angle += angle
            x += length * np.cos(cumulative_angle)
            y += length * np.sin(cumulative_angle)
            positions.append(np.array([x, y]))
            
        return positions
        
    def get_collision_distance(self, config: np.ndarray, obstacles: List[Obstacle]) -> float:
        """Get minimum distance to collision."""
        min_distance = float('inf')
        
        # Check joint limits
        for i, (min_angle, max_angle) in enumerate(self.robot_arm.joint_limits):
            if config[i] < min_angle:
                min_distance = min(min_distance, min_angle - config[i])
            elif config[i] > max_angle:
                min_distance = min(min_distance, config[i] - max_angle)
                
        # Check obstacle distances
        if obstacles:
            if hasattr(self.robot_arm, 'dh_params'):
                joint_positions = self.robot_arm.get_joint_positions(config)
            else:
                joint_positions = self._compute_2d_joint_positions(config)
                
            for i in range(len(joint_positions) - 1):
                link_start = joint_positions[i]
                link_end = joint_positions[i + 1]
                
                for obstacle in obstacles:
                    distance = self._point_to_line_distance(obstacle.position, link_start, link_end)
                    collision_distance = distance - (self.link_radius + obstacle.radius)
                    min_distance = min(min_distance, collision_distance)
                    
        return min_distance
