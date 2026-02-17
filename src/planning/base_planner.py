"""Base planner interface for manipulation planning."""

from abc import ABC, abstractmethod
from typing import List, Optional, Tuple, Dict, Any
import numpy as np
import logging

logger = logging.getLogger(__name__)


class BasePlanner(ABC):
    """Abstract base class for manipulation planners."""
    
    def __init__(self, robot_arm, config: Optional[Dict[str, Any]] = None):
        """Initialize planner.
        
        Args:
            robot_arm: Robot arm model.
            config: Optional configuration dictionary.
        """
        self.robot_arm = robot_arm
        self.config = config or {}
        self.name = self.__class__.__name__
        
    @abstractmethod
    def plan(
        self, 
        start_config: np.ndarray, 
        goal_config: np.ndarray,
        obstacles: Optional[List] = None
    ) -> Optional[List[np.ndarray]]:
        """Plan a path from start to goal configuration.
        
        Args:
            start_config: Starting joint configuration.
            goal_config: Goal joint configuration.
            obstacles: Optional list of obstacles.
            
        Returns:
            List of joint configurations forming the path, or None if no path found.
        """
        pass
        
    def is_collision_free(self, config: np.ndarray, obstacles: Optional[List] = None) -> bool:
        """Check if configuration is collision-free.
        
        Args:
            config: Joint configuration to check.
            obstacles: Optional list of obstacles.
            
        Returns:
            True if configuration is collision-free.
        """
        # Basic implementation - can be overridden
        if obstacles is None:
            return True
            
        # Check joint limits
        if not self.robot_arm.is_valid_configuration(config):
            return False
            
        # TODO: Add collision detection with obstacles
        return True
        
    def interpolate_path(self, path: List[np.ndarray], num_points: int = 50) -> List[np.ndarray]:
        """Interpolate path for smoother motion.
        
        Args:
            path: List of waypoints.
            num_points: Number of interpolation points.
            
        Returns:
            Interpolated path.
        """
        if len(path) < 2:
            return path
            
        interpolated = []
        
        for i in range(len(path) - 1):
            start = path[i]
            end = path[i + 1]
            
            # Linear interpolation in joint space
            for t in np.linspace(0, 1, num_points // (len(path) - 1) + 1):
                interpolated_config = start + t * (end - start)
                interpolated.append(interpolated_config)
                
        return interpolated
        
    def validate_path(self, path: List[np.ndarray], obstacles: Optional[List] = None) -> bool:
        """Validate entire path for collisions.
        
        Args:
            path: Path to validate.
            obstacles: Optional obstacles.
            
        Returns:
            True if path is valid.
        """
        for config in path:
            if not self.is_collision_free(config, obstacles):
                return False
        return True
