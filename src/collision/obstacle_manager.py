"""Obstacle management for manipulation planning."""

import numpy as np
from typing import List, Optional, Dict, Any, Tuple
import logging
from .collision_detector import Obstacle

logger = logging.getLogger(__name__)


class ObstacleManager:
    """Manager for obstacles in the workspace."""
    
    def __init__(self, config: Optional[Dict[str, Any]] = None):
        """Initialize obstacle manager.
        
        Args:
            config: Optional configuration dictionary.
        """
        self.config = config or {}
        self.obstacles: List[Obstacle] = []
        
        # Workspace bounds
        self.workspace_bounds = self.config.get("workspace_bounds", {
            "x_min": -5.0, "x_max": 5.0,
            "y_min": -5.0, "y_max": 5.0,
            "z_min": -2.0, "z_max": 2.0
        })
        
        logger.info("Initialized obstacle manager")
        
    def add_obstacle(
        self, 
        position: np.ndarray, 
        radius: float, 
        obstacle_type: str = "sphere"
    ) -> Obstacle:
        """Add obstacle to workspace.
        
        Args:
            position: Obstacle position [x, y] or [x, y, z].
            radius: Obstacle radius.
            obstacle_type: Type of obstacle.
            
        Returns:
            Created obstacle.
        """
        obstacle = Obstacle(position=position, radius=radius, obstacle_type=obstacle_type)
        self.obstacles.append(obstacle)
        
        logger.info(f"Added {obstacle_type} obstacle at {position} with radius {radius}")
        return obstacle
        
    def remove_obstacle(self, obstacle: Obstacle) -> bool:
        """Remove obstacle from workspace.
        
        Args:
            obstacle: Obstacle to remove.
            
        Returns:
            True if obstacle was removed.
        """
        if obstacle in self.obstacles:
            self.obstacles.remove(obstacle)
            logger.info(f"Removed obstacle at {obstacle.position}")
            return True
        return False
        
    def clear_obstacles(self):
        """Clear all obstacles."""
        self.obstacles.clear()
        logger.info("Cleared all obstacles")
        
    def get_obstacles(self) -> List[Obstacle]:
        """Get list of all obstacles.
        
        Returns:
            List of obstacles.
        """
        return self.obstacles.copy()
        
    def create_random_obstacles(
        self, 
        num_obstacles: int, 
        min_radius: float = 0.1, 
        max_radius: float = 0.3
    ) -> List[Obstacle]:
        """Create random obstacles in workspace.
        
        Args:
            num_obstacles: Number of obstacles to create.
            min_radius: Minimum obstacle radius.
            max_radius: Maximum obstacle radius.
            
        Returns:
            List of created obstacles.
        """
        obstacles = []
        
        for _ in range(num_obstacles):
            # Random position within workspace bounds
            x = np.random.uniform(
                self.workspace_bounds["x_min"], 
                self.workspace_bounds["x_max"]
            )
            y = np.random.uniform(
                self.workspace_bounds["y_min"], 
                self.workspace_bounds["y_max"]
            )
            
            # Check if 3D workspace
            if "z_min" in self.workspace_bounds and "z_max" in self.workspace_bounds:
                z = np.random.uniform(
                    self.workspace_bounds["z_min"], 
                    self.workspace_bounds["z_max"]
                )
                position = np.array([x, y, z])
            else:
                position = np.array([x, y])
                
            # Random radius
            radius = np.random.uniform(min_radius, max_radius)
            
            obstacle = self.add_obstacle(position, radius)
            obstacles.append(obstacle)
            
        logger.info(f"Created {num_obstacles} random obstacles")
        return obstacles
        
    def create_scenario_obstacles(self, scenario: str) -> List[Obstacle]:
        """Create predefined obstacle scenarios.
        
        Args:
            scenario: Scenario name ("simple", "cluttered", "narrow_passage").
            
        Returns:
            List of created obstacles.
        """
        obstacles = []
        
        if scenario == "simple":
            # Simple scenario with few obstacles
            obstacles.append(self.add_obstacle(np.array([2.0, 1.0]), 0.2))
            obstacles.append(self.add_obstacle(np.array([-1.5, 2.0]), 0.15))
            
        elif scenario == "cluttered":
            # Cluttered scenario with many obstacles
            positions = [
                np.array([1.0, 0.5]), np.array([-1.0, 1.5]), np.array([2.5, -1.0]),
                np.array([-2.0, -1.5]), np.array([0.5, 2.5]), np.array([-1.5, -0.5]),
                np.array([3.0, 1.5]), np.array([-2.5, 2.0])
            ]
            radii = [0.15, 0.2, 0.1, 0.18, 0.12, 0.16, 0.14, 0.13]
            
            for pos, radius in zip(positions, radii):
                obstacles.append(self.add_obstacle(pos, radius))
                
        elif scenario == "narrow_passage":
            # Narrow passage scenario
            obstacles.append(self.add_obstacle(np.array([0.0, 1.0]), 0.3))
            obstacles.append(self.add_obstacle(np.array([0.0, -1.0]), 0.3))
            
        else:
            logger.warning(f"Unknown scenario: {scenario}")
            
        logger.info(f"Created {scenario} scenario with {len(obstacles)} obstacles")
        return obstacles
        
    def is_position_free(self, position: np.ndarray, radius: float = 0.1) -> bool:
        """Check if position is free of obstacles.
        
        Args:
            position: Position to check.
            radius: Safety radius around position.
            
        Returns:
            True if position is free.
        """
        for obstacle in self.obstacles:
            distance = np.linalg.norm(position - obstacle.position)
            if distance < (radius + obstacle.radius):
                return False
        return True
        
    def get_obstacle_density(self, region_bounds: Dict[str, float]) -> float:
        """Get obstacle density in a region.
        
        Args:
            region_bounds: Region bounds {"x_min", "x_max", "y_min", "y_max"}.
            
        Returns:
            Obstacle density (obstacles per unit area).
        """
        region_area = (
            (region_bounds["x_max"] - region_bounds["x_min"]) * 
            (region_bounds["y_max"] - region_bounds["y_min"])
        )
        
        obstacles_in_region = 0
        for obstacle in self.obstacles:
            pos = obstacle.position
            if (region_bounds["x_min"] <= pos[0] <= region_bounds["x_max"] and
                region_bounds["y_min"] <= pos[1] <= region_bounds["y_max"]):
                obstacles_in_region += 1
                
        return obstacles_in_region / region_area if region_area > 0 else 0.0
        
    def visualize_obstacles(self) -> Dict[str, Any]:
        """Get obstacle data for visualization.
        
        Returns:
            Dictionary with obstacle visualization data.
        """
        obstacle_data = {
            "positions": [],
            "radii": [],
            "types": []
        }
        
        for obstacle in self.obstacles:
            obstacle_data["positions"].append(obstacle.position.tolist())
            obstacle_data["radii"].append(obstacle.radius)
            obstacle_data["types"].append(obstacle.obstacle_type)
            
        return obstacle_data
