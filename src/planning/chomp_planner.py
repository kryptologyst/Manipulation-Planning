"""CHOMP (Covariant Hamiltonian Optimization for Motion Planning) implementation."""

import numpy as np
from typing import List, Optional, Dict, Any
import logging
from scipy.optimize import minimize
from .base_planner import BasePlanner

logger = logging.getLogger(__name__)


class CHOMPPlanner(BasePlanner):
    """CHOMP planner for smooth trajectory optimization."""
    
    def __init__(self, robot_arm, config: Optional[Dict[str, Any]] = None):
        """Initialize CHOMP planner.
        
        Args:
            robot_arm: Robot arm model.
            config: Configuration dictionary with parameters:
                - num_waypoints: Number of waypoints in trajectory (default: 20)
                - smoothness_weight: Weight for smoothness term (default: 1.0)
                - obstacle_weight: Weight for obstacle avoidance (default: 1.0)
                - max_iterations: Maximum optimization iterations (default: 100)
        """
        super().__init__(robot_arm, config)
        
        self.num_waypoints = self.config.get("num_waypoints", 20)
        self.smoothness_weight = self.config.get("smoothness_weight", 1.0)
        self.obstacle_weight = self.config.get("obstacle_weight", 1.0)
        self.max_iterations = self.config.get("max_iterations", 100)
        
        logger.info(f"Initialized {self.name} with {self.num_waypoints} waypoints")
        
    def plan(
        self, 
        start_config: np.ndarray, 
        goal_config: np.ndarray,
        obstacles: Optional[List] = None
    ) -> Optional[List[np.ndarray]]:
        """Plan smooth trajectory using CHOMP.
        
        Args:
            start_config: Starting joint configuration.
            goal_config: Goal joint configuration.
            obstacles: Optional list of obstacles.
            
        Returns:
            Optimized trajectory as list of joint configurations.
        """
        logger.info(f"Planning CHOMP trajectory from {start_config} to {goal_config}")
        
        # Initialize trajectory with linear interpolation
        initial_trajectory = self._initialize_trajectory(start_config, goal_config)
        
        # Flatten trajectory for optimization
        x0 = initial_trajectory.flatten()
        
        # Define objective function
        def objective(x):
            trajectory = x.reshape(self.num_waypoints, -1)
            return self._compute_cost(trajectory, obstacles)
            
        # Define constraints
        constraints = self._get_constraints(start_config, goal_config)
        
        # Optimize trajectory
        result = minimize(
            objective,
            x0,
            method='SLSQP',
            constraints=constraints,
            options={'maxiter': self.max_iterations}
        )
        
        if not result.success:
            logger.warning(f"CHOMP optimization failed: {result.message}")
            return None
            
        # Reshape optimized trajectory
        optimized_trajectory = result.x.reshape(self.num_waypoints, -1)
        
        # Validate trajectory
        if not self.validate_path(optimized_trajectory.tolist(), obstacles):
            logger.warning("Optimized trajectory contains collisions")
            return None
            
        logger.info(f"CHOMP optimization completed successfully")
        return optimized_trajectory.tolist()
        
    def _initialize_trajectory(self, start_config: np.ndarray, goal_config: np.ndarray) -> np.ndarray:
        """Initialize trajectory with linear interpolation."""
        trajectory = np.zeros((self.num_waypoints, len(start_config)))
        
        for i in range(self.num_waypoints):
            t = i / (self.num_waypoints - 1)
            trajectory[i] = start_config + t * (goal_config - start_config)
            
        return trajectory
        
    def _compute_cost(self, trajectory: np.ndarray, obstacles: Optional[List]) -> float:
        """Compute CHOMP cost function."""
        smoothness_cost = self._compute_smoothness_cost(trajectory)
        obstacle_cost = self._compute_obstacle_cost(trajectory, obstacles)
        
        total_cost = (
            self.smoothness_weight * smoothness_cost + 
            self.obstacle_weight * obstacle_cost
        )
        
        return total_cost
        
    def _compute_smoothness_cost(self, trajectory: np.ndarray) -> float:
        """Compute smoothness cost (acceleration penalty)."""
        if len(trajectory) < 3:
            return 0.0
            
        # Compute accelerations
        accelerations = np.diff(trajectory, n=2, axis=0)
        
        # Sum of squared accelerations
        smoothness_cost = np.sum(accelerations ** 2)
        
        return smoothness_cost
        
    def _compute_obstacle_cost(self, trajectory: np.ndarray, obstacles: Optional[List]) -> float:
        """Compute obstacle avoidance cost."""
        if obstacles is None:
            return 0.0
            
        obstacle_cost = 0.0
        
        for waypoint in trajectory:
            # Compute distance to nearest obstacle
            min_distance = float('inf')
            
            for obstacle in obstacles:
                distance = self._distance_to_obstacle(waypoint, obstacle)
                min_distance = min(min_distance, distance)
                
            # Cost increases as distance decreases
            if min_distance < 1.0:  # Within influence radius
                obstacle_cost += 1.0 / (min_distance + 1e-6)
                
        return obstacle_cost
        
    def _distance_to_obstacle(self, config: np.ndarray, obstacle) -> float:
        """Compute distance from configuration to obstacle."""
        # Simplified obstacle model - can be extended
        if hasattr(obstacle, 'position'):
            # Point obstacle
            end_effector_pos = self.robot_arm.forward_kinematics(config)
            return np.linalg.norm(end_effector_pos - obstacle.position)
        else:
            # Default distance
            return 1.0
            
    def _get_constraints(self, start_config: np.ndarray, goal_config: np.ndarray) -> List[Dict]:
        """Get optimization constraints."""
        constraints = []
        
        # Start and goal constraints
        def start_constraint(x):
            trajectory = x.reshape(self.num_waypoints, -1)
            return trajectory[0] - start_config
            
        def goal_constraint(x):
            trajectory = x.reshape(self.num_waypoints, -1)
            return trajectory[-1] - goal_config
            
        constraints.append({
            'type': 'eq',
            'fun': start_constraint
        })
        
        constraints.append({
            'type': 'eq',
            'fun': goal_constraint
        })
        
        # Joint limit constraints
        for i in range(self.num_waypoints):
            for j in range(len(start_config)):
                min_angle, max_angle = self.robot_arm.joint_limits[j]
                
                def joint_limit_constraint(x, waypoint_idx=i, joint_idx=j):
                    trajectory = x.reshape(self.num_waypoints, -1)
                    return trajectory[waypoint_idx, joint_idx] - min_angle
                    
                def joint_limit_constraint_upper(x, waypoint_idx=i, joint_idx=j):
                    trajectory = x.reshape(self.num_waypoints, -1)
                    return max_angle - trajectory[waypoint_idx, joint_idx]
                    
                constraints.append({
                    'type': 'ineq',
                    'fun': joint_limit_constraint
                })
                
                constraints.append({
                    'type': 'ineq',
                    'fun': joint_limit_constraint_upper
                })
                
        return constraints
