"""Trajectory optimization using direct collocation."""

import numpy as np
from typing import List, Optional, Dict, Any, Callable
import logging
from scipy.optimize import minimize
from .base_planner import BasePlanner

logger = logging.getLogger(__name__)


class TrajectoryOptimizer(BasePlanner):
    """Trajectory optimizer using direct collocation method."""
    
    def __init__(self, robot_arm, config: Optional[Dict[str, Any]] = None):
        """Initialize trajectory optimizer.
        
        Args:
            robot_arm: Robot arm model.
            config: Configuration dictionary with parameters:
                - num_segments: Number of trajectory segments (default: 10)
                - segment_duration: Duration of each segment (default: 0.1)
                - smoothness_weight: Weight for smoothness (default: 1.0)
                - obstacle_weight: Weight for obstacle avoidance (default: 1.0)
                - velocity_weight: Weight for velocity limits (default: 1.0)
        """
        super().__init__(robot_arm, config)
        
        self.num_segments = self.config.get("num_segments", 10)
        self.segment_duration = self.config.get("segment_duration", 0.1)
        self.smoothness_weight = self.config.get("smoothness_weight", 1.0)
        self.obstacle_weight = self.config.get("obstacle_weight", 1.0)
        self.velocity_weight = self.config.get("velocity_weight", 1.0)
        
        # State variables: [q1, q2, ..., qn, qd1, qd2, ..., qdn]
        self.state_dim = 2 * robot_arm.num_joints
        
        logger.info(f"Initialized {self.name} with {self.num_segments} segments")
        
    def plan(
        self, 
        start_config: np.ndarray, 
        goal_config: np.ndarray,
        obstacles: Optional[List] = None
    ) -> Optional[List[np.ndarray]]:
        """Plan optimized trajectory using direct collocation.
        
        Args:
            start_config: Starting joint configuration.
            goal_config: Goal joint configuration.
            obstacles: Optional list of obstacles.
            
        Returns:
            Optimized trajectory as list of joint configurations.
        """
        logger.info(f"Planning optimized trajectory from {start_config} to {goal_config}")
        
        # Initialize trajectory
        initial_trajectory = self._initialize_trajectory(start_config, goal_config)
        
        # Flatten for optimization
        x0 = initial_trajectory.flatten()
        
        # Define objective function
        def objective(x):
            trajectory = x.reshape(self.num_segments + 1, self.state_dim)
            return self._compute_cost(trajectory, obstacles)
            
        # Define constraints
        constraints = self._get_constraints(start_config, goal_config)
        
        # Optimize
        result = minimize(
            objective,
            x0,
            method='SLSQP',
            constraints=constraints,
            options={'maxiter': 200}
        )
        
        if not result.success:
            logger.warning(f"Trajectory optimization failed: {result.message}")
            return None
            
        # Extract optimized trajectory
        optimized_trajectory = result.x.reshape(self.num_segments + 1, self.state_dim)
        
        # Extract joint positions
        joint_trajectory = optimized_trajectory[:, :self.robot_arm.num_joints]
        
        logger.info(f"Trajectory optimization completed successfully")
        return joint_trajectory.tolist()
        
    def _initialize_trajectory(self, start_config: np.ndarray, goal_config: np.ndarray) -> np.ndarray:
        """Initialize trajectory with linear interpolation."""
        trajectory = np.zeros((self.num_segments + 1, self.state_dim))
        
        for i in range(self.num_segments + 1):
            t = i / self.num_segments
            
            # Interpolate positions
            positions = start_config + t * (goal_config - start_config)
            
            # Initialize velocities (simple linear interpolation)
            velocities = (goal_config - start_config) / (self.num_segments * self.segment_duration)
            
            trajectory[i, :self.robot_arm.num_joints] = positions
            trajectory[i, self.robot_arm.num_joints:] = velocities
            
        return trajectory
        
    def _compute_cost(self, trajectory: np.ndarray, obstacles: Optional[List]) -> float:
        """Compute trajectory cost."""
        smoothness_cost = self._compute_smoothness_cost(trajectory)
        obstacle_cost = self._compute_obstacle_cost(trajectory, obstacles)
        velocity_cost = self._compute_velocity_cost(trajectory)
        
        total_cost = (
            self.smoothness_weight * smoothness_cost +
            self.obstacle_weight * obstacle_cost +
            self.velocity_weight * velocity_cost
        )
        
        return total_cost
        
    def _compute_smoothness_cost(self, trajectory: np.ndarray) -> float:
        """Compute smoothness cost (jerk penalty)."""
        if len(trajectory) < 3:
            return 0.0
            
        # Compute jerks (third derivative of position)
        positions = trajectory[:, :self.robot_arm.num_joints]
        jerks = np.diff(positions, n=3, axis=0)
        
        smoothness_cost = np.sum(jerks ** 2)
        return smoothness_cost
        
    def _compute_obstacle_cost(self, trajectory: np.ndarray, obstacles: Optional[List]) -> float:
        """Compute obstacle avoidance cost."""
        if obstacles is None:
            return 0.0
            
        obstacle_cost = 0.0
        
        for i in range(len(trajectory)):
            positions = trajectory[i, :self.robot_arm.num_joints]
            
            # Compute distance to nearest obstacle
            min_distance = float('inf')
            
            for obstacle in obstacles:
                distance = self._distance_to_obstacle(positions, obstacle)
                min_distance = min(min_distance, distance)
                
            # Cost increases as distance decreases
            if min_distance < 1.0:
                obstacle_cost += 1.0 / (min_distance + 1e-6)
                
        return obstacle_cost
        
    def _compute_velocity_cost(self, trajectory: np.ndarray) -> float:
        """Compute velocity limit penalty."""
        velocities = trajectory[:, self.robot_arm.num_joints:]
        velocity_cost = 0.0
        
        # Penalize velocities that exceed limits
        max_velocity = 2.0  # rad/s - can be made configurable
        
        for i in range(len(velocities)):
            for j in range(self.robot_arm.num_joints):
                velocity = abs(velocities[i, j])
                if velocity > max_velocity:
                    velocity_cost += (velocity - max_velocity) ** 2
                    
        return velocity_cost
        
    def _distance_to_obstacle(self, config: np.ndarray, obstacle) -> float:
        """Compute distance from configuration to obstacle."""
        if hasattr(obstacle, 'position'):
            end_effector_pos = self.robot_arm.forward_kinematics(config)
            return np.linalg.norm(end_effector_pos - obstacle.position)
        else:
            return 1.0
            
    def _get_constraints(self, start_config: np.ndarray, goal_config: np.ndarray) -> List[Dict]:
        """Get optimization constraints."""
        constraints = []
        
        # Start and goal constraints
        def start_constraint(x):
            trajectory = x.reshape(self.num_segments + 1, self.state_dim)
            positions = trajectory[0, :self.robot_arm.num_joints]
            return positions - start_config
            
        def goal_constraint(x):
            trajectory = x.reshape(self.num_segments + 1, self.state_dim)
            positions = trajectory[-1, :self.robot_arm.num_joints]
            return positions - goal_config
            
        constraints.append({
            'type': 'eq',
            'fun': start_constraint
        })
        
        constraints.append({
            'type': 'eq',
            'fun': goal_constraint
        })
        
        # Dynamics constraints (simplified)
        def dynamics_constraint(x):
            trajectory = x.reshape(self.num_segments + 1, self.state_dim)
            constraint_violations = []
            
            for i in range(self.num_segments):
                # Current state
                q_curr = trajectory[i, :self.robot_arm.num_joints]
                qd_curr = trajectory[i, self.robot_arm.num_joints:]
                
                # Next state
                q_next = trajectory[i + 1, :self.robot_arm.num_joints]
                qd_next = trajectory[i + 1, self.robot_arm.num_joints:]
                
                # Simple dynamics: q_next = q_curr + qd_curr * dt
                dt = self.segment_duration
                q_predicted = q_curr + qd_curr * dt
                
                constraint_violations.extend(q_next - q_predicted)
                
            return np.array(constraint_violations)
            
        constraints.append({
            'type': 'eq',
            'fun': dynamics_constraint
        })
        
        # Joint limit constraints
        for i in range(self.num_segments + 1):
            for j in range(self.robot_arm.num_joints):
                min_angle, max_angle = self.robot_arm.joint_limits[j]
                
                def joint_limit_constraint(x, waypoint_idx=i, joint_idx=j):
                    trajectory = x.reshape(self.num_segments + 1, self.state_dim)
                    return trajectory[waypoint_idx, joint_idx] - min_angle
                    
                def joint_limit_constraint_upper(x, waypoint_idx=i, joint_idx=j):
                    trajectory = x.reshape(self.num_segments + 1, self.state_dim)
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
