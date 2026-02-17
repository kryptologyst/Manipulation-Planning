"""RRT* planner for manipulation planning."""

import numpy as np
import random
from typing import List, Optional, Tuple, Dict, Any
import logging
from .base_planner import BasePlanner

logger = logging.getLogger(__name__)


class RRTPlanner(BasePlanner):
    """RRT* planner for manipulation planning."""
    
    def __init__(self, robot_arm, config: Optional[Dict[str, Any]] = None):
        """Initialize RRT* planner.
        
        Args:
            robot_arm: Robot arm model.
            config: Configuration dictionary with parameters:
                - max_iterations: Maximum number of iterations (default: 1000)
                - step_size: Step size for tree expansion (default: 0.1)
                - goal_threshold: Distance threshold to goal (default: 0.1)
                - rewire_radius: Radius for rewiring in RRT* (default: 0.5)
        """
        super().__init__(robot_arm, config)
        
        self.max_iterations = self.config.get("max_iterations", 1000)
        self.step_size = self.config.get("step_size", 0.1)
        self.goal_threshold = self.config.get("goal_threshold", 0.1)
        self.rewire_radius = self.config.get("rewire_radius", 0.5)
        
        logger.info(f"Initialized {self.name} with max_iterations={self.max_iterations}")
        
    def plan(
        self, 
        start_config: np.ndarray, 
        goal_config: np.ndarray,
        obstacles: Optional[List] = None
    ) -> Optional[List[np.ndarray]]:
        """Plan path using RRT* algorithm.
        
        Args:
            start_config: Starting joint configuration.
            goal_config: Goal joint configuration.
            obstacles: Optional list of obstacles.
            
        Returns:
            Path as list of joint configurations, or None if no path found.
        """
        logger.info(f"Planning path from {start_config} to {goal_config}")
        
        # Initialize tree
        tree = {}
        tree[0] = {
            'config': start_config.copy(),
            'parent': None,
            'cost': 0.0
        }
        
        goal_node = None
        
        for iteration in range(self.max_iterations):
            # Sample random configuration
            if random.random() < 0.1:  # 10% chance to sample goal
                random_config = goal_config.copy()
            else:
                random_config = self._sample_random_config()
                
            # Find nearest node in tree
            nearest_node_id = self._find_nearest_node(tree, random_config)
            nearest_config = tree[nearest_node_id]['config']
            
            # Extend tree towards random configuration
            new_config = self._extend_towards(nearest_config, random_config)
            
            if self.is_collision_free(new_config, obstacles):
                # Find nodes within rewiring radius
                nearby_nodes = self._find_nearby_nodes(tree, new_config, self.rewire_radius)
                
                # Choose best parent
                best_parent_id = nearest_node_id
                best_cost = tree[nearest_node_id]['cost'] + self._distance(nearest_config, new_config)
                
                for node_id in nearby_nodes:
                    if node_id == nearest_node_id:
                        continue
                        
                    node_config = tree[node_id]['config']
                    cost = tree[node_id]['cost'] + self._distance(node_config, new_config)
                    
                    if cost < best_cost:
                        best_parent_id = node_id
                        best_cost = cost
                        
                # Add new node to tree
                new_node_id = len(tree)
                tree[new_node_id] = {
                    'config': new_config,
                    'parent': best_parent_id,
                    'cost': best_cost
                }
                
                # Rewire nearby nodes
                for node_id in nearby_nodes:
                    if node_id == best_parent_id:
                        continue
                        
                    node_config = tree[node_id]['config']
                    new_cost = best_cost + self._distance(new_config, node_config)
                    
                    if new_cost < tree[node_id]['cost']:
                        tree[node_id]['parent'] = new_node_id
                        tree[node_id]['cost'] = new_cost
                        
                # Check if goal is reached
                if self._distance(new_config, goal_config) < self.goal_threshold:
                    goal_node = new_node_id
                    break
                    
        if goal_node is None:
            logger.warning("RRT* failed to find path to goal")
            return None
            
        # Extract path
        path = self._extract_path(tree, goal_node)
        
        # Add goal configuration
        path.append(goal_config)
        
        logger.info(f"Found path with {len(path)} waypoints")
        return path
        
    def _sample_random_config(self) -> np.ndarray:
        """Sample random configuration within joint limits."""
        config = np.zeros(self.robot_arm.num_joints)
        
        for i, (min_angle, max_angle) in enumerate(self.robot_arm.joint_limits):
            config[i] = random.uniform(min_angle, max_angle)
            
        return config
        
    def _find_nearest_node(self, tree: Dict, config: np.ndarray) -> int:
        """Find nearest node in tree to given configuration."""
        min_distance = float('inf')
        nearest_id = 0
        
        for node_id, node_data in tree.items():
            distance = self._distance(node_data['config'], config)
            if distance < min_distance:
                min_distance = distance
                nearest_id = node_id
                
        return nearest_id
        
    def _find_nearby_nodes(self, tree: Dict, config: np.ndarray, radius: float) -> List[int]:
        """Find nodes within given radius of configuration."""
        nearby = []
        
        for node_id, node_data in tree.items():
            distance = self._distance(node_data['config'], config)
            if distance <= radius:
                nearby.append(node_id)
                
        return nearby
        
    def _extend_towards(self, from_config: np.ndarray, to_config: np.ndarray) -> np.ndarray:
        """Extend from one configuration towards another."""
        direction = to_config - from_config
        distance = np.linalg.norm(direction)
        
        if distance < self.step_size:
            return to_config.copy()
            
        direction = direction / distance
        new_config = from_config + self.step_size * direction
        
        return new_config
        
    def _distance(self, config1: np.ndarray, config2: np.ndarray) -> float:
        """Compute distance between two configurations."""
        return np.linalg.norm(config1 - config2)
        
    def _extract_path(self, tree: Dict, goal_node_id: int) -> List[np.ndarray]:
        """Extract path from tree."""
        path = []
        current_id = goal_node_id
        
        while current_id is not None:
            path.append(tree[current_id]['config'].copy())
            current_id = tree[current_id]['parent']
            
        path.reverse()
        return path
