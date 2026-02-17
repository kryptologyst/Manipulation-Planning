"""Configuration management for manipulation planning."""

import yaml
import os
import numpy as np
from typing import Dict, Any, Optional
import logging

logger = logging.getLogger(__name__)


class Config:
    """Configuration manager for manipulation planning system."""
    
    def __init__(self, config_path: Optional[str] = None):
        """Initialize configuration manager.
        
        Args:
            config_path: Path to configuration file.
        """
        self.config_path = config_path
        self.config = self._load_default_config()
        
        if config_path and os.path.exists(config_path):
            self.load_from_file(config_path)
            
        logger.info("Initialized configuration manager")
        
    def _load_default_config(self) -> Dict[str, Any]:
        """Load default configuration.
        
        Returns:
            Default configuration dictionary.
        """
        return {
            "robot": {
                "type": "2d",
                "link_lengths": [3.0, 2.0],
                "joint_limits": [
                    [-np.pi, np.pi],
                    [-np.pi, np.pi]
                ]
            },
            "planning": {
                "rrt": {
                    "max_iterations": 1000,
                    "step_size": 0.1,
                    "goal_threshold": 0.1,
                    "rewire_radius": 0.5
                },
                "chomp": {
                    "num_waypoints": 20,
                    "smoothness_weight": 1.0,
                    "obstacle_weight": 1.0,
                    "max_iterations": 100
                },
                "trajectory_optimizer": {
                    "num_segments": 10,
                    "segment_duration": 0.1,
                    "smoothness_weight": 1.0,
                    "obstacle_weight": 1.0,
                    "velocity_weight": 1.0
                }
            },
            "collision": {
                "link_radius": 0.05,
                "end_effector_radius": 0.1
            },
            "workspace": {
                "bounds": {
                    "x_min": -5.0,
                    "x_max": 5.0,
                    "y_min": -5.0,
                    "y_max": 5.0
                }
            },
            "evaluation": {
                "num_trials": 50,
                "num_obstacles_range": [0, 10]
            },
            "visualization": {
                "figsize": [10, 8],
                "dpi": 100,
                "colors": {
                    "robot": "blue",
                    "obstacles": "red",
                    "path": "green",
                    "start": "green",
                    "goal": "red",
                    "end_effector": "orange"
                }
            }
        }
        
    def load_from_file(self, config_path: str):
        """Load configuration from YAML file.
        
        Args:
            config_path: Path to configuration file.
        """
        try:
            with open(config_path, 'r') as f:
                file_config = yaml.safe_load(f)
                
            # Merge with default config
            self._merge_config(self.config, file_config)
            
            logger.info(f"Loaded configuration from {config_path}")
            
        except Exception as e:
            logger.error(f"Failed to load configuration from {config_path}: {e}")
            
    def save_to_file(self, config_path: str):
        """Save configuration to YAML file.
        
        Args:
            config_path: Path to output file.
        """
        try:
            with open(config_path, 'w') as f:
                yaml.dump(self.config, f, default_flow_style=False, indent=2)
                
            logger.info(f"Saved configuration to {config_path}")
            
        except Exception as e:
            logger.error(f"Failed to save configuration to {config_path}: {e}")
            
    def _merge_config(self, base_config: Dict[str, Any], new_config: Dict[str, Any]):
        """Recursively merge configuration dictionaries.
        
        Args:
            base_config: Base configuration.
            new_config: New configuration to merge.
        """
        for key, value in new_config.items():
            if key in base_config and isinstance(base_config[key], dict) and isinstance(value, dict):
                self._merge_config(base_config[key], value)
            else:
                base_config[key] = value
                
    def get(self, key_path: str, default: Any = None) -> Any:
        """Get configuration value using dot notation.
        
        Args:
            key_path: Dot-separated path to configuration key.
            default: Default value if key not found.
            
        Returns:
            Configuration value.
        """
        keys = key_path.split('.')
        value = self.config
        
        try:
            for key in keys:
                value = value[key]
            return value
        except (KeyError, TypeError):
            return default
            
    def set(self, key_path: str, value: Any):
        """Set configuration value using dot notation.
        
        Args:
            key_path: Dot-separated path to configuration key.
            value: Value to set.
        """
        keys = key_path.split('.')
        config = self.config
        
        for key in keys[:-1]:
            if key not in config:
                config[key] = {}
            config = config[key]
            
        config[keys[-1]] = value
        
    def get_robot_config(self) -> Dict[str, Any]:
        """Get robot configuration.
        
        Returns:
            Robot configuration dictionary.
        """
        return self.config.get("robot", {})
        
    def get_planning_config(self, planner_name: str) -> Dict[str, Any]:
        """Get planning configuration for specific planner.
        
        Args:
            planner_name: Name of planner.
            
        Returns:
            Planning configuration dictionary.
        """
        return self.config.get("planning", {}).get(planner_name, {})
        
    def get_collision_config(self) -> Dict[str, Any]:
        """Get collision detection configuration.
        
        Returns:
            Collision configuration dictionary.
        """
        return self.config.get("collision", {})
        
    def get_workspace_config(self) -> Dict[str, Any]:
        """Get workspace configuration.
        
        Returns:
            Workspace configuration dictionary.
        """
        return self.config.get("workspace", {})
        
    def get_evaluation_config(self) -> Dict[str, Any]:
        """Get evaluation configuration.
        
        Returns:
            Evaluation configuration dictionary.
        """
        return self.config.get("evaluation", {})
        
    def get_visualization_config(self) -> Dict[str, Any]:
        """Get visualization configuration.
        
        Returns:
            Visualization configuration dictionary.
        """
        return self.config.get("visualization", {})
        
    def update_robot_config(self, robot_config: Dict[str, Any]):
        """Update robot configuration.
        
        Args:
            robot_config: New robot configuration.
        """
        self.config["robot"].update(robot_config)
        
    def update_planning_config(self, planner_name: str, planning_config: Dict[str, Any]):
        """Update planning configuration for specific planner.
        
        Args:
            planner_name: Name of planner.
            planning_config: New planning configuration.
        """
        if "planning" not in self.config:
            self.config["planning"] = {}
        if planner_name not in self.config["planning"]:
            self.config["planning"][planner_name] = {}
            
        self.config["planning"][planner_name].update(planning_config)
        
    def validate_config(self) -> bool:
        """Validate configuration.
        
        Returns:
            True if configuration is valid.
        """
        try:
            # Check required sections
            required_sections = ["robot", "planning", "collision", "workspace"]
            for section in required_sections:
                if section not in self.config:
                    logger.error(f"Missing required configuration section: {section}")
                    return False
                    
            # Validate robot configuration
            robot_config = self.config["robot"]
            if "link_lengths" not in robot_config:
                logger.error("Missing robot link_lengths")
                return False
                
            if "joint_limits" not in robot_config:
                logger.error("Missing robot joint_limits")
                return False
                
            # Validate link lengths and joint limits match
            link_lengths = robot_config["link_lengths"]
            joint_limits = robot_config["joint_limits"]
            
            if len(link_lengths) != len(joint_limits):
                logger.error("Link lengths and joint limits length mismatch")
                return False
                
            logger.info("Configuration validation passed")
            return True
            
        except Exception as e:
            logger.error(f"Configuration validation failed: {e}")
            return False
