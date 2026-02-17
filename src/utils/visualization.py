"""Visualization utilities for manipulation planning."""

import numpy as np
import matplotlib.pyplot as plt
from matplotlib.animation import FuncAnimation
from typing import List, Dict, Any, Optional, Tuple
import logging

logger = logging.getLogger(__name__)


class VisualizationManager:
    """Manager for visualization of manipulation planning results."""
    
    def __init__(self, config: Optional[Dict[str, Any]] = None):
        """Initialize visualization manager.
        
        Args:
            config: Optional configuration dictionary.
        """
        self.config = config or {}
        
        # Visualization settings
        self.figsize = self.config.get("figsize", (10, 8))
        self.dpi = self.config.get("dpi", 100)
        self.colors = self.config.get("colors", {
            "robot": "blue",
            "obstacles": "red",
            "path": "green",
            "start": "green",
            "goal": "red",
            "end_effector": "orange"
        })
        
        logger.info("Initialized visualization manager")
        
    def plot_robot_arm_2d(
        self, 
        robot_arm, 
        config: np.ndarray, 
        obstacles: Optional[List] = None,
        path: Optional[List[np.ndarray]] = None,
        title: str = "Robot Arm Configuration"
    ) -> plt.Figure:
        """Plot 2D robot arm configuration.
        
        Args:
            robot_arm: Robot arm model.
            config: Joint configuration.
            obstacles: Optional list of obstacles.
            path: Optional planned path.
            title: Plot title.
            
        Returns:
            Matplotlib figure.
        """
        fig, ax = plt.subplots(figsize=self.figsize, dpi=self.dpi)
        
        # Plot obstacles
        if obstacles:
            self._plot_obstacles_2d(ax, obstacles)
            
        # Plot planned path
        if path:
            self._plot_path_2d(ax, robot_arm, path)
            
        # Plot robot arm
        self._plot_arm_2d(ax, robot_arm, config)
        
        # Plot start and goal if path exists
        if path and len(path) > 0:
            start_pos = robot_arm.forward_kinematics(path[0])
            goal_pos = robot_arm.forward_kinematics(path[-1])
            
            ax.scatter(start_pos[0], start_pos[1], 
                      color=self.colors["start"], s=100, marker='o', 
                      label='Start', zorder=5)
            ax.scatter(goal_pos[0], goal_pos[1], 
                      color=self.colors["goal"], s=100, marker='s', 
                      label='Goal', zorder=5)
            
        ax.set_xlim(-4, 4)
        ax.set_ylim(-4, 4)
        ax.set_aspect('equal')
        ax.set_title(title)
        ax.set_xlabel("X Position (m)")
        ax.set_ylabel("Y Position (m)")
        ax.legend()
        ax.grid(True, alpha=0.3)
        
        return fig
        
    def _plot_arm_2d(self, ax, robot_arm, config: np.ndarray):
        """Plot 2D robot arm."""
        # Get joint positions
        joint_positions = self._compute_2d_joint_positions(robot_arm, config)
        
        # Plot links
        for i in range(len(joint_positions) - 1):
            start = joint_positions[i]
            end = joint_positions[i + 1]
            
            ax.plot([start[0], end[0]], [start[1], end[1]], 
                   color=self.colors["robot"], linewidth=3, 
                   label=f'Link {i+1}' if i == 0 else "")
            
        # Plot joints
        for i, pos in enumerate(joint_positions):
            color = 'black' if i == 0 else 'yellow'
            size = 100 if i == 0 else 80
            ax.scatter(pos[0], pos[1], color=color, s=size, zorder=3)
            
        # Plot end effector
        end_effector_pos = robot_arm.forward_kinematics(config)
        ax.scatter(end_effector_pos[0], end_effector_pos[1], 
                  color=self.colors["end_effector"], s=120, marker='*', 
                  label='End Effector', zorder=4)
                  
    def _plot_obstacles_2d(self, ax, obstacles: List):
        """Plot 2D obstacles."""
        for obstacle in obstacles:
            circle = plt.Circle(
                obstacle.position[:2], 
                obstacle.radius, 
                color=self.colors["obstacles"], 
                alpha=0.6
            )
            ax.add_patch(circle)
            
    def _plot_path_2d(self, ax, robot_arm, path: List[np.ndarray]):
        """Plot 2D path."""
        if not path:
            return
            
        # Plot path in Cartesian space
        path_positions = []
        for config in path:
            pos = robot_arm.forward_kinematics(config)
            path_positions.append(pos)
            
        path_positions = np.array(path_positions)
        
        ax.plot(path_positions[:, 0], path_positions[:, 1], 
               color=self.colors["path"], linewidth=2, alpha=0.7,
               label='Planned Path')
               
    def _compute_2d_joint_positions(self, robot_arm, config: np.ndarray) -> List[np.ndarray]:
        """Compute joint positions for 2D arm."""
        positions = [np.array([0.0, 0.0])]  # Base position
        
        x, y = 0.0, 0.0
        cumulative_angle = 0.0
        
        for length, angle in zip(robot_arm.link_lengths, config):
            cumulative_angle += angle
            x += length * np.cos(cumulative_angle)
            y += length * np.sin(cumulative_angle)
            positions.append(np.array([x, y]))
            
        return positions
        
    def animate_path_execution(
        self, 
        robot_arm, 
        path: List[np.ndarray], 
        obstacles: Optional[List] = None,
        interval: int = 100
    ) -> FuncAnimation:
        """Animate path execution.
        
        Args:
            robot_arm: Robot arm model.
            path: Planned path.
            obstacles: Optional obstacles.
            interval: Animation interval in milliseconds.
            
        Returns:
            Matplotlib animation.
        """
        fig, ax = plt.subplots(figsize=self.figsize, dpi=self.dpi)
        
        # Initialize plot elements
        ax.set_xlim(-4, 4)
        ax.set_ylim(-4, 4)
        ax.set_aspect('equal')
        ax.set_title("Path Execution Animation")
        ax.set_xlabel("X Position (m)")
        ax.set_ylabel("Y Position (m)")
        ax.grid(True, alpha=0.3)
        
        # Plot obstacles
        if obstacles:
            self._plot_obstacles_2d(ax, obstacles)
            
        # Initialize robot arm plot elements
        arm_lines = []
        joint_points = []
        
        for i in range(len(robot_arm.link_lengths)):
            line, = ax.plot([], [], color=self.colors["robot"], linewidth=3)
            arm_lines.append(line)
            
        for i in range(len(robot_arm.link_lengths) + 1):
            point, = ax.plot([], [], 'o', color='black' if i == 0 else 'yellow', 
                           markersize=8)
            joint_points.append(point)
            
        end_effector, = ax.plot([], [], '*', color=self.colors["end_effector"], 
                               markersize=15)
        
        def animate(frame):
            if frame >= len(path):
                return arm_lines + joint_points + [end_effector]
                
            config = path[frame]
            
            # Update robot arm
            joint_positions = self._compute_2d_joint_positions(robot_arm, config)
            
            # Update links
            for i in range(len(joint_positions) - 1):
                start = joint_positions[i]
                end = joint_positions[i + 1]
                arm_lines[i].set_data([start[0], end[0]], [start[1], end[1]])
                
            # Update joints
            for i, pos in enumerate(joint_positions):
                joint_points[i].set_data([pos[0]], [pos[1]])
                
            # Update end effector
            end_effector_pos = robot_arm.forward_kinematics(config)
            end_effector.set_data([end_effector_pos[0]], [end_effector_pos[1]])
            
            return arm_lines + joint_points + [end_effector]
            
        return FuncAnimation(fig, animate, frames=len(path), 
                           interval=interval, blit=True, repeat=True)
                           
    def plot_workspace_analysis(
        self, 
        robot_arm, 
        obstacles: Optional[List] = None,
        resolution: int = 50
    ) -> plt.Figure:
        """Plot workspace analysis.
        
        Args:
            robot_arm: Robot arm model.
            obstacles: Optional obstacles.
            resolution: Resolution for workspace sampling.
            
        Returns:
            Matplotlib figure.
        """
        fig, ax = plt.subplots(figsize=self.figsize, dpi=self.dpi)
        
        # Sample workspace
        workspace_points = self._sample_workspace(robot_arm, resolution)
        
        # Plot reachable points
        ax.scatter(workspace_points[:, 0], workspace_points[:, 1], 
                  c='lightblue', s=1, alpha=0.5, label='Reachable Workspace')
                  
        # Plot obstacles
        if obstacles:
            self._plot_obstacles_2d(ax, obstacles)
            
        ax.set_xlim(-4, 4)
        ax.set_ylim(-4, 4)
        ax.set_aspect('equal')
        ax.set_title("Robot Workspace Analysis")
        ax.set_xlabel("X Position (m)")
        ax.set_ylabel("Y Position (m)")
        ax.legend()
        ax.grid(True, alpha=0.3)
        
        return fig
        
    def _sample_workspace(self, robot_arm, resolution: int) -> np.ndarray:
        """Sample robot workspace."""
        workspace_points = []
        
        for _ in range(resolution * resolution):
            # Sample random configuration
            config = np.zeros(robot_arm.num_joints)
            for i, (min_angle, max_angle) in enumerate(robot_arm.joint_limits):
                config[i] = np.random.uniform(min_angle, max_angle)
                
            # Compute end effector position
            pos = robot_arm.forward_kinematics(config)
            workspace_points.append(pos)
            
        return np.array(workspace_points)
        
    def plot_metrics_comparison(self, metrics_data: Dict[str, Any]) -> plt.Figure:
        """Plot metrics comparison.
        
        Args:
            metrics_data: Dictionary with metrics data.
            
        Returns:
            Matplotlib figure.
        """
        fig, axes = plt.subplots(2, 2, figsize=(12, 10))
        
        planners = list(metrics_data.keys())
        
        # Success rate
        success_rates = [metrics_data[p].get_summary().get("success_rate", 0) for p in planners]
        axes[0, 0].bar(planners, success_rates)
        axes[0, 0].set_title("Success Rate")
        axes[0, 0].set_ylabel("Success Rate")
        
        # Planning time
        planning_times = [metrics_data[p].get_summary().get("avg_planning_time", 0) for p in planners]
        axes[0, 1].bar(planners, planning_times)
        axes[0, 1].set_title("Average Planning Time")
        axes[0, 1].set_ylabel("Time (s)")
        
        # Path length
        path_lengths = [metrics_data[p].get_summary().get("avg_path_length", 0) for p in planners]
        axes[1, 0].bar(planners, path_lengths)
        axes[1, 0].set_title("Average Path Length")
        axes[1, 0].set_ylabel("Length")
        
        # Smoothness
        smoothness = [metrics_data[p].get_summary().get("avg_smoothness", 0) for p in planners]
        axes[1, 1].bar(planners, smoothness)
        axes[1, 1].set_title("Average Smoothness")
        axes[1, 1].set_ylabel("Smoothness Score")
        
        plt.tight_layout()
        return fig
