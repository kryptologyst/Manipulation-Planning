"""Evaluation metrics for manipulation planning."""

import numpy as np
from typing import List, Dict, Any, Optional, Tuple
import logging
import time

logger = logging.getLogger(__name__)


class ManipulationMetrics:
    """Metrics for evaluating manipulation planning performance."""
    
    def __init__(self):
        """Initialize metrics calculator."""
        self.reset()
        
    def reset(self):
        """Reset all metrics."""
        self.planning_times: List[float] = []
        self.path_lengths: List[float] = []
        self.success_rates: List[bool] = []
        self.collision_counts: List[int] = []
        self.smoothness_scores: List[float] = []
        self.control_efforts: List[float] = []
        
    def add_result(
        self,
        planning_time: float,
        path: Optional[List[np.ndarray]],
        success: bool,
        collision_count: int = 0
    ):
        """Add planning result to metrics.
        
        Args:
            planning_time: Time taken for planning in seconds.
            path: Planned path (list of configurations).
            success: Whether planning was successful.
            collision_count: Number of collisions detected.
        """
        self.planning_times.append(planning_time)
        self.success_rates.append(success)
        self.collision_counts.append(collision_count)
        
        if path and len(path) > 1:
            # Compute path length
            path_length = self._compute_path_length(path)
            self.path_lengths.append(path_length)
            
            # Compute smoothness score
            smoothness = self._compute_smoothness(path)
            self.smoothness_scores.append(smoothness)
            
            # Compute control effort
            effort = self._compute_control_effort(path)
            self.control_efforts.append(effort)
        else:
            self.path_lengths.append(0.0)
            self.smoothness_scores.append(0.0)
            self.control_efforts.append(0.0)
            
    def _compute_path_length(self, path: List[np.ndarray]) -> float:
        """Compute total path length."""
        total_length = 0.0
        
        for i in range(len(path) - 1):
            distance = np.linalg.norm(path[i + 1] - path[i])
            total_length += distance
            
        return total_length
        
    def _compute_smoothness(self, path: List[np.ndarray]) -> float:
        """Compute path smoothness (lower is smoother)."""
        if len(path) < 3:
            return 0.0
            
        # Compute curvature changes
        curvatures = []
        
        for i in range(1, len(path) - 1):
            # Compute curvature at point i
            p1, p2, p3 = path[i-1], path[i], path[i+1]
            
            # Vectors
            v1 = p2 - p1
            v2 = p3 - p2
            
            # Cross product magnitude (curvature indicator)
            curvature = np.linalg.norm(np.cross(v1, v2)) / (np.linalg.norm(v1) ** 3 + 1e-6)
            curvatures.append(curvature)
            
        return np.mean(curvatures) if curvatures else 0.0
        
    def _compute_control_effort(self, path: List[np.ndarray]) -> float:
        """Compute control effort (sum of squared velocities)."""
        if len(path) < 2:
            return 0.0
            
        total_effort = 0.0
        
        for i in range(len(path) - 1):
            velocity = path[i + 1] - path[i]
            effort = np.sum(velocity ** 2)
            total_effort += effort
            
        return total_effort
        
    def get_summary(self) -> Dict[str, Any]:
        """Get summary statistics.
        
        Returns:
            Dictionary with summary metrics.
        """
        if not self.planning_times:
            return {"error": "No data available"}
            
        summary = {
            "total_trials": len(self.planning_times),
            "success_rate": np.mean(self.success_rates),
            "avg_planning_time": np.mean(self.planning_times),
            "std_planning_time": np.std(self.planning_times),
            "avg_path_length": np.mean(self.path_lengths),
            "std_path_length": np.std(self.path_lengths),
            "avg_smoothness": np.mean(self.smoothness_scores),
            "std_smoothness": np.std(self.smoothness_scores),
            "avg_control_effort": np.mean(self.control_efforts),
            "std_control_effort": np.std(self.control_efforts),
            "avg_collision_count": np.mean(self.collision_counts),
            "std_collision_count": np.std(self.collision_counts)
        }
        
        return summary
        
    def get_detailed_stats(self) -> Dict[str, Any]:
        """Get detailed statistics.
        
        Returns:
            Dictionary with detailed metrics.
        """
        if not self.planning_times:
            return {"error": "No data available"}
            
        stats = {
            "planning_times": {
                "mean": np.mean(self.planning_times),
                "std": np.std(self.planning_times),
                "min": np.min(self.planning_times),
                "max": np.max(self.planning_times),
                "median": np.median(self.planning_times)
            },
            "path_lengths": {
                "mean": np.mean(self.path_lengths),
                "std": np.std(self.path_lengths),
                "min": np.min(self.path_lengths),
                "max": np.max(self.path_lengths),
                "median": np.median(self.path_lengths)
            },
            "smoothness_scores": {
                "mean": np.mean(self.smoothness_scores),
                "std": np.std(self.smoothness_scores),
                "min": np.min(self.smoothness_scores),
                "max": np.max(self.smoothness_scores),
                "median": np.median(self.smoothness_scores)
            },
            "control_efforts": {
                "mean": np.mean(self.control_efforts),
                "std": np.std(self.control_efforts),
                "min": np.min(self.control_efforts),
                "max": np.max(self.control_efforts),
                "median": np.median(self.control_efforts)
            },
            "success_rate": np.mean(self.success_rates),
            "collision_rate": np.mean(self.collision_counts)
        }
        
        return stats
        
    def compare_with_baseline(self, baseline_metrics: "ManipulationMetrics") -> Dict[str, Any]:
        """Compare metrics with baseline.
        
        Args:
            baseline_metrics: Baseline metrics for comparison.
            
        Returns:
            Dictionary with comparison results.
        """
        comparison = {}
        
        # Success rate improvement
        success_rate_improvement = (
            np.mean(self.success_rates) - np.mean(baseline_metrics.success_rates)
        )
        comparison["success_rate_improvement"] = success_rate_improvement
        
        # Planning time improvement
        time_improvement = (
            np.mean(baseline_metrics.planning_times) - np.mean(self.planning_times)
        )
        comparison["planning_time_improvement"] = time_improvement
        
        # Path length improvement
        length_improvement = (
            np.mean(baseline_metrics.path_lengths) - np.mean(self.path_lengths)
        )
        comparison["path_length_improvement"] = length_improvement
        
        # Smoothness improvement
        smoothness_improvement = (
            np.mean(baseline_metrics.smoothness_scores) - np.mean(self.smoothness_scores)
        )
        comparison["smoothness_improvement"] = smoothness_improvement
        
        return comparison
