# Manipulation Planning

A comprehensive manipulation planning system for robotics research and education.

## Features

- **Multiple Planning Algorithms**: RRT*, CHOMP, and trajectory optimization
- **2D and 3D Robot Models**: Support for both planar and spatial manipulators
- **Collision Detection**: Advanced collision detection with obstacle avoidance
- **Comprehensive Evaluation**: Benchmarking suite with detailed metrics
- **Interactive Visualization**: Real-time plotting and animation
- **ROS2 Integration**: Ready for ROS2 deployment
- **Modern Python**: Type hints, comprehensive documentation, and clean architecture

## Quick Start

### Installation

```bash
# Clone the repository
git clone https://github.com/kryptologyst/Manipulation-Planning.git
cd Manipulation-Planning

# Install in development mode
pip install -e .

# Install with optional dependencies
pip install -e ".[dev,simulation,learning]"
```

### Basic Usage

```python
import numpy as np
from src.robots.robot_arm import RobotArm2D
from src.planning.rrt_planner import RRTPlanner
from src.collision.obstacle_manager import ObstacleManager

# Create robot arm
robot_arm = RobotArm2D(link_lengths=[3.0, 2.0])

# Create planner
planner = RRTPlanner(robot_arm)

# Create obstacles
obstacle_manager = ObstacleManager()
obstacles = obstacle_manager.create_scenario_obstacles("simple")

# Plan path
start_config = np.array([0.5, -0.8])
goal_config = np.array([-0.3, 1.2])
path = planner.plan(start_config, goal_config, obstacles)

print(f"Found path with {len(path)} waypoints")
```

### Run Demo

```bash
python demo.py
```

## Architecture

### Core Components

- **Robot Models** (`src/robots/`): Kinematic models for 2D and 3D manipulators
- **Planning Algorithms** (`src/planning/`): RRT*, CHOMP, and trajectory optimization
- **Collision Detection** (`src/collision/`): Obstacle detection and avoidance
- **Evaluation** (`src/evaluation/`): Benchmarking and metrics
- **Utilities** (`src/utils/`): Math utilities, visualization, and configuration

### Planning Algorithms

#### RRT* (Rapidly-exploring Random Tree*)
- Probabilistically complete path planning
- Asymptotically optimal
- Configurable step size and goal threshold

#### CHOMP (Covariant Hamiltonian Optimization for Motion Planning)
- Smooth trajectory optimization
- Obstacle avoidance with gradient-based optimization
- Configurable smoothness and obstacle weights

#### Trajectory Optimizer
- Direct collocation method
- Dynamics-aware optimization
- Velocity and acceleration constraints

## Configuration

The system uses YAML configuration files for easy customization:

```yaml
robot:
  type: "2d"
  link_lengths: [3.0, 2.0]
  joint_limits:
    - [-3.14159, 3.14159]
    - [-3.14159, 3.14159]

planning:
  rrt:
    max_iterations: 1000
    step_size: 0.1
    goal_threshold: 0.1
```

## Evaluation

### Metrics

- **Success Rate**: Percentage of successful planning attempts
- **Planning Time**: Average time to find a solution
- **Path Length**: Total length of planned paths
- **Smoothness**: Path curvature and jerk metrics
- **Control Effort**: Sum of squared velocities

### Benchmarking

```python
from src.evaluation.benchmark import BenchmarkSuite

# Create benchmark suite
benchmark = BenchmarkSuite(robot_arm)

# Run comprehensive benchmark
results = benchmark.run_benchmark(planners, scenarios=["simple", "cluttered"])

# Generate leaderboard
leaderboard = benchmark.generate_leaderboard()
```

## Visualization

### Static Plots
- Robot arm configurations
- Planned paths
- Obstacle environments
- Workspace analysis

### Animations
- Path execution
- Real-time planning visualization
- Interactive parameter adjustment

## Safety and Limitations

### Safety Notice

**IMPORTANT**: This software is designed for research and educational purposes only. Do not use on real hardware without proper safety measures, expert review, and comprehensive testing.

### Known Limitations

- Collision detection is simplified for demonstration
- Real-time performance not guaranteed
- No hardware-specific safety features
- Limited to kinematic planning (no dynamics)

### Safety Recommendations

- Always test in simulation first
- Implement velocity and torque limits
- Add emergency stop mechanisms
- Validate all planned trajectories
- Use appropriate safety margins

## Contributing

1. Fork the repository
2. Create a feature branch
3. Make your changes
4. Add tests
5. Run the test suite
6. Submit a pull request

### Development Setup

```bash
# Install development dependencies
pip install -e ".[dev]"

# Run tests
pytest

# Format code
black src/ tests/
ruff check src/ tests/

# Type checking
mypy src/
```

## License

MIT License - see LICENSE file for details.

## Citation

If you use this software in your research, please cite:

```bibtex
@software{manipulation_planning_2026,
  title={Manipulation Planning System},
  author={Kryptologyst},
  year={2026},
  url={https://github.com/kryptologyst/Manipulation-Planning}
}
```

## Acknowledgments

- RRT* algorithm implementation based on Karaman & Frazzoli (2011)
- CHOMP implementation inspired by Ratliff et al. (2009)
- Robot models based on standard DH parameter conventions
- Visualization inspired by modern robotics textbooks

## Contact

For questions, issues, or contributions, please:
- Open an issue on GitHub
- Contact the development team
- Join our community discussions
# Manipulation-Planning
