# DISCLAIMER

## IMPORTANT SAFETY NOTICE

**THIS SOFTWARE IS FOR RESEARCH AND EDUCATIONAL PURPOSES ONLY**

### DO NOT USE ON REAL HARDWARE WITHOUT EXPERT REVIEW

This manipulation planning system is designed for:
- Academic research
- Educational demonstrations
- Algorithm development and testing
- Simulation environments

### Safety Requirements for Real Hardware Use

If you intend to use this software with real robotic hardware, you MUST:

1. **Expert Review**: Have the software reviewed by robotics safety experts
2. **Comprehensive Testing**: Test extensively in simulation before hardware deployment
3. **Safety Systems**: Implement proper safety systems including:
   - Emergency stop mechanisms
   - Velocity and torque limits
   - Collision detection and avoidance
   - Hardware-specific safety interlocks
4. **Risk Assessment**: Conduct thorough risk assessment for your specific application
5. **Safety Standards**: Comply with relevant robotics safety standards (ISO 10218, etc.)
6. **Professional Supervision**: Have qualified robotics professionals supervise deployment

### Known Limitations

- **No Real-time Guarantees**: Performance not optimized for real-time operation
- **Simplified Collision Detection**: May not detect all collision scenarios
- **No Hardware Safety**: No built-in hardware safety features
- **Kinematic Only**: Does not consider robot dynamics or actuator limitations
- **No Fault Tolerance**: No handling of sensor failures or communication errors

### Liability Disclaimer

THE AUTHORS AND CONTRIBUTORS DISCLAIM ALL LIABILITY FOR:
- Any injury or damage caused by use of this software
- Hardware failures or malfunctions
- Incorrect planning results
- Any consequences of using this software on real robots

### Recommended Safety Practices

1. **Always simulate first** - Test all planned trajectories in simulation
2. **Use appropriate margins** - Add safety margins to all planned paths
3. **Implement monitoring** - Monitor robot state and planning results
4. **Have emergency procedures** - Know how to safely stop the robot
5. **Validate assumptions** - Verify all assumptions about the robot and environment

### Contact

For safety-related questions or concerns, please contact the development team before using this software with real hardware.

**USE AT YOUR OWN RISK**
