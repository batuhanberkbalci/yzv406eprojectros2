#!/usr/bin/env python3
"""
Test arm movement using trajectory controller
The Trossen arm uses trajectory control, not individual joint position control
"""

import rospy
from trajectory_msgs.msg import JointTrajectory, JointTrajectoryPoint
from std_msgs.msg import Float64
import time

def send_arm_trajectory(positions, duration=3.0):
    """
    Send a trajectory to the arm
    positions: dict with joint names and target positions
    """
    pub = rospy.Publisher('/robot/arm_controller/command', JointTrajectory, queue_size=1)
    
    # Wait for publisher to connect
    rospy.sleep(0.5)
    
    traj = JointTrajectory()
    traj.header.stamp = rospy.Time.now()
    
    # Joint names for ViperX 300s arm
    traj.joint_names = ['arm_shoulder_pan_joint', 'arm_shoulder_lift_joint', 
                        'arm_elbow_flex_joint', 'arm_wrist_flex_joint',
                        'arm_wrist_roll_joint']
    
    # Create trajectory point
    point = JointTrajectoryPoint()
    
    # Set positions (use 0.0 if not specified)
    point.positions = [
        positions.get('waist', 0.0),      # shoulder pan (rotation)
        positions.get('shoulder', 0.0),    # shoulder lift (up/down)
        positions.get('elbow', 0.0),       # elbow flex
        positions.get('wrist', 0.0),       # wrist flex
        positions.get('wrist_roll', 0.0)   # wrist roll
    ]
    
    point.time_from_start = rospy.Duration(duration)
    
    traj.points.append(point)
    
    pub.publish(traj)
    rospy.sleep(duration + 0.5)

def test_gripper(position):
    """Test gripper - this might use separate controller"""
    # Try both possible gripper topics
    pub1 = rospy.Publisher('/robot/arm_gripper_controller/command', Float64, queue_size=1)
    pub2 = rospy.Publisher('/robot/gripper_controller/command', Float64, queue_size=1)
    
    rospy.sleep(0.5)
    pub1.publish(position)
    pub2.publish(position)
    rospy.sleep(2.0)

def test_arm():
    rospy.init_node('test_arm_trajectory', anonymous=True)
    
    print("\n=== ARM TRAJECTORY CONTROLLER TEST ===\n")
    print("Using trajectory controller at /robot/arm_controller/command")
    
    # Test 1: Home position
    print("Test 1: Moving to HOME position (all joints at 0)...")
    send_arm_trajectory({}, duration=3.0)
    
    # Test 2: Open gripper
    print("Test 2: Opening gripper...")
    test_gripper(0.037)
    
    # Test 3: Close gripper
    print("Test 3: Closing gripper...")
    test_gripper(0.0)
    
    # Test 4: Open gripper again
    print("Test 4: Opening gripper again...")
    test_gripper(0.037)
    
    # Test 5: Lift shoulder
    print("Test 5: Lifting shoulder UP...")
    send_arm_trajectory({'shoulder': 0.5}, duration=3.0)
    
    # Test 6: Lower shoulder
    print("Test 6: Lowering shoulder DOWN...")
    send_arm_trajectory({'shoulder': -0.5}, duration=3.0)
    
    # Test 7: Return to home
    print("Test 7: Returning to home...")
    send_arm_trajectory({}, duration=3.0)
    
    # Test 8: Extend elbow
    print("Test 8: Extending elbow...")
    send_arm_trajectory({'elbow': 0.8}, duration=3.0)
    
    # Test 9: Return to home
    print("Test 9: Returning to home...")
    send_arm_trajectory({}, duration=3.0)
    
    # Test 10: Pickup position (combined movement)
    print("Test 10: Moving to PICKUP position...")
    send_arm_trajectory({
        'shoulder': -0.3,
        'elbow': 0.5,
        'wrist': -0.8
    }, duration=4.0)
    
    # Test 11: Return to home
    print("Test 11: Final return to home...")
    send_arm_trajectory({}, duration=3.0)
    
    print("\n=== ALL TESTS COMPLETE ===")
    print("Did the arm move?")
    print("  YES -> Trajectory controller is working!")
    print("  NO -> Check Gazebo terminal for errors")
    print("\nAvailable topics:")
    print("  rostopic list | grep -E '(arm|gripper)'")

if __name__ == '__main__':
    try:
        test_arm()
    except rospy.ROSInterruptException:
        pass
