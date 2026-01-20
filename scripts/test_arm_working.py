#!/usr/bin/env python3
"""
Working arm test with proper trajectory format
"""

import rospy
from trajectory_msgs.msg import JointTrajectory, JointTrajectoryPoint

def send_arm_command(positions, duration=3.0):
    """Send arm trajectory with proper format"""
    pub = rospy.Publisher('/robot/arm_controller/command', JointTrajectory, queue_size=1)
    rospy.sleep(0.5)
    
    traj = JointTrajectory()
    traj.header.stamp = rospy.Time.now()
    
    # Exact joint order from controller
    traj.joint_names = [
        'robot_arm_waist_joint',
        'robot_arm_shoulder_joint',
        'robot_arm_elbow_joint',
        'robot_arm_forearm_roll_joint',
        'robot_arm_wrist_angle_joint',
        'robot_arm_wrist_rotate_joint'
    ]
    
    point = JointTrajectoryPoint()
    point.positions = positions
    point.velocities = [0.0] * 6  # Important: specify velocities
    point.time_from_start = rospy.Duration(duration)
    
    traj.points.append(point)
    
    pub.publish(traj)
    rospy.sleep(duration + 0.5)

def send_gripper_command(position, duration=1.5):
    """Send gripper trajectory"""
    pub = rospy.Publisher('/robot/gripper_controller/command', JointTrajectory, queue_size=1)
    rospy.sleep(0.5)
    
    traj = JointTrajectory()
    traj.header.stamp = rospy.Time.now()
    traj.joint_names = ['robot_arm_left_finger_joint']
    
    point = JointTrajectoryPoint()
    point.positions = [position]
    point.velocities = [0.0]
    point.time_from_start = rospy.Duration(duration)
    
    traj.points.append(point)
    
    pub.publish(traj)
    rospy.sleep(duration + 0.5)

def main():
    rospy.init_node('arm_test_working', anonymous=True)
    
    print("\n=== PROPER ARM TEST ===")
    print("Using correct joint names from controller manager\n")
    
    # Test 1: Home position
    print("Test 1: Moving to HOME (all zeros)...")
    send_arm_command([0.0, 0.0, 0.0, 0.0, 0.0, 0.0], duration=2.0)
    
    # Test 2: Open gripper
    print("Test 2: OPENING gripper...")
    send_gripper_command(0.037, duration=1.5)
    
    # Test 3: Close gripper  
    print("Test 3: CLOSING gripper...")
    send_gripper_command(0.0, duration=1.5)
    
    # Test 4: Open again
    print("Test 4: OPENING gripper again...")
    send_gripper_command(0.037, duration=1.5)
    
    # Test 5: Lift shoulder
    print("Test 5: LIFTING shoulder (joint 1)...")
    send_arm_command([0.0, 0.5, 0.0, 0.0, 0.0, 0.0], duration=3.0)
    
    # Test 6: Lower shoulder
    print("Test 6: LOWERING shoulder...")
    send_arm_command([0.0, -0.5, 0.0, 0.0, 0.0, 0.0], duration=3.0)
    
    # Test 7: Home
    print("Test 7: Returning to home...")
    send_arm_command([0.0, 0.0, 0.0, 0.0, 0.0, 0.0], duration=3.0)
    
    # Test 8: Bend elbow
    print("Test 8: BENDING elbow (joint 2)...")
    send_arm_command([0.0, 0.0, 1.0, 0.0, 0.0, 0.0], duration=3.0)
    
    # Test 9: Home
    print("Test 9: Returning to home...")
    send_arm_command([0.0, 0.0, 0.0, 0.0, 0.0, 0.0], duration=3.0)
    
    # Test 10: Pickup pose
    print("Test 10: PICKUP POSITION (combined)...")
    send_arm_command([0.0, -0.3, 0.5, 0.0, -0.8, 0.0], duration=4.0)
    
    # Test 11: Final home
    print("Test 11: Final home position...")
    send_arm_command([0.0, 0.0, 0.0, 0.0, 0.0, 0.0], duration=3.0)
    
    print("\n=== TEST COMPLETE ===")
    print("If arm moved: ✓ Controllers working!")
    print("If arm did NOT move: Check Terminal 1 for Gazebo errors")

if __name__ == '__main__':
    try:
        main()
    except rospy.ROSInterruptException:
        pass
