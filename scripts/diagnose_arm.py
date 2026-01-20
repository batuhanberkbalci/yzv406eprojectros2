#!/usr/bin/env python3
"""
Diagnostic script to discover arm joint names and test basic trajectory
"""

import rospy
from sensor_msgs.msg import JointState
from trajectory_msgs.msg import JointTrajectory, JointTrajectoryPoint
import sys

class ArmDiagnostic:
    def __init__(self):
        rospy.init_node('arm_diagnostic', anonymous=True)
        self.joint_states = None
        self.arm_joints = []
        self.gripper_joints = []
        
        # Subscribe to joint states
        rospy.Subscriber('/robot/joint_states', JointState, self.joint_callback)
        
        print("Waiting for joint states...")
        rospy.sleep(2.0)
        
        if self.joint_states is None:
            print("ERROR: No joint states received!")
            print("Is Gazebo running? Is the arm loaded?")
            sys.exit(1)
        
        # Filter arm and gripper joints
        for name in self.joint_states.name:
            if 'arm_' in name and 'gripper' not in name:
                self.arm_joints.append(name)
            elif 'gripper' in name:
                self.gripper_joints.append(name)
        
        print("\n=== JOINT DISCOVERY ===")
        print(f"\nFound {len(self.arm_joints)} arm joints:")
        for i, joint in enumerate(self.arm_joints):
            idx = self.joint_states.name.index(joint)
            pos = self.joint_states.position[idx]
            print(f"  {i}: {joint} = {pos:.3f} rad")
        
        print(f"\nFound {len(self.gripper_joints)} gripper joints:")
        for i, joint in enumerate(self.gripper_joints):
            idx = self.joint_states.name.index(joint)
            pos = self.joint_states.position[idx]
            print(f"  {i}: {joint} = {pos:.3f} rad")
        
    def joint_callback(self, msg):
        self.joint_states = msg
    
    def test_arm_movement(self):
        if not self.arm_joints:
            print("\nERROR: No arm joints found!")
            return False
        
        print("\n=== TESTING ARM MOVEMENT ===")
        pub = rospy.Publisher('/robot/arm_controller/command', JointTrajectory, queue_size=1)
        rospy.sleep(1.0)
        
        # Test 1: Move all joints slightly
        print("\nTest 1: Moving all arm joints by 0.2 radians...")
        traj = JointTrajectory()
        traj.header.stamp = rospy.Time.now()
        traj.joint_names = self.arm_joints
        
        point = JointTrajectoryPoint()
        # Get current positions
        current_pos = []
        for joint in self.arm_joints:
            idx = self.joint_states.name.index(joint)
            current_pos.append(self.joint_states.position[idx])
        
        # Add small offset
        point.positions = [p + 0.2 for p in current_pos]
        point.time_from_start = rospy.Duration(2.0)
        
        traj.points.append(point)
        pub.publish(traj)
        
        print("Sent trajectory command. Watch Gazebo for 2 seconds...")
        rospy.sleep(3.0)
        
        # Test 2: Return to original position
        print("\nTest 2: Returning to original position...")
        traj = JointTrajectory()
        traj.header.stamp = rospy.Time.now()
        traj.joint_names = self.arm_joints
        
        point = JointTrajectoryPoint()
        point.positions = current_pos
        point.time_from_start = rospy.Duration(2.0)
        
        traj.points.append(point)
        pub.publish(traj)
        
        print("Sent return command. Watch Gazebo for 2 seconds...")
        rospy.sleep(3.0)
        
        return True
    
    def test_gripper_movement(self):
        if not self.gripper_joints:
            print("\nWARNING: No gripper joints found!")
            return False
        
        print("\n=== TESTING GRIPPER MOVEMENT ===")
        pub = rospy.Publisher('/robot/gripper_controller/command', JointTrajectory, queue_size=1)
        rospy.sleep(1.0)
        
        # Get current gripper position
        current_pos = []
        for joint in self.gripper_joints:
            idx = self.joint_states.name.index(joint)
            current_pos.append(self.joint_states.position[idx])
        
        # Test 1: Open gripper
        print("\nTest 1: Opening gripper...")
        traj = JointTrajectory()
        traj.header.stamp = rospy.Time.now()
        traj.joint_names = self.gripper_joints
        
        point = JointTrajectoryPoint()
        point.positions = [0.037] * len(self.gripper_joints)  # Open position
        point.time_from_start = rospy.Duration(1.0)
        
        traj.points.append(point)
        pub.publish(traj)
        
        print("Opening... watch Gazebo...")
        rospy.sleep(2.0)
        
        # Test 2: Close gripper
        print("\nTest 2: Closing gripper...")
        traj = JointTrajectory()
        traj.header.stamp = rospy.Time.now()
        traj.joint_names = self.gripper_joints
        
        point = JointTrajectoryPoint()
        point.positions = [0.0] * len(self.gripper_joints)  # Closed position
        point.time_from_start = rospy.Duration(1.0)
        
        traj.points.append(point)
        pub.publish(traj)
        
        print("Closing... watch Gazebo...")
        rospy.sleep(2.0)
        
        return True

if __name__ == '__main__':
    try:
        diag = ArmDiagnostic()
        
        arm_result = diag.test_arm_movement()
        gripper_result = diag.test_gripper_movement()
        
        print("\n=== RESULTS ===")
        if arm_result:
            print("✓ Arm test commands sent successfully")
        else:
            print("✗ Arm test failed - no arm joints found")
        
        if gripper_result:
            print("✓ Gripper test commands sent successfully")
        else:
            print("✗ Gripper test failed - no gripper joints found")
        
        print("\nDid you see the arm/gripper move in Gazebo?")
        print("  YES -> Controllers are working!")
        print("  NO -> Possible issues:")
        print("    1. Arm not loaded (check launch command has launch_arm_a:=true)")
        print("    2. Controllers not started (check Terminal 1 for errors)")
        print("    3. Wrong controller type configured")
        
    except rospy.ROSInterruptException:
        pass
