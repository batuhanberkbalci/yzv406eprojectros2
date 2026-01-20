#!/usr/bin/env python3
"""
Test script to verify arm and gripper movements
Run this to ensure all controllers are responding
"""

import rospy
from std_msgs.msg import Float64
import time

def test_arm():
    rospy.init_node('test_arm_movement', anonymous=True)
    
    # Publishers for each joint
    gripper_pub = rospy.Publisher('/robot/arm_gripper_controller/command', Float64, queue_size=1)
    shoulder_pub = rospy.Publisher('/robot/arm_shoulder_controller/command', Float64, queue_size=1)
    elbow_pub = rospy.Publisher('/robot/arm_elbow_controller/command', Float64, queue_size=1)
    wrist_pub = rospy.Publisher('/robot/arm_wrist_angle_controller/command', Float64, queue_size=1)
    waist_pub = rospy.Publisher('/robot/arm_waist_controller/command', Float64, queue_size=1)
    
    # Wait for publishers to connect
    print("Waiting for arm controllers to connect...")
    rospy.sleep(2.0)
    
    print("\n=== ARM MOVEMENT TEST ===\n")
    
    # Test 1: Open gripper
    print("Test 1: Opening gripper...")
    gripper_pub.publish(0.037)
    rospy.sleep(2.0)
    
    # Test 2: Close gripper
    print("Test 2: Closing gripper...")
    gripper_pub.publish(0.0)
    rospy.sleep(2.0)
    
    # Test 3: Open gripper again
    print("Test 3: Opening gripper again...")
    gripper_pub.publish(0.037)
    rospy.sleep(2.0)
    
    # Test 4: Move shoulder down
    print("Test 4: Moving shoulder DOWN (should lower arm)...")
    shoulder_pub.publish(-0.3)
    rospy.sleep(3.0)
    
    # Test 5: Move shoulder up
    print("Test 5: Moving shoulder UP (should raise arm)...")
    shoulder_pub.publish(0.3)
    rospy.sleep(3.0)
    
    # Test 6: Return shoulder to home
    print("Test 6: Returning shoulder to home (0)...")
    shoulder_pub.publish(0.0)
    rospy.sleep(3.0)
    
    # Test 7: Extend elbow
    print("Test 7: Extending elbow forward...")
    elbow_pub.publish(0.5)
    rospy.sleep(3.0)
    
    # Test 8: Return elbow to home
    print("Test 8: Returning elbow to home (0)...")
    elbow_pub.publish(0.0)
    rospy.sleep(3.0)
    
    # Test 9: Tilt wrist down
    print("Test 9: Tilting wrist down...")
    wrist_pub.publish(-0.8)
    rospy.sleep(3.0)
    
    # Test 10: Return wrist to home
    print("Test 10: Returning wrist to home (0)...")
    wrist_pub.publish(0.0)
    rospy.sleep(3.0)
    
    # Test 11: Rotate waist
    print("Test 11: Rotating waist...")
    waist_pub.publish(0.5)
    rospy.sleep(3.0)
    
    # Test 12: Return waist to home
    print("Test 12: Returning waist to home (0)...")
    waist_pub.publish(0.0)
    rospy.sleep(3.0)
    
    print("\n=== ALL TESTS COMPLETE ===")
    print("If you saw the arm move, controllers are working!")
    print("If nothing moved, check:")
    print("  1. Is Gazebo running?")
    print("  2. Did you launch with launch_arm_a:=true?")
    print("  3. Are there any errors in Terminal 1 (Gazebo)?")
    print("\nTo see available topics, run:")
    print("  rostopic list | grep arm")

if __name__ == '__main__':
    try:
        test_arm()
    except rospy.ROSInterruptException:
        pass
