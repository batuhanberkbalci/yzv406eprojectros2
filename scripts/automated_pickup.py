#!/usr/bin/env python3
"""
Automated Trash Pickup System
Detects trash using YOLOv8, navigates to it, picks it up, and drops it off
"""

import rospy
import cv2
import numpy as np
from sensor_msgs.msg import Image
from geometry_msgs.msg import Twist
from std_msgs.msg import Float64
from cv_bridge import CvBridge
from ultralytics import YOLO
import time

class AutomatedPickup:
    def __init__(self):
        rospy.init_node('automated_pickup', anonymous=True)
        
        # Load YOLOv8 model
        model_path = '/home/catkin_ws/src/my_summit_controller/best.pt'
        self.model = YOLO(model_path)
        print(f"Loaded model: {model_path}")
        
        # Target classes (matching your trained model)
        # Available: 'ball', 'beer can', 'black trash', 'cardboard', 'coke can'
        self.target_classes = ['ball', 'coke can']
        
        # CV Bridge
        self.bridge = CvBridge()
        self.current_image = None
        
        # State machine
        self.state = 'SEARCHING'  # SEARCHING, APPROACHING, ALIGNING, PICKING, CARRYING, DROPPING, DONE
        self.target_object = None
        self.detection_count = 0
        
        # Publishers
        self.cmd_vel_pub = rospy.Publisher('/robot/robotnik_base_control/cmd_vel', Twist, queue_size=1)
        self.gripper_pub = rospy.Publisher('/robot/arm_gripper_controller/command', Float64, queue_size=1)
        self.shoulder_pub = rospy.Publisher('/robot/arm_shoulder_controller/command', Float64, queue_size=1)
        self.elbow_pub = rospy.Publisher('/robot/arm_elbow_controller/command', Float64, queue_size=1)
        self.wrist_pub = rospy.Publisher('/robot/arm_wrist_angle_controller/command', Float64, queue_size=1)
        
        # Subscriber - using PTZ camera for detection
        self.image_sub = rospy.Subscriber('/robot/robot_front_ptz_camera/image_raw', 
                                         Image, self.image_callback)
        
        # Dropoff coordinates
        self.dropoff_x = -2.0
        self.dropoff_y = -3.0
        
        print("Automated Pickup System Initialized")
        print("Target classes:", self.target_classes)
        
    def image_callback(self, msg):
        """Store latest image"""
        try:
            self.current_image = self.bridge.imgmsg_to_cv2(msg, "bgr8")
        except Exception as e:
            rospy.logerr(f"Image conversion error: {e}")
    
    def detect_objects(self):
        """Run YOLOv8 detection on current image"""
        if self.current_image is None:
            return []
        
        results = self.model.predict(self.current_image, conf=0.5, verbose=False)
        detections = []
        
        for result in results:
            boxes = result.boxes
            for box in boxes:
                cls_id = int(box.cls[0])
                class_name = self.model.names[cls_id]
                
                if class_name in self.target_classes:
                    x1, y1, x2, y2 = box.xyxy[0].cpu().numpy()
                    conf = float(box.conf[0])
                    
                    # Calculate center and size
                    center_x = (x1 + x2) / 2
                    center_y = (y1 + y2) / 2
                    width = x2 - x1
                    height = y2 - y1
                    
                    detections.append({
                        'class': class_name,
                        'confidence': conf,
                        'center_x': center_x,
                        'center_y': center_y,
                        'width': width,
                        'height': height,
                        'bbox': (x1, y1, x2, y2)
                    })
        
        return detections
    
    def stop_robot(self):
        """Stop all robot movement"""
        twist = Twist()
        self.cmd_vel_pub.publish(twist)
    
    def move_forward(self, speed=0.2):
        """Move robot forward"""
        twist = Twist()
        twist.linear.x = speed
        self.cmd_vel_pub.publish(twist)
    
    def rotate(self, angular_speed=0.3):
        """Rotate robot (positive = left, negative = right)"""
        twist = Twist()
        twist.angular.z = angular_speed
        self.cmd_vel_pub.publish(twist)
    
    def open_gripper(self):
        """Open gripper"""
        self.gripper_pub.publish(0.037)
        rospy.sleep(1.5)
    
    def close_gripper(self):
        """Close gripper"""
        self.gripper_pub.publish(0.0)
        rospy.sleep(2.0)
    
    def arm_to_pickup_position(self):
        """Move arm to ground pickup position"""
        print("Moving arm to pickup position...")
        self.shoulder_pub.publish(-0.6)
        self.elbow_pub.publish(0.9)
        self.wrist_pub.publish(-1.2)
        rospy.sleep(3.0)
    
    def arm_to_carry_position(self):
        """Lift arm to carry position"""
        print("Lifting object...")
        self.shoulder_pub.publish(0.5)
        self.elbow_pub.publish(0.3)
        self.wrist_pub.publish(0.0)
        rospy.sleep(3.0)
    
    def arm_to_home_position(self):
        """Return arm to home position"""
        print("Returning arm to home...")
        self.shoulder_pub.publish(0.0)
        self.elbow_pub.publish(0.0)
        self.wrist_pub.publish(0.0)
        rospy.sleep(2.0)
    
    def align_with_object(self, detection):
        """Align robot with detected object"""
        image_width = self.current_image.shape[1]
        image_center = image_width / 2
        object_center = detection['center_x']
        
        # Calculate error from center
        error = object_center - image_center
        tolerance = 80  # pixels - increased tolerance
        
        print(f"Alignment - Object center: {object_center:.0f}, Image center: {image_center:.0f}, Error: {error:.0f}")
        
        if abs(error) < tolerance:
            return True  # Aligned
        
        # Rotate to align
        if error > 0:
            self.rotate(-0.15)  # Object on right, rotate right (slower)
        else:
            self.rotate(0.15)   # Object on left, rotate left (slower)
        
        return False
    
    def is_object_close(self, detection):
        """Check if object is close enough to pick"""
        # Based on bounding box size - larger means closer
        image_height = self.current_image.shape[0]
        object_height_ratio = detection['height'] / image_height
        
        print(f"Object height ratio: {object_height_ratio:.3f} (need > 0.20 to pick)")
        
        # If object takes up more than 20% of image height, it's close (reduced from 30%)
        return object_height_ratio > 0.20
    
    def run(self):
        """Main control loop"""
        rate = rospy.Rate(10)  # 10 Hz
        
        # Initialize arm
        print("Initializing arm and gripper...")
        self.open_gripper()
        self.arm_to_home_position()
        
        while not rospy.is_shutdown():
            
            if self.state == 'SEARCHING':
                print("STATE: SEARCHING for target objects...")
                detections = self.detect_objects()
                
                if detections:
                    # Found target, select closest/largest one
                    self.target_object = max(detections, key=lambda d: d['height'])
                    print(f"Found {self.target_object['class']} with confidence {self.target_object['confidence']:.2f}")
                    self.detection_count = 0
                    self.state = 'APPROACHING'
                else:
                    # Rotate slowly to search
                    self.rotate(0.3)
            
            elif self.state == 'APPROACHING':
                print("STATE: APPROACHING object...")
                detections = self.detect_objects()
                
                # Find our target object
                target_detected = False
                for det in detections:
                    if det['class'] == self.target_object['class']:
                        target_detected = True
                        self.target_object = det
                        print(f"Tracking {det['class']}: conf={det['confidence']:.2f}, size={det['height']:.0f}px")
                        break
                
                if not target_detected:
                    print("Lost target object, returning to SEARCHING")
                    self.stop_robot()
                    self.state = 'SEARCHING'
                    continue
                
                # Check if close enough first
                if self.is_object_close(self.target_object):
                    print("Object is close enough!")
                    self.stop_robot()
                    rospy.sleep(0.5)
                    self.state = 'PICKING'
                    continue
                
                # Align with object
                aligned = self.align_with_object(self.target_object)
                
                if aligned:
                    # Move forward toward object
                    print("Aligned! Moving forward...")
                    self.move_forward(0.12)  # Slower approach
                else:
                    # Stop forward motion while aligning
                    print("Aligning...")
                    
                self.detection_count += 1
                
                # Safety: stop after too many approach attempts
                if self.detection_count > 150:
                    print("Failed to reach object after 150 attempts, returning to SEARCHING")
                    self.stop_robot()
                    self.state = 'SEARCHING'
                    self.detection_count = 0
            
            elif self.state == 'PICKING':
                print("STATE: PICKING up object...")
                self.stop_robot()
                rospy.sleep(1.0)
                
                # Lower arm and grab
                self.arm_to_pickup_position()
                
                # Move forward slightly to ensure gripper is over object
                self.move_forward(0.1)
                rospy.sleep(1.5)
                self.stop_robot()
                
                # Close gripper
                self.close_gripper()
                
                # Lift object
                self.arm_to_carry_position()
                
                print("Object picked! Navigating to dropoff zone...")
                self.state = 'CARRYING'
            
            elif self.state == 'CARRYING':
                print("STATE: CARRYING to dropoff zone...")
                # Simple navigation: rotate and move toward dropoff
                # For more complex navigation, you'd use move_base or similar
                
                # For this demo, just move backward and rotate
                # (In real scenario, use odometry/localization to navigate to exact coordinates)
                
                print("Moving to dropoff area (simplified navigation)...")
                # Rotate 180 degrees
                self.rotate(0.5)
                rospy.sleep(6.0)
                self.stop_robot()
                
                # Move forward toward dropoff
                self.move_forward(0.2)
                rospy.sleep(5.0)
                self.stop_robot()
                
                self.state = 'DROPPING'
            
            elif self.state == 'DROPPING':
                print("STATE: DROPPING object...")
                
                # Position arm over dropoff
                self.shoulder_pub.publish(0.2)
                self.elbow_pub.publish(0.6)
                rospy.sleep(2.0)
                
                # Release object
                self.open_gripper()
                
                # Return arm to home
                self.arm_to_home_position()
                
                print("TASK COMPLETE! Object delivered to dropoff zone.")
                self.state = 'DONE'
            
            elif self.state == 'DONE':
                print("Mission accomplished. Shutting down...")
                self.stop_robot()
                rospy.sleep(2.0)
                break
            
            rate.sleep()
        
        # Cleanup
        self.stop_robot()
        print("Automated Pickup System stopped.")

if __name__ == '__main__':
    try:
        pickup = AutomatedPickup()
        pickup.run()
    except rospy.ROSInterruptException:
        pass
