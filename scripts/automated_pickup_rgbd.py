#!/usr/bin/env python3
"""
Automated Trash Pickup System with RGBD Depth Sensing
Uses front RGBD camera for detection and depth estimation
"""

import rospy
import cv2
import numpy as np
from sensor_msgs.msg import Image
from geometry_msgs.msg import Twist
from trajectory_msgs.msg import JointTrajectory, JointTrajectoryPoint
from cv_bridge import CvBridge
from ultralytics import YOLO
import time

class AutomatedPickupRGBD:
    def __init__(self):
        rospy.init_node('automated_pickup_rgbd', anonymous=True)
        
        # Load YOLOv8 model
        model_path = '/home/catkin_ws/src/my_summit_controller/best.pt'
        self.model = YOLO(model_path)
        print(f"Loaded model: {model_path}")
        
        # Target classes (matching your trained model)
        # Available: 'ball', 'beer can', 'black trash', 'cardboard', 'coke can'
        self.target_classes = ['ball', 'coke can']
        
        # CV Bridge
        self.bridge = CvBridge()
        self.current_rgb_image = None
        self.current_depth_image = None
        self.current_ptz_image = None  # PTZ camera for red zone detection
        
        # State machine
        self.state = 'SEARCHING'
        self.target_object = None
        self.target_object_bbox = None  # Remember target's bounding box to track same object
        self.target_3d_position = None  # (x, y, z) in meters relative to camera
        self.detection_count = 0
        
        # Publishers
        self.cmd_vel_pub = rospy.Publisher('/robot/robotnik_base_control/cmd_vel', Twist, queue_size=1)
        self.arm_pub = rospy.Publisher('/robot/arm_controller/command', JointTrajectory, queue_size=1)
        self.gripper_pub = rospy.Publisher('/robot/gripper_controller/command', JointTrajectory, queue_size=1)
        
        # Subscribers - using RGBD camera
        self.rgb_sub = rospy.Subscriber('/robot/front_rgbd_camera/rgb/image_raw', 
                                        Image, self.rgb_callback)
        self.depth_sub = rospy.Subscriber('/robot/front_rgbd_camera/depth/image_raw',
                                         Image, self.depth_callback)
        
        # PTZ camera for red zone detection (better view angle)
        self.ptz_sub = rospy.Subscriber('/robot/robot_front_ptz_camera/image_raw',
                                       Image, self.ptz_callback)
        
        # Odometry for navigation
        from nav_msgs.msg import Odometry
        self.current_x = 0.0
        self.current_y = 0.0
        self.current_yaw = 0.0
        self.odom_sub = rospy.Subscriber('/robot/robotnik_base_control/odom', 
                                        Odometry, self.odom_callback)
        
        # Dropoff coordinates
        self.dropoff_x = -2.0
        self.dropoff_y = -3.0
        
        print("Automated Pickup System with RGBD Initialized")
        print("Using front RGBD camera for RGB + Depth sensing")
        print("Target classes:", self.target_classes)
        
    def rgb_callback(self, msg):
        """Store latest RGB image"""
        try:
            self.current_rgb_image = self.bridge.imgmsg_to_cv2(msg, "bgr8")
        except Exception as e:
            rospy.logerr(f"RGB conversion error: {e}")
    
    def depth_callback(self, msg):
        """Store latest depth image"""
        try:
            # Depth image is in mm (millimeters) or m (meters) depending on camera
            self.current_depth_image = self.bridge.imgmsg_to_cv2(msg, desired_encoding="passthrough")
        except Exception as e:
            rospy.logerr(f"Depth conversion error: {e}")
    
    def ptz_callback(self, msg):
        """Store latest PTZ camera image for red zone detection"""
        try:
            self.current_ptz_image = self.bridge.imgmsg_to_cv2(msg, "bgr8")
        except Exception as e:
            rospy.logerr(f"PTZ conversion error: {e}")
    
    def odom_callback(self, msg):
        """Track robot position from odometry"""
        try:
            from tf.transformations import euler_from_quaternion
        except ImportError:
            # If tf not available, calculate yaw manually
            orientation = msg.pose.pose.orientation
            # Simple yaw calculation from quaternion
            siny_cosp = 2 * (orientation.w * orientation.z + orientation.x * orientation.y)
            cosy_cosp = 1 - 2 * (orientation.y * orientation.y + orientation.z * orientation.z)
            import math
            self.current_yaw = math.atan2(siny_cosp, cosy_cosp)
            self.current_x = msg.pose.pose.position.x
            self.current_y = msg.pose.pose.position.y
            return
        
        self.current_x = msg.pose.pose.position.x
        self.current_y = msg.pose.pose.position.y
        
        # Convert quaternion to yaw angle
        orientation = msg.pose.pose.orientation
        quaternion = (orientation.x, orientation.y, orientation.z, orientation.w)
        euler = euler_from_quaternion(quaternion)
        self.current_yaw = euler[2]  # yaw is rotation around z-axis
    
    def get_object_3d_position(self, detection):
        """Calculate 3D position of object using depth information"""
        if self.current_depth_image is None:
            return None
        
        # Get bounding box center
        center_x = int(detection['center_x'])
        center_y = int(detection['center_y'])
        
        # Sample depth around the center (average to reduce noise)
        sample_size = 10
        y_min = max(0, center_y - sample_size)
        y_max = min(self.current_depth_image.shape[0], center_y + sample_size)
        x_min = max(0, center_x - sample_size)
        x_max = min(self.current_depth_image.shape[1], center_x + sample_size)
        
        depth_sample = self.current_depth_image[y_min:y_max, x_min:x_max]
        
        # Filter out invalid depths (0 or NaN)
        valid_depths = depth_sample[depth_sample > 0]
        if len(valid_depths) == 0:
            return None
        
        # Get median depth (more robust than mean)
        depth = np.median(valid_depths)
        
        # Convert depth to meters if needed (check if values are very large = mm)
        if depth > 100:  # Likely in millimeters
            depth = depth / 1000.0
        
        # Simple pinhole camera model to get x, y from pixel coordinates
        # Camera intrinsics for Orbbec Astra (approximate)
        fx = 570.0  # focal length x
        fy = 570.0  # focal length y
        cx = self.current_rgb_image.shape[1] / 2  # principal point x
        cy = self.current_rgb_image.shape[0] / 2  # principal point y
        
        # Calculate 3D position relative to camera
        z = depth  # Distance forward from camera
        x = (center_x - cx) * z / fx  # Horizontal offset (left/right)
        y = (center_y - cy) * z / fy  # Vertical offset (up/down)
        
        return {'x': x, 'y': y, 'z': z}
    
    def detect_cardboard_dropoff(self):
        """Detect cardboard box for dropoff using YOLOv8 on RGBD camera"""
        if self.current_rgb_image is None:
            return None
        
        results = self.model.predict(self.current_rgb_image, conf=0.4, verbose=False)
        
        for result in results:
            boxes = result.boxes
            for box in boxes:
                cls_id = int(box.cls[0])
                class_name = self.model.names[cls_id]
                
                if class_name == 'cardboard':
                    x1, y1, x2, y2 = box.xyxy[0].cpu().numpy()
                    conf = float(box.conf[0])
                    
                    # Calculate center and size
                    center_x = (x1 + x2) / 2
                    center_y = (y1 + y2) / 2
                    width = x2 - x1
                    height = y2 - y1
                    area = width * height
                    
                    return {
                        'center_x': center_x,
                        'center_y': center_y,
                        'width': width,
                        'height': height,
                        'area': area,
                        'confidence': conf
                    }
        
        return None
    
    def detect_red_zone(self):
        """Detect red dropoff zone using color filtering on PTZ camera"""
        if self.current_ptz_image is None:
            return None
        
        # Convert to HSV for better color detection
        hsv = cv2.cvtColor(self.current_ptz_image, cv2.COLOR_BGR2HSV)
        
        # Red color range in HSV (red wraps around, so use two ranges)
        lower_red1 = np.array([0, 100, 100])
        upper_red1 = np.array([10, 255, 255])
        lower_red2 = np.array([160, 100, 100])
        upper_red2 = np.array([180, 255, 255])
        
        # Create masks
        mask1 = cv2.inRange(hsv, lower_red1, upper_red1)
        mask2 = cv2.inRange(hsv, lower_red2, upper_red2)
        red_mask = cv2.bitwise_or(mask1, mask2)
        
        # Find contours
        contours, _ = cv2.findContours(red_mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        
        if not contours:
            return None
        
        # Find largest red region (the dropoff zone)
        largest_contour = max(contours, key=cv2.contourArea)
        area = cv2.contourArea(largest_contour)
        
        # Ignore small red regions (like coke cans)
        if area < 5000:  # Dropoff zone should be large
            return None
        
        # Get center of red zone
        M = cv2.moments(largest_contour)
        if M["m00"] == 0:
            return None
        
        cx = int(M["m10"] / M["m00"])
        cy = int(M["m01"] / M["m00"])
        
        return {'center_x': cx, 'center_y': cy, 'area': area}
    
    def detect_objects(self):
        """Run YOLOv8 detection on current RGB image"""
        if self.current_rgb_image is None:
            return []
        
        results = self.model.predict(self.current_rgb_image, conf=0.5, verbose=False)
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
                    
                    detection = {
                        'class': class_name,
                        'confidence': conf,
                        'center_x': center_x,
                        'center_y': center_y,
                        'width': width,
                        'height': height,
                        'bbox': (x1, y1, x2, y2)
                    }
                    
                    # Add 3D position from depth
                    pos_3d = self.get_object_3d_position(detection)
                    if pos_3d:
                        detection['position_3d'] = pos_3d
                    
                    detections.append(detection)
        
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
        traj = JointTrajectory()
        traj.header.stamp = rospy.Time.now()
        traj.joint_names = ['robot_arm_left_finger_joint']
        point = JointTrajectoryPoint()
        point.positions = [0.037]
        point.velocities = [0.0]
        point.time_from_start = rospy.Duration(1.5)
        traj.points.append(point)
        self.gripper_pub.publish(traj)
        rospy.sleep(2.0)
    
    def close_gripper(self):
        """Close gripper"""
        traj = JointTrajectory()
        traj.header.stamp = rospy.Time.now()
        traj.joint_names = ['robot_arm_left_finger_joint']
        point = JointTrajectoryPoint()
        point.positions = [0.0]
        point.velocities = [0.0]
        point.time_from_start = rospy.Duration(2.0)
        traj.points.append(point)
        self.gripper_pub.publish(traj)
        rospy.sleep(2.5)
    
    def arm_to_pickup_position(self):
        """Move arm to ground pickup position - for front-facing approach"""
        print("Moving arm to pickup position...")
        # Joint order: [waist, shoulder, elbow, forearm_roll, wrist_angle, wrist_rotate]
        # Shoulder: positive = down - MAXIMUM 1.2 for absolute lowest reach
        traj = JointTrajectory()
        traj.header.stamp = rospy.Time.now()
        traj.joint_names = ['robot_arm_waist_joint', 'robot_arm_shoulder_joint', 
                           'robot_arm_elbow_joint', 'robot_arm_forearm_roll_joint',
                           'robot_arm_wrist_angle_joint', 'robot_arm_wrist_rotate_joint']
        point = JointTrajectoryPoint()
        point.positions = [0.0, 1.2, 0.8, 0.0, -1.4, 0.0]  # MAX extension
        point.velocities = [0.0] * 6
        point.time_from_start = rospy.Duration(4.0)  # More time for larger movement
        traj.points.append(point)
        self.arm_pub.publish(traj)
        rospy.sleep(4.5)
    
    def arm_to_carry_position(self):
        """Lift arm to carry position"""
        print("Lifting object...")
        # Shoulder: negative = up (inverted)
        traj = JointTrajectory()
        traj.header.stamp = rospy.Time.now()
        traj.joint_names = ['robot_arm_waist_joint', 'robot_arm_shoulder_joint', 
                           'robot_arm_elbow_joint', 'robot_arm_forearm_roll_joint',
                           'robot_arm_wrist_angle_joint', 'robot_arm_wrist_rotate_joint']
        point = JointTrajectoryPoint()
        point.positions = [0.0, -0.5, 0.3, 0.0, 0.0, 0.0]  # shoulder -0.5 = up
        point.velocities = [0.0] * 6
        point.time_from_start = rospy.Duration(3.0)
        traj.points.append(point)
        self.arm_pub.publish(traj)
        rospy.sleep(3.5)
    
    def arm_to_home_position(self):
        """Return arm to home position"""
        print("Returning arm to home...")
        traj = JointTrajectory()
        traj.header.stamp = rospy.Time.now()
        traj.joint_names = ['robot_arm_waist_joint', 'robot_arm_shoulder_joint', 
                           'robot_arm_elbow_joint', 'robot_arm_forearm_roll_joint',
                           'robot_arm_wrist_angle_joint', 'robot_arm_wrist_rotate_joint']
        point = JointTrajectoryPoint()
        point.positions = [0.0, 0.0, 0.0, 0.0, 0.0, 0.0]
        point.velocities = [0.0] * 6
        point.time_from_start = rospy.Duration(2.0)
        traj.points.append(point)
        self.arm_pub.publish(traj)
        rospy.sleep(2.5)
    
    def align_with_object(self, detection):
        """Align robot with detected object using horizontal position"""
        if 'position_3d' not in detection:
            # Fallback to image-based alignment
            image_width = self.current_rgb_image.shape[1]
            image_center = image_width / 2
            object_center = detection['center_x']
            error = object_center - image_center
            tolerance = 80
        else:
            # Use 3D position for alignment
            # x is left/right offset from camera center
            lateral_offset = detection['position_3d']['x']
            tolerance = 0.05  # 5cm tolerance
            error = lateral_offset * 100  # Convert to pseudo-pixel for comparison
        
        print(f"Alignment - Lateral offset: {lateral_offset:.3f}m" if 'position_3d' in detection else f"Alignment - Pixel error: {error:.0f}")
        
        if 'position_3d' in detection and abs(lateral_offset) < tolerance:
            return True
        elif 'position_3d' not in detection and abs(error) < 80:
            return True
        
        # Rotate to align
        if ('position_3d' in detection and lateral_offset > 0) or error > 0:
            self.rotate(-0.15)  # Object on right
        else:
            self.rotate(0.15)   # Object on left
        
        return False
    
    def navigate_to_cardboard(self):
        """Navigate to cardboard box for dropoff using visual servoing"""
        print("Navigating to cardboard dropoff using vision...")
        
        # First, do a full 360 rotation to find cardboard
        print("Scanning 360 degrees for cardboard...")
        rotation_time = 0
        found_during_scan = False
        
        while rotation_time < 100:  # 10 seconds of rotation
            cardboard = self.detect_cardboard_dropoff()
            if cardboard and cardboard['area'] > 2000:  # Found a cardboard box
                print(f"Found cardboard during scan! Conf: {cardboard['confidence']:.2f}, Area: {cardboard['area']:.0f}")
                found_during_scan = True
                self.stop_robot()
                rospy.sleep(0.5)
                break
            
            self.rotate(0.2)  # Slower rotation
            rotation_time += 1
            rospy.sleep(0.1)
        
        if not found_during_scan:
            print("Cardboard not found during 360 scan!")
            return False
        
        # Now approach the cardboard
        timeout = 0
        
        while timeout < 200:  # 20 second timeout for approach
            cardboard = self.detect_cardboard_dropoff()
            
            if cardboard is None or cardboard['area'] < 2000:
                # Lost it, rotate slowly to find again
                print("Lost cardboard, searching...")
                self.rotate(0.2)
                timeout += 1
                rospy.sleep(0.1)
                continue
            
            image_width = self.current_rgb_image.shape[1]
            image_height = self.current_rgb_image.shape[0]
            image_center_x = image_width / 2
            
            cardboard_center_x = cardboard['center_x']
            cardboard_area = cardboard['area']
            
            # Calculate horizontal error
            error_x = cardboard_center_x - image_center_x
            
            # Calculate how close we are (based on cardboard size in image)
            cardboard_ratio = cardboard_area / (image_width * image_height)
            
            print(f"Cardboard - Area: {cardboard_area:.0f}, Ratio: {cardboard_ratio:.3f}, Error: {error_x:.0f}")
            
            # Stop when cardboard is large enough (we're close)
            if cardboard_ratio > 0.08:  # Cardboard fills 8% of image
                print("Reached cardboard!")
                self.stop_robot()
                return True
            
            # Align with cardboard center
            if abs(error_x) > 40:  # Not centered
                if error_x > 0:
                    self.rotate(-0.15)  # Cardboard on right
                else:
                    self.rotate(0.15)   # Cardboard on left
            else:
                # Aligned, move forward
                self.move_forward(0.15)
            
            timeout += 1
            rospy.sleep(0.1)
        
        print("Timeout while approaching cardboard")
        return False
    
    def navigate_to_red_zone(self):
        """Navigate to red dropoff zone using visual servoing"""
        print("Navigating to red dropoff zone using vision...")
        
        # First, do a full 360 rotation to find the zone
        print("Scanning 360 degrees for red zone...")
        rotation_time = 0
        found_during_scan = False
        
        while rotation_time < 100:  # 10 seconds of rotation
            red_zone = self.detect_red_zone()
            if red_zone and red_zone['area'] > 3000:  # Lower threshold
                print(f"Found red zone during scan! Area: {red_zone['area']:.0f}")
                found_during_scan = True
                self.stop_robot()
                rospy.sleep(0.5)
                break
            
            self.rotate(0.2)  # Slower rotation to not miss it
            rotation_time += 1
            rospy.sleep(0.1)
        
        if not found_during_scan:
            print("Red zone not found during 360 scan!")
            return False
        
        # Now approach the zone
        timeout = 0
        
        while timeout < 200:  # 20 second timeout for approach
            red_zone = self.detect_red_zone()
            
            if red_zone is None or red_zone['area'] < 3000:
                # Lost it, rotate slowly to find again
                print("Lost red zone, searching...")
                self.rotate(0.2)
                timeout += 1
                rospy.sleep(0.1)
                continue
            
            image_width = self.current_ptz_image.shape[1]
            image_height = self.current_ptz_image.shape[0]
            image_center_x = image_width / 2
            
            zone_center_x = red_zone['center_x']
            zone_area = red_zone['area']
            
            # Calculate horizontal error
            error_x = zone_center_x - image_center_x
            
            # Calculate how close we are (based on zone size in image)
            zone_ratio = zone_area / (image_width * image_height)
            
            print(f"Red zone - Area: {zone_area:.0f}, Ratio: {zone_ratio:.3f}, Error: {error_x:.0f}")
            
            # Stop when zone is large enough (we're close)
            if zone_ratio > 0.12:  # Zone fills 12% of image (lower threshold)
                print("Reached red zone!")
                self.stop_robot()
                return True
            
            # Align with zone center
            if abs(error_x) > 40:  # Not centered (tighter tolerance)
                if error_x > 0:
                    self.rotate(-0.15)  # Zone on right
                else:
                    self.rotate(0.15)   # Zone on left
            else:
                # Aligned, move forward
                self.move_forward(0.15)
            
            timeout += 1
            rospy.sleep(0.1)
        
        print("Timeout while approaching red zone")
        return False
    
    def is_object_close(self, detection):
        """Check if object is close enough to pick using depth"""
        if 'position_3d' not in detection:
            # Fallback to image-based distance
            image_height = self.current_rgb_image.shape[0]
            object_height_ratio = detection['height'] / image_height
            print(f"Object height ratio: {object_height_ratio:.3f} (need > 0.20 to pick)")
            return object_height_ratio > 0.20
        
        # Use actual 3D distance
        distance = detection['position_3d']['z']
        print(f"Object distance: {distance:.2f}m (need < 0.6m to pick)")
        
        # Pick when object is within 60cm
        return distance < 0.6
    
    def run(self):
        """Main control loop"""
        rate = rospy.Rate(10)
        
        # Initialize arm
        print("Initializing arm and gripper...")
        self.open_gripper()
        self.arm_to_home_position()
        
        while not rospy.is_shutdown():
            
            if self.state == 'SEARCHING':
                print("STATE: SEARCHING for target objects...")
                detections = self.detect_objects()
                
                if detections:
                    # Select object with valid 3D position, or largest one
                    valid_3d = [d for d in detections if 'position_3d' in d]
                    if valid_3d:
                        self.target_object = min(valid_3d, key=lambda d: d['position_3d']['z'])  # Closest
                        self.target_object_bbox = self.target_object['bbox']  # Save bbox for tracking
                        pos = self.target_object['position_3d']
                        print(f"Found {self.target_object['class']} at ({pos['x']:.2f}, {pos['y']:.2f}, {pos['z']:.2f})m - LOCKED ON")
                    else:
                        self.target_object = max(detections, key=lambda d: d['height'])
                        self.target_object_bbox = self.target_object['bbox']
                        print(f"Found {self.target_object['class']} (no depth data) - LOCKED ON")
                    
                    self.detection_count = 0
                    self.state = 'APPROACHING'
                else:
                    self.rotate(0.3)
            
            elif self.state == 'APPROACHING':
                print("STATE: APPROACHING object...")
                detections = self.detect_objects()
                
                # Find our SAME target (by bbox overlap)
                target_detected = False
                best_match = None
                best_overlap = 0
                
                for det in detections:
                    if det['class'] == self.target_object['class']:
                        # Calculate bbox overlap with original target
                        bbox1 = self.target_object_bbox
                        bbox2 = det['bbox']
                        
                        # Calculate intersection area
                        x_left = max(bbox1[0], bbox2[0])
                        y_top = max(bbox1[1], bbox2[1])
                        x_right = min(bbox1[2], bbox2[2])
                        y_bottom = min(bbox1[3], bbox2[3])
                        
                        if x_right > x_left and y_bottom > y_top:
                            intersection = (x_right - x_left) * (y_bottom - y_top)
                            bbox1_area = (bbox1[2] - bbox1[0]) * (bbox1[3] - bbox1[1])
                            overlap_ratio = intersection / bbox1_area
                            
                            if overlap_ratio > best_overlap:
                                best_overlap = overlap_ratio
                                best_match = det
                
                # Accept if >30% overlap OR if it's the only object of this class
                if best_match and (best_overlap > 0.3 or len([d for d in detections if d['class'] == self.target_object['class']]) == 1):
                    target_detected = True
                    self.target_object = best_match
                    self.target_object_bbox = best_match['bbox']  # Update bbox
                    if 'position_3d' in best_match:
                        pos = best_match['position_3d']
                        print(f"Tracking SAME {best_match['class']}: dist={pos['z']:.2f}m, overlap={best_overlap:.2f}")
                
                if not target_detected:
                    print("Lost target object, returning to SEARCHING")
                    self.stop_robot()
                    self.state = 'SEARCHING'
                    self.target_object_bbox = None
                    continue
                
                # Check if close enough
                if self.is_object_close(self.target_object):
                    print("Object is close enough!")
                    self.stop_robot()
                    rospy.sleep(0.5)
                    self.state = 'PICKING'
                    continue
                
                # Align and approach
                aligned = self.align_with_object(self.target_object)
                
                if aligned:
                    print("Aligned! Moving forward...")
                    self.move_forward(0.15)
                else:
                    print("Aligning...")
                
                self.detection_count += 1
                if self.detection_count > 150:
                    print("Failed to reach object, returning to SEARCHING")
                    self.stop_robot()
                    self.state = 'SEARCHING'
                    self.detection_count = 0
            
            elif self.state == 'PICKING':
                print("STATE: PICKING up object...")
                self.stop_robot()
                rospy.sleep(1.0)
                
                # Open gripper first
                self.open_gripper()
                
                # Lower arm to pickup position
                self.arm_to_pickup_position()
                
                # Move forward MORE - arm can't reach directly below robot
                print("Moving forward to position gripper over object...")
                self.move_forward(0.1)
                rospy.sleep(3.5)  # Move farther forward
                self.stop_robot()
                rospy.sleep(0.5)
                
                # Close gripper
                print("Closing gripper...")
                self.close_gripper()
                
                # Lift object
                print("Lifting object...")
                self.arm_to_carry_position()
                
                print("Object picked! Searching for red dropoff zone...")
                self.state = 'CARRYING'
            
            elif self.state == 'CARRYING':
                print("STATE: CARRYING to dropoff location...")
                
                # Navigate to cardboard box for dropoff
                success = self.navigate_to_cardboard()
                
                if success:
                    print("Successfully reached cardboard!")
                    self.state = 'DROPPING'
                else:
                    print("Failed to reach cardboard, returning to home")
                    self.arm_to_home_position()
                    self.state = 'DONE'
            
            elif self.state == 'DROPPING':
                print("STATE: DROPPING object...")
                
                # Lower arm to ground to drop
                traj = JointTrajectory()
                traj.header.stamp = rospy.Time.now()
                traj.joint_names = ['robot_arm_waist_joint', 'robot_arm_shoulder_joint', 
                                   'robot_arm_elbow_joint', 'robot_arm_forearm_roll_joint',
                                   'robot_arm_wrist_angle_joint', 'robot_arm_wrist_rotate_joint']
                point = JointTrajectoryPoint()
                point.positions = [0.0, 0.5, 0.7, 0.0, -0.5, 0.0]  # Lower position
                point.velocities = [0.0] * 6
                point.time_from_start = rospy.Duration(2.0)
                traj.points.append(point)
                self.arm_pub.publish(traj)
                rospy.sleep(2.5)
                
                self.open_gripper()
                self.arm_to_home_position()
                
                print("TASK COMPLETE!")
                self.state = 'DONE'
            
            elif self.state == 'DONE':
                print("Mission accomplished.")
                self.stop_robot()
                rospy.sleep(2.0)
                break
            
            rate.sleep()
        
        self.stop_robot()
        print("Automated Pickup System stopped.")

if __name__ == '__main__':
    try:
        pickup = AutomatedPickupRGBD()
        pickup.run()
    except rospy.ROSInterruptException:
        pass
