#!/usr/bin/env python3
"""
Real-time YOLOv8 object detection on robot camera feeds.
Shows camera view with detection bounding boxes in a separate window.

Usage:
  1. Launch simulation
  2. Run: python3 yolov8_detection_viewer.py
  3. Press 'q' to quit, 'p' to pause, '1'/'2' to switch cameras
"""

import rospy
import cv2
import numpy as np
from sensor_msgs.msg import Image
from cv_bridge import CvBridge
from ultralytics import YOLO
import time

class YOLOv8DetectionViewer:
    def __init__(self):
        rospy.init_node('yolov8_detection_viewer', anonymous=True)
        
        self.bridge = CvBridge()
        self.ptz_image = None
        self.rgbd_image = None
        self.current_camera = 'ptz'  # 'ptz' or 'rgbd'
        self.paused = False
        
        # Model selection - Change here to try different models
        # Options: 'yolov8n.pt' (nano), 'yolov8s.pt' (small), 'yolov8m.pt' (medium),
        #          'yolov8l.pt' (large), 'yolov8x.pt' (xlarge)
        # Custom model: '/home/catkin_ws/src/my_summit_controller/best.pt'
        model_name = '/home/catkin_ws/src/my_summit_controller/best.pt'  # Your trained model
        
        # Load YOLOv8 model
        print(f"Loading YOLOv8 model: {model_name}...")
        try:
            self.model = YOLO(model_name)
            print(f"✓ Model loaded: {model_name}")
            if 'best.pt' in model_name:
                print("  Using CUSTOM TRAINED MODEL for trash detection!")
            else:
                print("  Available models: yolov8n/s/m/l/x.pt (n=fastest, x=most accurate)")
        except Exception as e:
            print(f"Error loading model: {e}")
            return
        
        # Detection settings
        self.conf_threshold = 0.5  # Confidence threshold
        self.show_labels = True
        self.show_conf = True
        
        # Subscribe to camera topics
        rospy.Subscriber('/robot/robot_front_ptz_camera/image_raw', Image, self.ptz_callback)
        rospy.Subscriber('/robot/front_rgbd_camera/rgb/image_raw', Image, self.rgbd_callback)
        
        # FPS calculation
        self.fps = 0
        self.frame_count = 0
        self.start_time = time.time()
        
        print("\n" + "="*70)
        print("YOLOV8 REAL-TIME DETECTION VIEWER")
        print("="*70)
        print("Controls:")
        print("  'q' - Quit")
        print("  'p' - Pause/Resume")
        print("  '1' - Switch to PTZ camera (45° downward)")
        print("  '2' - Switch to RGBD camera (front view)")
        print("  '+' - Increase confidence threshold")
        print("  '-' - Decrease confidence threshold")
        print("="*70 + "\n")
        
    def ptz_callback(self, msg):
        try:
            self.ptz_image = self.bridge.imgmsg_to_cv2(msg, "bgr8")
        except Exception as e:
            rospy.logerr(f"PTZ conversion error: {e}")
    
    def rgbd_callback(self, msg):
        try:
            self.rgbd_image = self.bridge.imgmsg_to_cv2(msg, "bgr8")
        except Exception as e:
            rospy.logerr(f"RGBD conversion error: {e}")
    
    def draw_detections(self, image, results):
        """Draw bounding boxes and labels on image"""
        annotated_img = image.copy()
        
        for result in results:
            boxes = result.boxes
            for box in boxes:
                # Get box coordinates
                x1, y1, x2, y2 = map(int, box.xyxy[0])
                confidence = float(box.conf[0])
                class_id = int(box.cls[0])
                class_name = self.model.names[class_id]
                
                if confidence < self.conf_threshold:
                    continue
                
                # Draw bounding box
                color = (0, 255, 0)  # Green
                cv2.rectangle(annotated_img, (x1, y1), (x2, y2), color, 2)
                
                # Draw label
                if self.show_labels:
                    label = f"{class_name}"
                    if self.show_conf:
                        label += f" {confidence:.2f}"
                    
                    # Background for text
                    (text_width, text_height), _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.6, 2)
                    cv2.rectangle(annotated_img, (x1, y1 - text_height - 10), (x1 + text_width, y1), color, -1)
                    cv2.putText(annotated_img, label, (x1, y1 - 5), 
                               cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 0, 0), 2)
        
        return annotated_img
    
    def add_info_overlay(self, image):
        """Add FPS and camera info overlay"""
        # Calculate FPS
        self.frame_count += 1
        if self.frame_count % 10 == 0:
            elapsed = time.time() - self.start_time
            self.fps = self.frame_count / elapsed
        
        # Create info text
        camera_name = "PTZ Camera (45° down)" if self.current_camera == 'ptz' else "RGBD Camera (front)"
        info_text = [
            f"Camera: {camera_name}",
            f"FPS: {self.fps:.1f}",
            f"Conf: {self.conf_threshold:.2f}",
            f"Status: {'PAUSED' if self.paused else 'RUNNING'}"
        ]
        
        # Draw semi-transparent background
        overlay = image.copy()
        cv2.rectangle(overlay, (10, 10), (350, 120), (0, 0, 0), -1)
        image = cv2.addWeighted(overlay, 0.6, image, 0.4, 0)
        
        # Draw text
        y_offset = 30
        for text in info_text:
            cv2.putText(image, text, (20, y_offset), 
                       cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1)
            y_offset += 20
        
        return image
    
    def run(self):
        rospy.sleep(2)  # Wait for topics
        
        print("Waiting for camera data...")
        cv2.namedWindow('YOLOv8 Detection', cv2.WINDOW_NORMAL)
        cv2.resizeWindow('YOLOv8 Detection', 1280, 720)
        
        rate = rospy.Rate(30)  # 30 Hz
        
        while not rospy.is_shutdown():
            # Get current camera image
            if self.current_camera == 'ptz':
                current_image = self.ptz_image
            else:
                current_image = self.rgbd_image
            
            if current_image is None:
                rate.sleep()
                continue
            
            if not self.paused:
                # Run YOLOv8 detection
                results = self.model(current_image, conf=self.conf_threshold, verbose=False)
                
                # Draw detections
                annotated_img = self.draw_detections(current_image, results)
            else:
                annotated_img = current_image.copy()
            
            # Add info overlay
            display_img = self.add_info_overlay(annotated_img)
            
            # Display
            cv2.imshow('YOLOv8 Detection', display_img)
            
            # Handle keyboard input
            key = cv2.waitKey(1) & 0xFF
            
            if key == ord('q'):
                print("\nQuitting...")
                break
            elif key == ord('p'):
                self.paused = not self.paused
                print(f"{'Paused' if self.paused else 'Resumed'}")
            elif key == ord('1'):
                self.current_camera = 'ptz'
                print("Switched to PTZ camera")
            elif key == ord('2'):
                self.current_camera = 'rgbd'
                print("Switched to RGBD camera")
            elif key == ord('+') or key == ord('='):
                self.conf_threshold = min(0.95, self.conf_threshold + 0.05)
                print(f"Confidence threshold: {self.conf_threshold:.2f}")
            elif key == ord('-') or key == ord('_'):
                self.conf_threshold = max(0.05, self.conf_threshold - 0.05)
                print(f"Confidence threshold: {self.conf_threshold:.2f}")
            
            rate.sleep()
        
        cv2.destroyAllWindows()
        print("\n" + "="*70)
        print("Detection viewer closed")
        print("="*70)

if __name__ == '__main__':
    try:
        viewer = YOLOv8DetectionViewer()
        viewer.run()
    except rospy.ROSInterruptException:
        pass
    except Exception as e:
        print(f"Error: {e}")
        import traceback
        traceback.print_exc()
