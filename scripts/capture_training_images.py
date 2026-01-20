#!/usr/bin/env python3
"""
Script to capture training images from robot cameras for YOLOv8 training.
Usage: 
  1. Launch simulation
  2. Run: python3 capture_training_images.py
  3. Drive robot around using web controller
  4. Press ENTER in this terminal to save images
  5. Press 'q' to quit
"""

import rospy
import cv2
import numpy as np
from sensor_msgs.msg import Image
from cv_bridge import CvBridge
import os
from datetime import datetime

class ImageCapturer:
    def __init__(self):
        rospy.init_node('image_capturer', anonymous=True)
        
        self.bridge = CvBridge()
        self.ptz_image = None
        self.rgbd_image = None
        
        # Create output directories
        self.output_dir = "/home/catkin_ws/training_data"
        self.ptz_dir = os.path.join(self.output_dir, "ptz_camera")
        self.rgbd_dir = os.path.join(self.output_dir, "rgbd_camera")
        
        os.makedirs(self.ptz_dir, exist_ok=True)
        os.makedirs(self.rgbd_dir, exist_ok=True)
        
        # Subscribe to camera topics
        rospy.Subscriber('/robot/robot_front_ptz_camera/image_raw', Image, self.ptz_callback)
        rospy.Subscriber('/robot/front_rgbd_camera/rgb/image_raw', Image, self.rgbd_callback)
        
        self.image_count = 0
        print("\n" + "="*60)
        print("IMAGE CAPTURE TOOL FOR YOLOV8 TRAINING")
        print("="*60)
        print(f"Images will be saved to: {self.output_dir}")
        print("\nInstructions:")
        print("1. Drive robot around trash using web controller")
        print("2. Press ENTER to capture images from both cameras")
        print("3. Type 'q' and press ENTER to quit")
        print("="*60 + "\n")
        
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
    
    def capture_images(self):
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        
        saved_count = 0
        
        if self.ptz_image is not None:
            ptz_filename = os.path.join(self.ptz_dir, f"ptz_{timestamp}_{self.image_count:04d}.jpg")
            cv2.imwrite(ptz_filename, self.ptz_image)
            print(f"  ✓ Saved PTZ: {os.path.basename(ptz_filename)}")
            saved_count += 1
        else:
            print("  ✗ PTZ camera: No image available")
        
        if self.rgbd_image is not None:
            rgbd_filename = os.path.join(self.rgbd_dir, f"rgbd_{timestamp}_{self.image_count:04d}.jpg")
            cv2.imwrite(rgbd_filename, self.rgbd_image)
            print(f"  ✓ Saved RGBD: {os.path.basename(rgbd_filename)}")
            saved_count += 1
        else:
            print("  ✗ RGBD camera: No image available")
        
        if saved_count > 0:
            self.image_count += 1
            print(f"  Total images captured: {self.image_count * 2}\n")
        
    def run(self):
        rospy.sleep(2)  # Wait for topics to connect
        
        print("Ready! Waiting for camera data...")
        print("Press ENTER to capture, 'q' + ENTER to quit\n")
        
        while not rospy.is_shutdown():
            try:
                user_input = input("> ")
                
                if user_input.lower() == 'q':
                    print("\nQuitting...")
                    break
                
                print(f"\nCapturing image set #{self.image_count + 1}...")
                self.capture_images()
                
            except KeyboardInterrupt:
                print("\n\nInterrupted by user")
                break
            except Exception as e:
                print(f"Error: {e}")
        
        print("\n" + "="*60)
        print(f"CAPTURE COMPLETE!")
        print(f"Total image sets captured: {self.image_count}")
        print(f"Total images: {self.image_count * 2}")
        print(f"Location: {self.output_dir}")
        print("="*60 + "\n")
        print("Next steps:")
        print("1. Label images using Roboflow or LabelImg")
        print("2. Train YOLOv8 on your dataset")
        print("3. Deploy model for trash detection")
        print()

if __name__ == '__main__':
    try:
        capturer = ImageCapturer()
        capturer.run()
    except rospy.ROSInterruptException:
        pass
