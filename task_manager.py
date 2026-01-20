#!/usr/bin/env python3
# -*- coding: utf-8 -*-

import math
import rospy
from geometry_msgs.msg import PoseStamped, PoseWithCovarianceStamped
from std_srvs.srv import SetBool

class TaskManager:
    def __init__(self):
        self.map_frame = rospy.get_param("~map_frame", "robot_map")
        self.arrive_radius = float(rospy.get_param("~arrive_radius", 0.35))

        self.capacity_max = int(rospy.get_param("~capacity_max", 3))
        self.capacity = 0

        # Dumpster pose (set these from RViz /goal echo)
        self.dump_x = float(rospy.get_param("~dump_x", 0.0))
        self.dump_y = float(rospy.get_param("~dump_y", 0.0))

        self.robot_xy = None
        self.current_goal = None
        self.mode = "IDLE"   # IDLE, GO_TRASH, GO_DUMP

        self.sub_pose = rospy.Subscriber("/robot/amcl_pose", PoseWithCovarianceStamped, self.cb_pose, queue_size=10)
        self.sub_next = rospy.Subscriber("/next_trash_goal", PoseStamped, self.cb_next_goal, queue_size=10)

        self.pub_mb_goal = rospy.Publisher("/robot/move_base_simple/goal", PoseStamped, queue_size=10)

        rospy.wait_for_service("/trash_memory/mark_nearest", timeout=5.0)
        self.srv_mark_nearest = rospy.ServiceProxy("/trash_memory/mark_nearest", SetBool)

        self.timer = rospy.Timer(rospy.Duration(0.2), self.on_timer)  # 5 Hz

        rospy.loginfo("[task_manager] started. capacity_max=%d dump=(%.2f, %.2f)",
                      self.capacity_max, self.dump_x, self.dump_y)

    def cb_pose(self, msg):
        self.robot_xy = (float(msg.pose.pose.position.x), float(msg.pose.pose.position.y))

    def cb_next_goal(self, msg: PoseStamped):
        # only accept map frame goals
        if msg.header.frame_id != self.map_frame:
            return

        # if we're going to dump, ignore trash goals for now
        if self.mode == "GO_DUMP":
            return

        # if capacity full, go dump instead
        if self.capacity >= self.capacity_max:
            self.set_dump_goal()
            return

        # set current trash goal
        self.current_goal = msg
        self.mode = "GO_TRASH"
        self.pub_mb_goal.publish(msg)
        rospy.loginfo("[task_manager] GO_TRASH -> (%.2f, %.2f)",
                      msg.pose.position.x, msg.pose.position.y)

    def set_dump_goal(self):
        g = PoseStamped()
        g.header.stamp = rospy.Time.now()
        g.header.frame_id = self.map_frame
        g.pose.position.x = self.dump_x
        g.pose.position.y = self.dump_y
        g.pose.orientation.w = 1.0

        self.current_goal = g
        self.mode = "GO_DUMP"
        self.pub_mb_goal.publish(g)
        rospy.loginfo("[task_manager] GO_DUMP -> (%.2f, %.2f)", self.dump_x, self.dump_y)

    def arrived(self):
        if self.robot_xy is None or self.current_goal is None:
            return False
        rx, ry = self.robot_xy
        gx = float(self.current_goal.pose.position.x)
        gy = float(self.current_goal.pose.position.y)
        d = math.hypot(gx - rx, gy - ry)
        return d <= self.arrive_radius

    def on_timer(self, _evt):
        if self.mode == "IDLE":
            # if capacity full even in idle -> dump
            if self.capacity >= self.capacity_max:
                self.set_dump_goal()
            return

        if self.arrived():
            if self.mode == "GO_TRASH":
                rospy.loginfo("[task_manager] Arrived TRASH. (simulate pick+drop) capacity++")
                self.capacity += 1

                # TEMP: mark "nearest" as collected (placeholder)
                try:
                    self.srv_mark_nearest(True)
                except Exception as e:
                    rospy.logwarn("[task_manager] mark_nearest failed: %s", str(e))

                # decide next
                if self.capacity >= self.capacity_max:
                    self.set_dump_goal()
                else:
                    self.mode = "IDLE"
                    self.current_goal = None

            elif self.mode == "GO_DUMP":
                rospy.loginfo("[task_manager] Arrived DUMPSTER. (simulate empty) capacity=0")
                self.capacity = 0
                self.mode = "IDLE"
                self.current_goal = None

if __name__ == "__main__":
    rospy.init_node("task_manager", anonymous=False)
    TaskManager()
    rospy.spin()