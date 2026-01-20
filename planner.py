#!/usr/bin/env python3
# -*- coding: utf-8 -*-

import json
import math
import rospy
from std_msgs.msg import String
from geometry_msgs.msg import PoseStamped, PoseWithCovarianceStamped

class NearestTrashPlanner:
    def __init__(self):
        self.map_frame = rospy.get_param("~map_frame", "robot_map")
        self.goal_rate = float(rospy.get_param("~publish_rate", 2.0))

        self.trash = []   # list of dicts
        self.robot_xy = None  # (x,y)

        self.sub_trash = rospy.Subscriber("/trash_list_json", String, self.cb_trash, queue_size=10)
        self.sub_pose  = rospy.Subscriber("/robot/amcl_pose", PoseWithCovarianceStamped, self.cb_pose, queue_size=10)

        self.pub_goal = rospy.Publisher("/next_trash_goal", PoseStamped, queue_size=10, latch=True)

        self.timer = rospy.Timer(rospy.Duration(1.0 / max(self.goal_rate, 0.5)), self.on_timer)

        rospy.loginfo("[planner] started. map_frame=%s", self.map_frame)

    def cb_trash(self, msg: String):
        try:
            self.trash = json.loads(msg.data)
        except Exception as e:
            rospy.logwarn_throttle(2.0, "[planner] JSON parse failed: %s", str(e))
            self.trash = []

    def cb_pose(self, msg: PoseWithCovarianceStamped):
        # AMCL pose is in map frame (should be robot_map)
        self.robot_xy = (float(msg.pose.pose.position.x), float(msg.pose.pose.position.y))

    def on_timer(self, _evt):
        if self.robot_xy is None or not self.trash:
            return

        rx, ry = self.robot_xy

        best = None
        best_d2 = None

        for t in self.trash:
            if t.get("status") != "uncollected":
                continue
            if t.get("frame_id") != self.map_frame:
                # ignore mismatched entries
                continue
            dx = float(t["x"]) - rx
            dy = float(t["y"]) - ry
            d2 = dx*dx + dy*dy
            if best_d2 is None or d2 < best_d2:
                best_d2 = d2
                best = t

        if best is None:
            return

        goal = PoseStamped()
        goal.header.stamp = rospy.Time.now()
        goal.header.frame_id = self.map_frame
        goal.pose.position.x = float(best["x"])
        goal.pose.position.y = float(best["y"])
        goal.pose.position.z = 0.0
        goal.pose.orientation.w = 1.0  # yaw 0 (move_base usually ignores orientation for simple goals)

        self.pub_goal.publish(goal)
        rospy.loginfo_throttle(1.0, "[planner] next goal -> trash id=%s at (%.2f, %.2f), dist=%.2f",
                               str(best.get("id")), goal.pose.position.x, goal.pose.position.y,
                               math.sqrt(best_d2) if best_d2 is not None else -1.0)

if __name__ == "__main__":
    rospy.init_node("nearest_trash_planner", anonymous=False)
    NearestTrashPlanner()
    rospy.spin()