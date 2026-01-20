#!/usr/bin/env python3
# -*- coding: utf-8 -*-

import math
import json
import rospy
from geometry_msgs.msg import PoseStamped, Point
from visualization_msgs.msg import Marker, MarkerArray
from std_msgs.msg import String, ColorRGBA
from std_srvs.srv import Trigger, TriggerResponse
from std_srvs.srv import SetBool, SetBoolResponse

class TrashMemoryNode:
    def __init__(self):
        # Parameters
        self.map_frame = rospy.get_param("~map_frame", "robot_map")
        self.merge_radius = float(rospy.get_param("~merge_radius", 0.30))  # meters
        self.min_z = float(rospy.get_param("~min_z", -0.5))
        self.max_z = float(rospy.get_param("~max_z",  1.5))

        self.publish_rate = float(rospy.get_param("~publish_rate", 5.0))
        self.marker_ns = rospy.get_param("~marker_ns", "trash")

        # Internal DB
        self._next_id = 1
        self._trash = {}  # id -> dict

        # Subs/Pubs
        self.sub = rospy.Subscriber("/trash_observation", PoseStamped, self.cb_obs, queue_size=10)

        self.pub_markers = rospy.Publisher("/trash_markers", MarkerArray, queue_size=10, latch=True)
        self.pub_list = rospy.Publisher("/trash_list_json", String, queue_size=10, latch=True)

        # Services
        # 1) /trash_memory/clear : clears all
        self.srv_clear = rospy.Service("~clear", Trigger, self.srv_clear_cb)
        # 2) /trash_memory/mark_nearest_collected (SetBool):
        #    data=true  -> mark nearest uncollected as collected
        #    data=false -> uncollect nearest collected (optional “undo”)
        self.srv_mark_nearest = rospy.Service("~mark_nearest", SetBool, self.srv_mark_nearest_cb)

        self.timer = rospy.Timer(rospy.Duration(1.0 / max(self.publish_rate, 0.5)), self.on_timer)

        rospy.loginfo("[trash_memory] started. map_frame=%s merge_radius=%.2f",
                      self.map_frame, self.merge_radius)

    def cb_obs(self, msg: PoseStamped):
        # Basic frame check
        if msg.header.frame_id != self.map_frame:
            rospy.logwarn_throttle(2.0, "[trash_memory] Ignoring obs frame_id=%s (expected %s).",
                                   msg.header.frame_id, self.map_frame)
            return

        x = float(msg.pose.position.x)
        y = float(msg.pose.position.y)
        z = float(msg.pose.position.z)

        # Optional sanity check on z
        if not (self.min_z <= z <= self.max_z):
            rospy.logwarn_throttle(2.0, "[trash_memory] Ignoring obs z=%.3f (range %.2f..%.2f).",
                                   z, self.min_z, self.max_z)
            return

        now = rospy.Time.now().to_sec()

        # Find nearest existing (uncollected OR collected; we still want to merge position)
        best_id = None
        best_d2 = None
        for tid, t in self._trash.items():
            d2 = (t["x"] - x) ** 2 + (t["y"] - y) ** 2
            if best_d2 is None or d2 < best_d2:
                best_d2 = d2
                best_id = tid

        merge_r2 = self.merge_radius * self.merge_radius

        if best_id is not None and best_d2 is not None and best_d2 <= merge_r2:
            # Merge/update existing
            t = self._trash[best_id]
            t["x"] = x
            t["y"] = y
            t["z"] = z
            t["last_seen"] = now
            t["seen_count"] += 1
            t["frame_id"] = msg.header.frame_id
            rospy.loginfo_throttle(1.0, "[trash_memory] Updated trash id=%d @ (%.2f, %.2f)", best_id, x, y)
        else:
            # New entry
            tid = self._next_id
            self._next_id += 1
            self._trash[tid] = {
                "id": tid,
                "x": x,
                "y": y,
                "z": z,
                "frame_id": msg.header.frame_id,
                "status": "uncollected",
                "seen_count": 1,
                "first_seen": now,
                "last_seen": now,
            }
            rospy.loginfo("[trash_memory] Added trash id=%d @ (%.2f, %.2f)", tid, x, y)

    def srv_clear_cb(self, _req):
        n = len(self._trash)
        self._trash.clear()
        self._next_id = 1
        self.publish_once()
        return TriggerResponse(success=True, message=f"Cleared {n} trash entries.")

    def srv_mark_nearest_cb(self, req: SetBool):
        """
        Marks the nearest trash relative to current robot pose is NOT available here,
        because we don't subscribe to robot pose.
        So we mark the nearest to origin (0,0) by default unless you extend it.
        Practical usage: pass a /trash_target pose in your task_manager and call a service with ID.
        For now: 'nearest to (0,0)' utility.
        """
        if not self._trash:
            return SetBoolResponse(success=False, message="Trash list is empty.")

        # Choose nearest by (x,y) to (0,0) as a simple placeholder
        best_id = None
        best_d2 = None
        for tid, t in self._trash.items():
            # filter by state depending on req.data
            if req.data and t["status"] != "uncollected":
                continue
            if (not req.data) and t["status"] != "collected":
                continue

            d2 = t["x"] * t["x"] + t["y"] * t["y"]
            if best_d2 is None or d2 < best_d2:
                best_d2 = d2
                best_id = tid

        if best_id is None:
            return SetBoolResponse(success=False, message="No matching trash for requested status change.")

        self._trash[best_id]["status"] = "collected" if req.data else "uncollected"
        self.publish_once()
        return SetBoolResponse(success=True, message=f"Trash id={best_id} status set to {self._trash[best_id]['status']}.")

    def on_timer(self, _evt):
        self.publish_once()

    def publish_once(self):
        # JSON list
        items = []
        for tid in sorted(self._trash.keys()):
            items.append(self._trash[tid])

        self.pub_list.publish(String(data=json.dumps(items)))

        # Markers
        ma = MarkerArray()

        # 1) Points marker (all trash points)
        pts = Marker()
        pts.header.frame_id = self.map_frame
        pts.header.stamp = rospy.Time.now()
        pts.ns = self.marker_ns
        pts.id = 0
        pts.type = Marker.SPHERE_LIST
        pts.action = Marker.ADD
        pts.pose.orientation.w = 1.0
        pts.scale.x = 0.15
        pts.scale.y = 0.15
        pts.scale.z = 0.15

        pts.points = []
        pts.colors = []

        # 2) Text markers per trash
        text_id = 1000

        for tid in sorted(self._trash.keys()):
            t = self._trash[tid]
            p = Point(x=t["x"], y=t["y"], z=max(0.05, float(t.get("z", 0.0))))
            pts.points.append(p)

            if t["status"] == "collected":
                pts.colors.append(ColorRGBA(0.2, 0.8, 0.2, 1.0))  # green
            else:
                pts.colors.append(ColorRGBA(0.9, 0.3, 0.2, 1.0))  # red

            txt = Marker()
            txt.header.frame_id = self.map_frame
            txt.header.stamp = rospy.Time.now()
            txt.ns = self.marker_ns
            txt.id = text_id
            text_id += 1
            txt.type = Marker.TEXT_VIEW_FACING
            txt.action = Marker.ADD
            txt.pose.position.x = t["x"]
            txt.pose.position.y = t["y"]
            txt.pose.position.z = 0.35
            txt.pose.orientation.w = 1.0
            txt.scale.z = 0.22
            txt.color = ColorRGBA(1.0, 1.0, 1.0, 1.0)
            txt.text = f"id:{tid} {t['status']} seen:{t['seen_count']}"
            ma.markers.append(txt)

        ma.markers.append(pts)

        # Also delete old markers if list shrank:
        # (simple approach: publish DELETEALL once per publish)
        delete_all = Marker()
        delete_all.action = Marker.DELETEALL
        ma.markers.insert(0, delete_all)

        self.pub_markers.publish(ma)

if __name__ == "__main__":
    rospy.init_node("trash_memory", anonymous=False)
    TrashMemoryNode()
    rospy.spin()