#!/usr/bin/env python3
import rospy
from geometry_msgs.msg import Twist
from flask import Flask, request, jsonify, render_template
from flask_cors import CORS
import threading

app = Flask(__name__, template_folder='templates') # Points to backend/templates
CORS(app)

rospy.init_node('web_controller', anonymous=True)
cmd_vel_topic = '/robot/robotnik_base_control/cmd_vel'
pub = rospy.Publisher(cmd_vel_topic, Twist, queue_size=10)
current_twist = Twist()

def publish_loop():
    rate = rospy.Rate(10)
    try:
        while not rospy.is_shutdown():
            pub.publish(current_twist)
            rate.sleep()
    except rospy.exceptions.ROSInterruptException:
        pass  # Clean shutdown

threading.Thread(target=publish_loop, daemon=True).start()

@app.route('/')
def home():
    return render_template('index.html')

@app.route('/move', methods=['POST'])
def move():
    global current_twist
    data = request.json
    current_twist.linear.x = float(data.get('x', 0))
    current_twist.angular.z = float(data.get('z', 0))
    return jsonify({"status": "success"})

if __name__ == '__main__':
    try:
        print("Starting web controller on http://0.0.0.0:5000")
        print("Press Ctrl+C to stop")
        app.run(host='0.0.0.0', port=5000)
    except KeyboardInterrupt:
        print("\nShutting down web controller...")
        rospy.signal_shutdown("User requested shutdown")
    finally:
        print("Web controller stopped")