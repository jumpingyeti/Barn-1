#!/usr/bin/env python3
"""
aruco_node.py

Detects ArUco markers (4X4_1000, 0.4 m) in the Jackal's camera image,
estimates the marker pose relative to the camera, and combines that with
the marker's known true position in the world to publish the robot's
estimated pose as a nav_msgs/Odometry message.
"""

import numpy as np
import cv2
import rclpy
from rclpy.node import Node

from sensor_msgs.msg import Image, CameraInfo
from nav_msgs.msg import Odometry
from cv_bridge import CvBridge

from tf_transformations import quaternion_from_matrix, quaternion_matrix


# ---------------------------------------------------------------------------
# Known true marker poses in the world/map frame, taken from 037_aruco_base.sdf.
# Each marker is a vertical wall-mounted plane. "yaw" here is the direction
# the marker FACES (its outward normal projected onto the XY plane), derived
# from each model's <pose> + <normal>: the pose rotation in this world is
# always about an axis parallel to the normal, so it only spins the printed
# texture and does not change the facing direction -- the facing direction
# is simply the <normal> vector itself.
#   marker 3: pose (1.39, -3.75, 0.3), normal (-1, 0, 0)  -> faces -X (yaw=pi)
#   marker 4: pose (-1.40, -0.81, 0.3), normal (0, -1, 0) -> faces -Y (yaw=-pi/2)
#   marker 5: pose (-1.40, 0.81, 0.3),  normal (0, 1, 0)  -> faces +Y (yaw=+pi/2)
# ---------------------------------------------------------------------------
MARKER_WORLD_POSES = {
    # marker_id: (x, y, z, facing_yaw_rad)
    3: (1.39, -3.75, 0.3, np.pi),
    4: (-1.40, -0.81, 0.3, -np.pi / 2),
    5: (-1.40, 0.81, 0.3, np.pi / 2),
}

MARKER_SIZE = 0.4  # meters, per exercise spec
ARUCO_DICT = cv2.aruco.DICT_4X4_1000

# Fixed rotation from ROS camera-link convention (x-forward, z-up) to the
# OpenCV/optical convention (z-forward, x-right, y-down) that
# cv2.aruco.estimatePoseSingleMarkers assumes. Needed because this URDF has
# no separate camera_link_optical frame.
R_LINK_TO_OPTICAL = np.array([
    [0, -1, 0],
    [0, 0, -1],
    [1, 0, 0],
], dtype=float)


def yaw_to_matrix(x, y, z, yaw):
    """Build a 4x4 homogeneous transform for a pose with only yaw rotation
    (used for T_base_camera, a horizontal-mount offset)."""
    c, s = np.cos(yaw), np.sin(yaw)
    T = np.eye(4)
    T[0, 0], T[0, 1] = c, -s
    T[1, 0], T[1, 1] = s, c
    T[0, 3], T[1, 3], T[2, 3] = x, y, z
    return T


def marker_pose_matrix(x, y, z, facing_yaw):
    """Build a 4x4 world-frame transform for a vertical wall-mounted ArUco
    marker, given its position and the horizontal direction it faces.

    Assumes the standard ArUco marker frame (Z out of the marker face,
    X right, Y down as printed) and that the marker is mounted with its
    printed "up" aligned with world-up -- true for all markers in this world
    since the SDF's plane-normal rotation only spins about the normal axis.
    """
    z_axis = np.array([np.cos(facing_yaw), np.sin(facing_yaw), 0.0])
    y_axis = np.array([0.0, 0.0, 1.0])            # marker "down" = world down
    x_axis = np.cross(y_axis, z_axis)              # right-handed: X = Y x Z

    T = np.eye(4)
    T[:3, 0] = x_axis
    T[:3, 1] = y_axis
    T[:3, 2] = z_axis
    T[:3, 3] = [x, y, z]
    return T


def rvec_tvec_to_matrix(rvec, tvec):
    """Convert OpenCV rvec/tvec (marker pose in camera/optical frame) to a 4x4 matrix."""
    R, _ = cv2.Rodrigues(rvec)
    T = np.eye(4)
    T[:3, :3] = R
    T[:3, 3] = tvec.flatten()
    return T


class ArucoNode(Node):
    def __init__(self):
        super().__init__('aruco_node')

        self.declare_parameter('image_topic', '/camera/image_raw')
        self.declare_parameter('camera_info_topic', '/camera/camera_info')
        self.declare_parameter('marker_size', MARKER_SIZE)

        image_topic = self.get_parameter('image_topic').value
        camera_info_topic = self.get_parameter('camera_info_topic').value
        self.marker_size = self.get_parameter('marker_size').value

        self.bridge = CvBridge()
        self.camera_matrix = None
        self.dist_coeffs = None

        self.aruco_dictionary = cv2.aruco.getPredefinedDictionary(ARUCO_DICT)

        # OpenCV >= 4.7 uses the ArucoDetector class; older builds use the
        # legacy module-level functions with DetectorParameters_create().
        # Support both so this doesn't break across environments.
        if hasattr(cv2.aruco, 'ArucoDetector'):
            self._use_new_api = True
            self.aruco_params = cv2.aruco.DetectorParameters()
            self.detector = cv2.aruco.ArucoDetector(self.aruco_dictionary, self.aruco_params)
        else:
            self._use_new_api = False
            self.aruco_params = cv2.aruco.DetectorParameters_create()
            self.get_logger().info('Using legacy cv2.aruco API (OpenCV < 4.7).')

        # Fixed transform from base_link to camera_link, taken from the URDF
        # (camera_joint origin xyz="0.15 0 0.2" rpy="0 0 0").
        # Update these if the xacro values change.
        self.T_base_camera = yaw_to_matrix(0.15, 0.0, 0.2, 0.0)

        self.odom_pub = self.create_publisher(Odometry, 'aruco_odom', 10)
        self.create_subscription(CameraInfo, camera_info_topic, self.camera_info_cb, 10)
        self.create_subscription(Image, image_topic, self.image_cb, 10)

        self.get_logger().info('aruco_node started, waiting for camera info')

    def camera_info_cb(self, msg: CameraInfo):
        if self.camera_matrix is None:
            self.camera_matrix = np.array(msg.k, dtype=float).reshape(3, 3)
            self.dist_coeffs = np.array(msg.d, dtype=float)
            self.get_logger().info('Camera intrinsics received.')

    def image_cb(self, msg: Image):
        if self.camera_matrix is None:
            return  # no intrinsics yet

        frame = self.bridge.imgmsg_to_cv2(msg, desired_encoding='bgr8')

        if self._use_new_api:
            corners, ids, _ = self.detector.detectMarkers(frame)
        else:
            corners, ids, _ = cv2.aruco.detectMarkers(
                frame, self.aruco_dictionary, parameters=self.aruco_params
            )

        if ids is None:
            return

        rvecs, tvecs, _ = cv2.aruco.estimatePoseSingleMarkers(
            corners, self.marker_size, self.camera_matrix, self.dist_coeffs
        )

        for i, marker_id in enumerate(ids.flatten()):
            if marker_id not in MARKER_WORLD_POSES:
                self.get_logger().warn(f"Detected unmapped marker ID: {marker_id}", throttle_duration_sec=2.0)
                continue

            # Extract translation vector to calculate distance from camera
            tvec = tvecs[i].flatten()
            distance = np.linalg.norm(tvec)
            self.get_logger().info(
                f"Detected Marker ID {marker_id} | "
                f"Distance: {distance:.2f} m | "
                f"tvec (x,y,z): [{tvec[0]:.2f}, {tvec[1]:.2f}, {tvec[2]:.2f}]",
                throttle_duration_sec=1.0
            )

            # Marker pose in the OpenCV/optical camera frame.
            T_optical_marker = rvec_tvec_to_matrix(rvecs[i], tvecs[i])

            # Rotate into the camera_link (ROS) convention.
            T_camera_optical = np.eye(4)
            T_camera_optical[:3, :3] = R_LINK_TO_OPTICAL.T
            T_camera_marker = T_camera_optical @ T_optical_marker

            # Known marker pose in world frame (vertical wall-mounted marker).
            wx, wy, wz, wyaw = MARKER_WORLD_POSES[marker_id]
            T_world_marker = marker_pose_matrix(wx, wy, wz, wyaw)

            # T_world_camera = T_world_marker * inv(T_marker_camera)
            T_marker_camera = np.linalg.inv(T_camera_marker)
            T_world_camera = T_world_marker @ T_marker_camera

            T_world_base = T_world_camera @ np.linalg.inv(self.T_base_camera)

            est_x = T_world_base[0, 3]
            est_y = T_world_base[1, 3]
            self.get_logger().info(
                f"Estimated Robot Pose from Marker {marker_id} -> X: {est_x:.2f} m, Y: {est_y:.2f} m",
                throttle_duration_sec=1.0
            )

            self.publish_odom(T_world_base, msg.header.stamp)
            break  # one marker per frame is enough; remove to fuse multiple

    def publish_odom(self, T_world_base, stamp):
        odom = Odometry()
        odom.header.stamp = stamp
        odom.header.frame_id = 'map'
        odom.child_frame_id = 'base_link'

        odom.pose.pose.position.x = T_world_base[0, 3]
        odom.pose.pose.position.y = T_world_base[1, 3]
        odom.pose.pose.position.z = T_world_base[2, 3]

        q = quaternion_from_matrix(T_world_base)
        odom.pose.pose.orientation.x = q[0]
        odom.pose.pose.orientation.y = q[1]
        odom.pose.pose.orientation.z = q[2]
        odom.pose.pose.orientation.w = q[3]

        # Rough covariance; tune based on observed marker-detection noise.
        odom.pose.covariance[0] = 0.05
        odom.pose.covariance[7] = 0.05
        odom.pose.covariance[35] = 0.1

        self.odom_pub.publish(odom)


def main(args=None):
    rclpy.init(args=args)
    node = ArucoNode()
    try:
        rclpy.spin(node)
    finally:
        node.destroy_node()
        rclpy.shutdown()


if __name__ == '__main__':
    main()
