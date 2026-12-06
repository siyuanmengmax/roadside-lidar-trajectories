#!/usr/bin/env python3
import rclpy
from rclpy.node import Node
from std_msgs.msg import String
from rclpy.qos import QoSProfile, ReliabilityPolicy, HistoryPolicy, DurabilityPolicy
import time
from contextlib import closing
from datetime import datetime
from ouster.sdk import client, pcap
from ouster.sdk._bindings.client import LidarMode, UDPProfileLidar, TimestampMode
from more_itertools import time_limited
import os

class LidarRecorder(Node):
    def __init__(self, hostname, folder_path):
        # ROS node initialization
        node_name = f'lidar_recorder_{hostname.split(".")[0].replace("-", "_")}'
        super().__init__(node_name)
        self.hostname = hostname
        self.folder_path = folder_path
        self.recording = False
        self.n_seconds = 1800
        # Configure Ouster
        self.config = client.SensorConfig()
        self.config.udp_port_lidar = 7502
        self.config.udp_port_imu = 7503
        self.config.azimuth_window = (0, 360000)
        self.config.signal_multiplier = 1
        self.config.udp_profile_lidar = UDPProfileLidar.PROFILE_LIDAR_RNG15_RFL8_NIR8
        self.config.lidar_mode = LidarMode.MODE_1024x20
        # Set the timestamp mode to PTP 1588
        self.config.timestamp_mode = TimestampMode.TIME_FROM_PTP_1588
        # Set the phase lock mode
        self.config.phase_lock_enable = True
        # If this is the second LiDAR, set the phase lock offset to 270000 (270 degrees)
        # If this is the first LiDAR, set it to 90000 (90 degrees)
        self.config.phase_lock_offset = 90000  # Unit: millidegrees
        qos = QoSProfile(
            reliability=ReliabilityPolicy.RELIABLE,
            history=HistoryPolicy.KEEP_LAST,
            depth=10,
            durability=DurabilityPolicy.TRANSIENT_LOCAL
        )
        self.subscription = self.create_subscription(
            String,
            '/lidar_control',
            self.control_callback,
            qos)
        self.status_pub = self.create_publisher(
            String,
            f'/lidar_status_{hostname.split(".")[0].replace("-", "_")}',
            qos)
        self.get_logger().info(f'LiDAR recorder initialized for {hostname}')
        status_msg = String()
        status_msg.data = "LiDAR ready for recording"
        self.status_pub.publish(status_msg)
        if not self.test_lidar_connection():
            self.get_logger().error("Unable to connect to LiDAR, please check the device connection")

    def control_callback(self, msg):
        self.get_logger().info(f"Received command: {msg.data}")
        if msg.data == "start":
            self.recording = True
            self.get_logger().info('Started recording, setting recording flag to True')
        elif msg.data == "stop":
            self.recording = False
            self.get_logger().info('Stopped recording, setting recording flag to False')

    def record_pcap(self):
        with closing(client.SensorPacketSource([(self.hostname, self.config)],
                                               buf_size=640).single_source(0)) as source:
            time_part = datetime.now().strftime("%Y%m%d_%H%M%S%f")
            meta = source.metadata
            fname_base = f"{meta.prod_line}_{meta.sn}_{meta.config.lidar_mode}_{time_part}"
            status_msg = String()
            status_msg.data = f"Started recording: {fname_base}.pcap"
            self.status_pub.publish(status_msg)
            self.get_logger().info(status_msg.data)
            source_it = time_limited(self.n_seconds, source)
            pcap_path = os.path.join(self.folder_path, fname_base + ".pcap")
            n_packets = pcap.record(self.check_recording_source(source_it), pcap_path)
            status_msg.data = f"Captured {n_packets} packets"
            self.status_pub.publish(status_msg)
            self.get_logger().info(status_msg.data)

    def check_recording_source(self, source_it):
        for packet in source_it:
            if not self.recording:
                self.get_logger().info("Recording stopped by command")
                break
            yield packet  # This is the key line that was missing
            rclpy.spin_once(self, timeout_sec=0.001)

    def record_json(self):
        with closing(client.SensorPacketSource([(self.hostname, self.config)],
                                               buf_size=640).single_source(0)) as source:
            time_part = datetime.now().strftime("%Y%m%d_%H%M%S%f")
            meta = source.metadata
            fname_base = f"{meta.prod_line}_{meta.sn}_{meta.config.lidar_mode}_{time_part}"

            status_msg = String()
            status_msg.data = f"Saving metadata: {fname_base}.json"
            self.status_pub.publish(status_msg)
            self.get_logger().info(status_msg.data)
            json_path = os.path.join(self.folder_path, fname_base + ".json")

            with open(json_path, 'w') as f:
                f.write(source.metadata.to_json_string())

    def run(self):
        self.get_logger().info(f"Initial recording state: {self.recording}")
        self.get_logger().info("Starting test recording...")
        try:
            original_seconds = self.n_seconds
            self.n_seconds = 10
            self.record_json()
            self.record_pcap()
            self.n_seconds = original_seconds
            self.get_logger().info("Test recording completed successfully")
        except Exception as e:
            self.get_logger().error(f"Test recording failed: {str(e)}")
        while rclpy.ok():
            rclpy.spin_once(self, timeout_sec=0.1)
            # self.get_logger().info(f"Run loop: recording={self.recording}, rclpy.ok()={rclpy.ok()}")
            if self.recording:
                self.get_logger().info("Recording flag is True, attempting to record...")
                try:
                    self.record_json()
                    self.record_pcap()
                except Exception as e:
                    status_msg = String()
                    status_msg.data = f"Error: {str(e)}"
                    self.status_pub.publish(status_msg)
                    self.get_logger().error(status_msg.data)
                    self.recording = False
            time.sleep(0.001)

    def test_lidar_connection(self):
        try:
            with closing(client.SensorPacketSource([(self.hostname, self.config)],
                                                   buf_size=640).single_source(0)) as source:
                self.get_logger().info(f"Successfully connected to LiDAR at {self.hostname}")
                # 记录PTP和相位锁定状态
                self.get_logger().info(f"Timestamp mode: {self.config.timestamp_mode}")
                self.get_logger().info(f"Phase lock enabled: {self.config.phase_lock_enable}")
                self.get_logger().info(f"Phase lock offset: {self.config.phase_lock_offset} millidegrees")
                return True
        except Exception as e:
            self.get_logger().error(f"Failed to connect to LiDAR: {str(e)}")
            return False


def main(args=None):
    rclpy.init(args=args)
    # Set the hostname and folder path
    # hostname = "os-122211001778.local"
    hostname = "os-122211001621.local"
    # 录制输出目录：环境变量 PCAP_OUTPUT_DIR，默认当前目录下的 pcap/
    folder_path = os.environ.get('PCAP_OUTPUT_DIR', 'pcap')
    os.makedirs(folder_path, exist_ok=True)
    try:
        recorder = LidarRecorder(hostname, folder_path)
        recorder.run()
    except KeyboardInterrupt:
        pass
    finally:
        # Explicitly destroy the node
        recorder.destroy_node()
        rclpy.shutdown()


if __name__ == "__main__":
    main()