#!/usr/bin/env python3
import rclpy
from rclpy.node import Node
from std_msgs.msg import String
from rclpy.qos import QoSProfile, ReliabilityPolicy, HistoryPolicy, DurabilityPolicy

class LidarController(Node):
    def __init__(self):
        super().__init__('lidar_controller')
        # Initialize LiDAR status flags
        self.lidar1_ready = False
        self.lidar2_ready = False
        qos = QoSProfile(
            reliability=ReliabilityPolicy.RELIABLE,
            history=HistoryPolicy.KEEP_LAST,
            depth=10,
            durability=DurabilityPolicy.TRANSIENT_LOCAL
        )
        self.control_pub = self.create_publisher(
            String,
            '/lidar_control',
            qos)
        self.create_subscription(
            String,
            '/lidar_status_os_122211001778',
            self.status_callback1,
            qos)
        self.create_subscription(
            String,
            '/lidar_status_os_122211001621',
            self.status_callback2,
            qos)
    def status_callback1(self, msg):
        self.get_logger().info(f"Lidar 1: {msg.data}")
        if "ready" in msg.data.lower():
            self.lidar1_ready = True
        if "captured" in msg.data.lower():
            self.get_logger().info(f"Lidar 1 completed recording: {msg.data}")

    def status_callback2(self, msg):
        self.get_logger().info(f"Lidar 2: {msg.data}")
        if "ready" in msg.data.lower():
            self.lidar2_ready = True
        if "captured" in msg.data.lower():
            self.get_logger().info(f"Lidar 2 completed recording: {msg.data}")

    def start_recording(self):
        self.get_logger().info("Starting recording on both LiDARs...")
        msg = String()
        msg.data = "start"
        self.control_pub.publish(msg)
        self.get_logger().info(f"LiDAR 1 status: {'Ready' if self.lidar1_ready else 'Not ready'}")
        self.get_logger().info(f"LiDAR 2 status: {'Ready' if self.lidar2_ready else 'Not ready'}")
        return True

    def stop_recording(self):
        self.get_logger().info("Stopping recording on both LiDARs...")
        msg = String()
        msg.data = "stop"
        self.control_pub.publish(msg)
        self.get_logger().info(f"LiDAR 1 status: {'Ready' if self.lidar1_ready else 'Not ready'}")
        self.get_logger().info(f"LiDAR 2 status: {'Ready' if self.lidar2_ready else 'Not ready'}")

    def interactive_control(self):
        print("\nLiDAR Control Menu:")
        print("1: Start Recording")
        print("2: Stop Recording")
        print("q: Quit")
        while rclpy.ok():
            # Process any pending callbacks
            rclpy.spin_once(self, timeout_sec=0.1)
            command = input("\nEnter command (1/2/q): ")
            if command == '1':
                self.start_recording()
            elif command == '2':
                self.stop_recording()
            elif command.lower() == 'q':
                break
            else:
                print("Invalid command!")

def main(args=None):
    rclpy.init(args=args)
    try:
        controller = LidarController()
        controller.interactive_control()
    except KeyboardInterrupt:
        pass
    finally:
        # Explicitly destroy the node
        controller.destroy_node()
        rclpy.shutdown()

if __name__ == "__main__":
    main()