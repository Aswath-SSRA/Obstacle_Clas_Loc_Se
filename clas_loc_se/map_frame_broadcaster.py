#!/usr/bin/env python3
import rclpy
from rclpy.node import Node
from geometry_msgs.msg import TransformStamped
from tf2_ros import TransformBroadcaster
from builtin_interfaces.msg import Time

class MapFrameBroadcaster(Node):
    def __init__(self):
        super().__init__('map_identity_broadcaster')
        self.br = TransformBroadcaster(self)
        self.parent = 'map'
        self.child  = '7/base_link'
        # timer at 20 Hz to keep TF fresh
        self.timer = self.create_timer(0.05, self.publish_identity)

    def publish_identity(self):
        t = TransformStamped()
        now = self.get_clock().now().to_msg()  # type: Time
        t.header.stamp = now
        t.header.frame_id = self.parent
        t.child_frame_id = self.child
        t.transform.translation.x = 0.0
        t.transform.translation.y = 0.0
        t.transform.translation.z = 0.0
        t.transform.rotation.x = 0.0
        t.transform.rotation.y = 0.0
        t.transform.rotation.z = 0.0
        t.transform.rotation.w = 1.0
        self.br.sendTransform(t)

def main(args=None):
    rclpy.init(args=args)
    node = MapFrameBroadcaster()
    rclpy.spin(node)
    node.destroy_node()
    rclpy.shutdown()

if __name__ == '__main__':
    main()
