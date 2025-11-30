import rclpy
from rclpy.node import Node
from sensor_msgs.msg import Image
from mot_msgs.msg import TrackArray
from cv_bridge import CvBridge
import cv2

from message_filters import Subscriber, ApproximateTimeSynchronizer

class TrackOverlayNode(Node):
    def __init__(self):
        super().__init__("track_overlay")
        self.get_logger().info("Track Overlay Node node Started")
        self.bridge = CvBridge()

############################ In Personal System ############################
        self.last_tracks = None
        self.last_tracks_stamp = None

        self.sub_img = self.create_subscription(
            Image, "/camera/camera/color/image_raw", self.image_callback, 10
        )
        self.sub_tracks = self.create_subscription(
            TrackArray, "/tracks", self.tracks_callback, 10
        )

    def tracks_callback(self, msg: TrackArray):
        self.last_tracks = msg.tracks
        self.last_tracks_stamp = self.get_clock().now()

    def image_callback(self, msg: Image):
        # Always convert the latest camera image
        img = self.bridge.imgmsg_to_cv2(msg, desired_encoding="bgr8")

        # If we never received tracks yet => just show raw image
        if self.last_tracks is None or self.last_tracks_stamp is None:
            cv2.imshow("obstacles_overlay(tracking_map_frame)", img)
            cv2.waitKey(1)
            return

        # Check how old the last /tracks message is
        age = (self.get_clock().now() - self.last_tracks_stamp).nanoseconds * 1e-9

        # If tracks are too old => show raw image, no boxes
        if age > 0.5:
            cv2.imshow("obstacles_overlay(tracking_map_frame)", img)
            cv2.waitKey(1)
            return

        # From here on we actually draw tracks
        font       = cv2.FONT_HERSHEY_SIMPLEX
        font_scale = 0.5
        thickness  = 1
        color_box  = (0, 255, 0)     # green
        color_text = (0, 255, 255)   # yellow

        for tr in self.last_tracks:
            cls_name = tr.obs_classification
            bbox = tr.obs_bbox

            # Skip invalid / cleared bboxes
            if bbox.size_x <= 0.0 or bbox.size_y <= 0.0:
                continue

            cx = bbox.center.position.x
            cy = bbox.center.position.y
            w  = bbox.size_x
            h  = bbox.size_y

            x0 = int(cx - w / 2.0)
            y0 = int(cy - h / 2.0)
            x1 = int(cx + w / 2.0)
            y1 = int(cy + h / 2.0)

            # Draw bbox
            cv2.rectangle(img, (x0, y0), (x1, y1), color_box, 2)

            # Text lines
            line_outside = f"ID:{tr.track_id} {tr.obs_state}"   # above bbox
            line_inside  = cls_name                             # inside bbox (top-left)

            (size_out, _) = cv2.getTextSize(line_outside, font, font_scale, thickness)
            (size_in,  _) = cv2.getTextSize(line_inside,  font, font_scale, thickness)

            h_out = size_out[1]
            h_in  = size_in[1]
            margin = 4
            gap    = 2

            # line inside the box (class name)
            text_in_x = x0 + margin
            text_in_y = y0 + margin + h_in
            # Clamp to stay inside bbox
            if text_in_y > y1 - margin:
                text_in_y = max(y0 + margin + h_in, y1 - margin)

            # line above the box (ID + state)
            # baseline just above y0, but not off the image
            text_out_x = x0 + margin
            # y0 - gap is the bottom of text_out; baseline = y0 - gap
            text_out_y = y0 - gap
            # If that goes above the image, push it down just above the box
            min_baseline = h_out + margin
            if text_out_y < min_baseline:
                text_out_y = min_baseline

            # Draw texts
            cv2.putText(img, line_inside, (text_in_x, text_in_y),
                        font, font_scale, color_text, thickness, cv2.LINE_AA)
            cv2.putText(img, line_outside, (text_out_x, text_out_y),
                        font, font_scale, color_text, thickness, cv2.LINE_AA)

        # Always update window
        cv2.imshow("obstacles_overlay(tracking_map_frame)", img)
        cv2.waitKey(1)

############################ In Modelcity System ############################

    #     # MessageFilters Subscribers for time synchronization
    #     self.sub_img = Subscriber(self, Image, "/camera/camera/color/image_raw")
    #     self.sub_tracks = Subscriber(self, TrackArray, "/tracks")

    #     # ApproximateTimeSynchronizer:
    #     # - queue_size: how many messages to keep in the buffer
    #     # - slop: max allowed time difference (seconds) between messages to sync
    #     self.ts = ApproximateTimeSynchronizer(
    #         [self.sub_img, self.sub_tracks],
    #         queue_size=10,
    #         slop=0.35,  # 350 ms tolerance
    #         allow_headerless=False
    #     )
    #     self.ts.registerCallback(self.synced_callback)

    # def synced_callback(self, img_msg: Image, tracks_msg: TrackArray):
    #     """
    #     Callback called with time-synchronized Image and TrackArray.
    #     """
    #     img = self.bridge.imgmsg_to_cv2(img_msg, desired_encoding="bgr8")
    #     tracks = tracks_msg.tracks

    #     # If there are no tracks, just show the raw image
    #     if not tracks:
    #         cv2.imshow("tracks_overlay", img)
    #         cv2.waitKey(1)
    #         return

    #     font       = cv2.FONT_HERSHEY_SIMPLEX
    #     font_scale = 0.5
    #     thickness  = 1
    #     color_box  = (0, 255, 0)     # green
    #     color_text = (0, 255, 255)   # yellow

    #     for tr in tracks:
    #         cls_name = tr.obs_classification
    #         bbox = tr.obs_bbox

    #         # Skip invalid / cleared bboxes
    #         if bbox.size_x <= 0.0 or bbox.size_y <= 0.0:
    #             continue

    #         cx = bbox.center.position.x
    #         cy = bbox.center.position.y
    #         w  = bbox.size_x
    #         h  = bbox.size_y

    #         x0 = int(cx - w / 2.0)
    #         y0 = int(cy - h / 2.0)
    #         x1 = int(cx + w / 2.0)
    #         y1 = int(cy + h / 2.0)

    #         # Draw bbox
    #         cv2.rectangle(img, (x0, y0), (x1, y1), color_box, 2)

    #         # Text lines
    #         line_outside = f"ID:{tr.track_id} {tr.obs_state}"   # above bbox
    #         line_inside  = cls_name                             # inside bbox

    #         (size_out, _) = cv2.getTextSize(line_outside, font, font_scale, thickness)
    #         (size_in,  _) = cv2.getTextSize(line_inside,  font, font_scale, thickness)

    #         h_out = size_out[1]
    #         h_in  = size_in[1]
    #         margin = 4
    #         gap    = 2

    #         #  line inside the box (class name) 
    #         text_in_x = x0 + margin
    #         text_in_y = y0 + margin + h_in
    #         if text_in_y > y1 - margin:
    #             text_in_y = max(y0 + margin + h_in, y1 - margin)

    #         #  line above the box (ID + state) 
    #         text_out_x = x0 + margin
    #         text_out_y = y0 - gap
    #         min_baseline = h_out + margin
    #         if text_out_y < min_baseline:
    #             text_out_y = min_baseline

    #         cv2.putText(img, line_inside, (text_in_x, text_in_y),
    #                     font, font_scale, color_text, thickness, cv2.LINE_AA)
    #         cv2.putText(img, line_outside, (text_out_x, text_out_y),
    #                     font, font_scale, color_text, thickness, cv2.LINE_AA)

    #     cv2.imshow("tracks_overlay", img)
    #     cv2.waitKey(1)

def main(args=None):
    """
    Entry point for the TrackOverlayNode node.
    Initializes ROS 2, creates the node, and spins.
    """
    rclpy.init(args=args)
    node = TrackOverlayNode()
    rclpy.spin(node)
    node.destroy_node()
    rclpy.shutdown()

if __name__ == "__main__":
    main()