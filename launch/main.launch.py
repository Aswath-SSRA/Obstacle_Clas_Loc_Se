from launch import LaunchDescription
from launch_ros.actions import Node
from launch.substitutions import PathJoinSubstitution
from launch_ros.substitutions import FindPackageShare


def generate_launch_description():
    ld = LaunchDescription()

    rviz_cfg = PathJoinSubstitution([
        FindPackageShare('clas_loc_se'), 'resource', 'rviz_view.rviz'
    ])

    obst_main_node = Node(
        package='clas_loc_se',
        executable='obst_main',   # must match setup.py console_scripts
        name='obst_main',
        output='screen',
    )

    tf_static_camera_link = Node(
        package='tf2_ros',
        executable='static_transform_publisher',
        # Use quaternion form: x y z qx qy qz qw frame_id child_frame_id
        arguments=['0', '0', '0', '0', '0', '0', '1', '7/camera_link', 'camera_link'],
        name='tf_static_cam_to_car_cam',
        output='screen',
    )

    tf_static_lidar_link = Node(
        package='tf2_ros',
        executable='static_transform_publisher',
        # Use quaternion form: x y z qx qy qz qw frame_id child_frame_id
        arguments=['0', '0', '0', '0', '0', '0', '1', '7/laser_frame', 'laser_frame'],
        name='tf_static_laser_to_car_laser',
        output='screen',
    )

    tf_base_to_lidar = Node(
        package='tf2_ros',
        executable='static_transform_publisher',
        # x y z qx qy qz qw parent child
        arguments=[
            '0.3975','0.0','0.1626',   # translation
            '0','0','-0.5','0.8660254037844385',  # quaternion (yaw -60°)
            '7/base_link','7/laser_frame'
        ],
        name='tf_static_base_to_lidar',
        output='screen',
    )

    rviz2_file = Node(
        package='rviz2',
        executable='rviz2',
        name='rviz2',
        arguments=['-d', rviz_cfg],
        output='screen',
    )

    ld.add_action(obst_main_node)
    ld.add_action(tf_static_camera_link)
    ld.add_action(tf_static_lidar_link)
    ld.add_action(tf_base_to_lidar)
    ld.add_action(rviz2_file)
    return ld