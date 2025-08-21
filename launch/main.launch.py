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

    # Dummy 'map' frame if /pose_modelcars does not work
    map_frame = Node(
        package='clas_loc_se',
        executable='map_frame_broadcaster',
        name='map_frame_broadcaster',
        output='screen',
    )

    tf_static_link = Node(
        package='tf2_ros',
        executable='static_transform_publisher',
        # Use quaternion form: x y z qx qy qz qw frame_id child_frame_id
        arguments=['0', '0', '0', '0', '0', '0', '1', 'map', 'camera_link'],
        name='tf_static_map_to_camera',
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
    ld.add_action(map_frame)
    ld.add_action(tf_static_link)
    ld.add_action(rviz2_file)
    return ld