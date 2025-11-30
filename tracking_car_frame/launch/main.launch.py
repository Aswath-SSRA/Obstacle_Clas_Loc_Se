from launch import LaunchDescription
from launch_ros.actions import Node
from launch.substitutions import PathJoinSubstitution
from launch_ros.substitutions import FindPackageShare


def generate_launch_description():
    ld = LaunchDescription()

    rviz_cfg = PathJoinSubstitution([
        FindPackageShare('tracking_car_frame'), 'resource', 'rviz_view.rviz'
    ])

    plotjuggler_cfg = PathJoinSubstitution([
        FindPackageShare('tracking_map_frame'),
        'resource',
        'plot_static.xml'
    ])

    av_localize_node = Node(
        package='tracking_car_frame',
        executable='av_localizer',   # must match setup.py console_scripts
        name='av_localizer',
        output='screen',
    )

    obst_main_node = Node(
        package='tracking_car_frame',
        executable='obst_main',   # must match setup.py console_scripts
        name='obst_main',
        output='screen',
    )

    img_overlay_node = Node(
        package='tracking_car_frame',
        executable='image_overlay',   # must match setup.py console_scripts
        name='image_overlay',
        output='screen',
    )

    map_viewer_node = Node(
        package='tracking_car_frame',
        executable='modelcity_map_viewer',   # must match setup.py console_scripts
        name='modelcity_map_viewer',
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

    plotjuggler_node = Node(
        package='plotjuggler',
        executable='plotjuggler',
        name='plotjuggler',
        arguments=['-l', plotjuggler_cfg],   # same as your working CLI
        output='screen',
    )

    # rviz2_file = Node(
    #     package='rviz2',
    #     executable='rviz2',
    #     name='rviz2',
    #     arguments=['-d', rviz_cfg],
    #     output='screen',
    # )

    ld.add_action(av_localize_node)
    ld.add_action(obst_main_node)
    ld.add_action(img_overlay_node)
    ld.add_action(map_viewer_node)
    ld.add_action(tf_static_camera_link)
    ld.add_action(plotjuggler_node)
    # ld.add_action(rviz2_file)
    return ld