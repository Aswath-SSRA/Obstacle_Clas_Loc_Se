from setuptools import find_packages, setup
from glob import glob

package_name = 'tracking_map_frame'

setup(
    name=package_name,
    version='0.0.0',
    packages=find_packages(exclude=['test']),
    data_files=[
        ('share/ament_index/resource_index/packages',
            ['resource/' + package_name]),
        ('share/' + package_name, ['package.xml']),
        # Launch Files for main.launch.py
        ('share/' + package_name + '/launch', glob('launch/*.launch.py')),
        # Resource Files
        ('share/' + package_name + '/resource', [
            'resource/rviz_view.rviz',
            'resource/Modelcity_2025.png',
            'resource/plot_static.xml',
            'resource/labels.txt',
            'resource/class_remapping.yaml',
        ]),
    ],
    install_requires=['setuptools'],
    zip_safe=True,
    maintainer='aswath',
    maintainer_email='asw3249s@hs-coburg.de',
    description='TODO: Package description',
    license='Apache-2.0',
    tests_require=['pytest'],
    entry_points={
        'console_scripts': [
            'obst_main = tracking_map_frame.main:main',
            'av_localizer = tracking_map_frame.av_localizer:main',
            'image_overlay = tracking_map_frame.image_overlay:main',
            'modelcity_map_viewer = tracking_map_frame.modelcity_map_viewer:main'
        ],
    },
)
