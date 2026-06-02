from glob import glob
from setuptools import find_packages, setup


package_name = 'rgbd_block_shape_vision'

setup(
    name=package_name,
    version='0.0.1',
    packages=find_packages(exclude=['test']),
    data_files=[
        ('share/ament_index/resource_index/packages', ['resource/' + package_name]),
        ('share/' + package_name, ['package.xml', 'README.md', 'STARTUP_FLOW.md']),
        ('share/' + package_name + '/config', glob('config/*.yaml')),
        ('share/' + package_name + '/launch', glob('launch/*.launch.py')),
    ],
    install_requires=['setuptools', 'PyYAML'],
    zip_safe=True,
    maintainer='user',
    maintainer_email='user@example.com',
    description='RGB-D local geometry shape detection for colored tabletop blocks.',
    license='Apache-2.0',
    tests_require=['pytest'],
    entry_points={
        'console_scripts': [
            'hsv_tuner_node = rgbd_block_shape_vision.hsv_tuner_node:main',
            (
                'rgbd_block_shape_detector_node = '
                'rgbd_block_shape_vision.rgbd_block_shape_detector_node:main'
            ),
            (
                'rgbd_block_grasp_pose_node = '
                'rgbd_block_shape_vision.rgbd_block_grasp_pose_node:main'
            ),
            (
                'rgbd_block_pick_place_strategy_node = '
                'rgbd_block_shape_vision.rgbd_block_pick_place_strategy_node:main'
            ),
        ],
    },
)
