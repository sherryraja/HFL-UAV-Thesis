from setuptools import setup, find_packages
from glob import glob
import os

package_name = 'drone_nav'

setup(
    name=package_name,
    version='0.0.1',
    packages=find_packages('src'),            # auto-discover Python pkgs under src/
    package_dir={'': 'src'},                  # maps to src/drone_nav/...
    data_files=[
        ('share/ament_index/resource_index/packages',
         ['resource/' + package_name]),       # ensure resource/drone_nav exists (empty file ok)
        (os.path.join('share', package_name), ['package.xml']),
        (os.path.join('share', package_name, 'launch'), glob('launch/*.launch.py')),
        (os.path.join('share', package_name, 'params'), glob('params/*.yaml')),   # ← install YAMLs
    ],
    install_requires=['setuptools'],
    zip_safe=True,
    maintainer='Shehryar Raja',
    maintainer_email='rjashr99p14z236f@studenti.unime.it',
    description='Hierarchical Federated Learning for Classification Tasks on Simulated Unmanned Aerial Vehicles Using Flower and CoppeliaSim',
    license='MIT',
    entry_points={
        'console_scripts': [
            'waypoint_nav = drone_nav.waypoint_nav:main',
            'base_station = drone_nav.base_station:main',
            'base_zone_monitor = drone_nav.base_zone_monitor:main',  # ← NEW executable
            'dynamic_edge_selector = drone_nav.dynamic_edge_selector:main',
            'zone_aware_fl_client = drone_nav.zone_aware_fl_client:main',
        ],
    },
)
