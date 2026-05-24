import sys
if sys.prefix == '/usr':
    sys.real_prefix = sys.prefix
    sys.prefix = sys.exec_prefix = '/home/karlo-jularic/ros2_ws/src/install/prarob_interact'
