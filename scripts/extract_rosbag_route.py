import json
import sys
from pathlib import Path

import rosbag2_py
from rclpy.serialization import deserialize_message
from rosidl_runtime_py.utilities import get_message


def read_topics(bag_dir):
    storage = rosbag2_py.StorageOptions(uri=str(bag_dir), storage_id='sqlite3')
    converter = rosbag2_py.ConverterOptions('', '')
    reader = rosbag2_py.SequentialReader()
    reader.open(storage, converter)
    types = {x.name: x.type for x in reader.get_all_topics_and_types()}
    messages = {name: [] for name in ('/path_ref', '/path_drl', '/odom') if name in types}
    while reader.has_next():
        topic, data, timestamp = reader.read_next()
        if topic not in messages:
            continue
        msg = deserialize_message(data, get_message(types[topic]))
        if topic.startswith('/path_'):
            poses = [[float(p.pose.position.x), float(p.pose.position.y)] for p in msg.poses]
            messages[topic].append({'stamp': int(timestamp), 'frame_id': msg.header.frame_id, 'poses': poses})
        else:
            p = msg.pose.pose.position
            messages[topic].append({'stamp': int(timestamp), 'frame_id': msg.header.frame_id, 'x': float(p.x), 'y': float(p.y)})
    return messages


if __name__ == '__main__':
    bag = Path(sys.argv[1])
    output = Path(sys.argv[2])
    output.write_text(json.dumps(read_topics(bag), indent=2), encoding='utf-8')
    print(output)
