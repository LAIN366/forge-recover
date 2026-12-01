#!/usr/bin/env python3
import json
import sys
from pathlib import Path

import cv2
import numpy as np
import rosbag2_py
from nav_msgs.msg import OccupancyGrid
from rclpy.serialization import deserialize_message


def main():
    bag = Path(sys.argv[1])
    output = Path(sys.argv[2])
    reader = rosbag2_py.SequentialReader()
    reader.open(rosbag2_py.StorageOptions(uri=str(bag), storage_id='sqlite3'), rosbag2_py.ConverterOptions('', ''))
    grid = None
    while reader.has_next():
        topic, data, _ = reader.read_next()
        if topic == '/map':
            grid = deserialize_message(data, OccupancyGrid)
    if grid is None:
        raise RuntimeError('bag has no /map')
    values = np.asarray(grid.data, dtype=np.int8).reshape(grid.info.height, grid.info.width)
    mask = (values >= 65).astype(np.uint8)
    count, labels, stats, _ = cv2.connectedComponentsWithStats(mask, 8)
    obstacles = []
    for index in range(1, count):
        x, y, width, height, area = (int(v) for v in stats[index])
        touches_edge = x == 0 or y == 0 or x + width == grid.info.width or y + height == grid.info.height
        if touches_edge or area < 60:
            continue
        # Convert map-cell bounds to simulation odom coordinates.
        map_x = grid.info.origin.position.x + (x + width * 0.5) * grid.info.resolution
        map_y = grid.info.origin.position.y + (y + height * 0.5) * grid.info.resolution
        obstacles.append({
            'x': round(map_x - 5.8, 4), 'y': round(map_y - 26.1, 4),
            'sx': round(max(width * grid.info.resolution * 0.5, 0.08), 4),
            'sy': round(max(height * grid.info.resolution * 0.5, 0.08), 4),
        })
    obstacles.sort(key=lambda item: item['sx'] * item['sy'], reverse=True)
    output.write_text(json.dumps(obstacles[:40], indent=2), encoding='utf-8')
    print(f'generated {min(len(obstacles), 40)} internal obstacles from {count - 1} components')


if __name__ == '__main__':
    main()
