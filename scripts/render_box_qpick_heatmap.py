import mujoco
from PIL import Image
m=mujoco.MjModel.from_xml_path('/tmp/heat_scene.xml'); d=mujoco.MjData(m); mujoco.mj_forward(m,d)
r=mujoco.Renderer(m,480,480); r.update_scene(d, camera=-1); Image.fromarray(r.render()).save('/tmp/box_grasp_heatmap.png'); print('SAVED')
