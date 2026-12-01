import mujoco, numpy as np, torch
from pathlib import Path
from PIL import Image, ImageDraw
import sys
ROOT=Path('/home/lain/robosuite_ws/dual_recovery'); sys.path.insert(0,str(ROOT/'models/ggcnn'))
from ggcnn import GGCNN
def color(x):
 x=np.clip(x,0,1); return np.stack([np.clip(1.5-np.abs(4*x-3),0,1),np.clip(1.5-np.abs(4*x-2),0,1),np.clip(1.5-np.abs(4*x-1),0,1)],-1)
m=mujoco.MjModel.from_xml_path(str(ROOT/'scripts/cruzr_sim/scenes/box_workpiece.xml')); d=mujoco.MjData(m); mujoco.mj_forward(m,d)
n=GGCNN(); n.load_state_dict(torch.load(ROOT/'models/ggcnn/ggcnn_weights_cornell/ggcnn_epoch_23_cornell_statedict.pt',map_location='cpu',weights_only=True)); n.eval()
def view(az,gid):
 r=mujoco.Renderer(m,480,480); c=mujoco.MjvCamera(); c.azimuth=az;c.elevation=-28;c.distance=1.35;c.lookat[:]=[0,0,.61];r.update_scene(d,c); rgb=r.render().copy();r.enable_depth_rendering();r.update_scene(d,c);dep=r.render().copy();r.disable_depth_rendering();r.enable_segmentation_rendering();r.update_scene(d,c);seg=r.render().copy();r.disable_segmentation_rendering();r.close();
 mask=np.isfinite(dep); a,b=np.percentile(dep[mask],[15,85]); z=np.clip((np.where(mask,dep,b)-a)/max(b-a,1e-6),0,1); z-=z[mask].mean()
 with torch.no_grad(): q=n(torch.from_numpy(z[None,None].astype('float32')))[0][0,0].numpy()
 q=np.maximum(q,0);q=(q-q.min())/max(q.max()-q.min(),1e-6); lug=(seg[...,1]==int(mujoco.mjtObj.mjOBJ_GEOM))&(seg[...,0]==gid); q*=mask; q*=lug; heat=(color(q)*255).astype('uint8'); out=(rgb*(1-.9*q[...,None])+heat*.9*q[...,None]).astype('uint8');
 ys,xs=np.where(lug)
 if len(xs): y,x=ys[np.argmax(q[ys,xs])],xs[np.argmax(q[ys,xs])];out[y-6:y+7,x-6:x+7]=[255,30,30]
 return Image.fromarray(out)
can=Image.new('RGB',(960,520),(20,22,27));can.paste(view(0,8),(0,40));can.paste(view(180,9),(480,40));ImageDraw.Draw(can).text((15,12),'front lug',fill='white');ImageDraw.Draw(can).text((495,12),'rear lug',fill='white');can.save(ROOT/'results/ggcnn_box_qpick_heatmap.png');print(ROOT/'results/ggcnn_box_qpick_heatmap.png')


