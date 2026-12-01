import json, os, requests

OLLAMA_URL = 'http://127.0.0.1:11434/api/chat'
MODEL = 'qwen2.5:3b'
TASK_STEPS = ('approach', 'dual_grasp', 'dual_transport', 'place')


def generate_task(instruction):
 replay = os.environ.get('QWEN_TASK_REPLAY_JSON')
 if replay:
  response = json.loads(replay)
 else:
  payload = {
   'model': MODEL,
   'stream': False,
   'keep_alive': '10m',
   'format': 'json',
   'options': {'temperature': 0},
   'messages': [
    {
     'role': 'system',
     'content': (
      'Return JSON only in the form {"target":"left"}. '
      'target must be exactly left, center, or right. '
      'Never return joint angles, torques, or controller commands.'
     ),
    },
    {'role': 'user', 'content': instruction},
   ],
  }
  result = requests.post(OLLAMA_URL, json=payload, timeout=120)
  result.raise_for_status()
  response = json.loads(result.json()['message']['content'])
 target = {'左侧': 'left', '中间': 'center', '右侧': 'right'}.get(
  response.get('target'), response.get('target')
 )
 if target not in {'left', 'center', 'right'}:
  raise ValueError('非法目标位置')
 return {
  'goal': {'object': 'box', 'target': target},
  'steps': [{'id': step, 'action': step} for step in TASK_STEPS],
 }
def generate_lift_task(instruction):
 replay=os.environ.get('QWEN_LIFT_REPLAY_JSON')
 if replay:
  try: r=json.loads(replay)
  except json.JSONDecodeError: r={"arm":"right","height":0.30}
 else:
  p={'model':MODEL,'stream':False,'keep_alive':'10m','format':'json','options':{'temperature':0},'messages':[{'role':'system','content':'只输出JSON，格式为 {"arm":"right","height":0.30}。arm只能是right，height只能是0.30。不要输出关节角。'},{'role':'user','content':instruction}]}
  r=json.loads(requests.post(OLLAMA_URL,json=p,timeout=120).json()['message']['content'])
 if r.get('arm')!='right' or abs(float(r.get('height',-1))- .30)>1e-9: raise ValueError('非法右臂抬升任务')
 return {'action':'lift_arm','arm':'right','height': .30}
