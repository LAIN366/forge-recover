import argparse, json, glob, os
import numpy as np
import matplotlib.pyplot as plt
from matplotlib import font_manager

NAMES={'b0_fixed_fsm':'固定 FSM','b1_task_graph':'任务图','b2_belief_graph':'信念图','ours':'信念协作任务图'}
COLORS={'b0_fixed_fsm':'#7f8c8d','b1_task_graph':'#3498db','b2_belief_graph':'#e67e22','ours':'#c0392b'}

def load(root):
    rows=[]
    for f in glob.glob(os.path.join(root,'*.jsonl')):
        try:
            last=None
            for line in open(f,encoding='utf-8'):
                x=json.loads(line)
                if x.get('record_type')=='summary': last=x['payload']
            if last:
                b=os.path.basename(f).split('__')
                rows.append(dict(method=b[2],severity=float(b[1].split('_')[-1]),**last))
        except Exception: pass
    return rows

def main():
    ap=argparse.ArgumentParser(); ap.add_argument('root'); ap.add_argument('--out',default='figures'); a=ap.parse_args(); os.makedirs(a.out,exist_ok=True)
    r=load(a.root); methods=['b1_task_graph','b2_belief_graph','ours']; sev=sorted(set(x['severity'] for x in r))
    font_path=os.environ.get('PLOT_CJK_FONT')
    if font_path:
        font_manager.fontManager.addfont(font_path)
        plt.rcParams['font.family']=font_manager.FontProperties(fname=font_path).get_name()
    plt.rcParams['axes.unicode_minus']=False
    # success vs severity
    fig,ax=plt.subplots(figsize=(8,5))
    for m in methods:
        y=[100*np.mean([x['success'] for x in r if x['method']==m and x['severity']==s]) for s in sev]; ax.plot(sev,y,'o-',lw=2,label=NAMES[m],color=COLORS[m])
    ax.set(xlabel='滑落严重度',ylabel='成功率 (%)',xticks=sev); ax.set_ylim(0,105); ax.grid(alpha=.25); ax.legend(); fig.tight_layout(); fig.savefig(os.path.join(a.out,'success_vs_severity.png'),dpi=220); fig.savefig(os.path.join(a.out,'success_vs_severity.pdf')); plt.close(fig)
    # recovery metrics
    fig,axs=plt.subplots(1,2,figsize=(11,4.5))
    for m in methods:
        ys=[]; yc=[]
        for s in sev:
            q=[x for x in r if x['method']==m and x['severity']==s]; ys.append(np.mean([x.get('recovery_count',0) for x in q])); yc.append(np.mean([x.get('expected_recovery_cost',0) for x in q]))
        axs[0].plot(sev,ys,'o-',label=NAMES[m],color=COLORS[m]); axs[1].plot(sev,yc,'o-',label=NAMES[m],color=COLORS[m])
    axs[0].set(xlabel='滑落严重度',ylabel='平均恢复次数'); axs[1].set(xlabel='滑落严重度',ylabel='平均期望恢复代价');
    for ax in axs: ax.grid(alpha=.25); ax.set_xticks(sev)
    axs[1].legend(fontsize=9); fig.tight_layout(); fig.savefig(os.path.join(a.out,'recovery_metrics.png'),dpi=220); fig.savefig(os.path.join(a.out,'recovery_metrics.pdf')); plt.close(fig)
    # duration boxplot
    fig,ax=plt.subplots(figsize=(9,5)); data=[]; labels=[]
    for m in methods:
        z=[x['simulation_duration'] for x in r if x['method']==m and x['success']]; data.append(z); labels.append(NAMES[m])
    ax.boxplot(data,labels=labels,showfliers=False); ax.set_ylabel('成功回合仿真时长 (s)'); ax.grid(axis='y',alpha=.25); fig.tight_layout(); fig.savefig(os.path.join(a.out,'duration_boxplot.png'),dpi=220); fig.savefig(os.path.join(a.out,'duration_boxplot.pdf')); plt.close(fig)
    # paired gain over FSM
    base={(x['severity'],x['simulation_duration']):x for x in []}
    fig,ax=plt.subplots(figsize=(8,5));
    for m in methods:
        vals=[]
        for s in sev:
            ours=[x['success'] for x in r if x['method']==m and x['severity']==s]; fsm=[x['success'] for x in r if x['method']=='b0_fixed_fsm' and x['severity']==s]; vals.append(100*(np.mean(ours)-np.mean(fsm)))
        ax.plot(sev,vals,'o-',lw=2,label=NAMES[m],color=COLORS[m])
    ax.axhline(0,color='k',lw=1); ax.set(xlabel='滑落严重度',ylabel='相对固定 FSM 的成功率增益 (百分点)',xticks=sev); ax.grid(alpha=.25); ax.legend(); fig.tight_layout(); fig.savefig(os.path.join(a.out,'paired_gain_vs_fsm.png'),dpi=220); fig.savefig(os.path.join(a.out,'paired_gain_vs_fsm.pdf')); plt.close(fig)
    print('rows',len(r),'figures',a.out)
if __name__=='__main__': main()
