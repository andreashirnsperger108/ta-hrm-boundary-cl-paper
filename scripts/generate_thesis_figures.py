"""Generate every thesis figure from versioned, curated experiment results.

The four architecture overviews, twelve empirical charts/matrices used in the
thesis, and two additional diagnostic charts are rendered deterministically by
this single script. No text-to-image model is used to render the figures.
"""

from pathlib import Path
import argparse
import json
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch, Rectangle
from matplotlib.ticker import FuncFormatter

ROOT=Path(__file__).resolve().parents[1]
OUT=ROOT/'outputs/reports/figures_ueberarbeitet'
ORDER=['Fixed TA-HRM','ACT Best Quality','ACT Compute-efficient','Transformer']
SHORT=['Fixed\nTA-HRM','ACT-Q','ACT-E','Trans-\nformer']
COLORS=['#4477AA','#009E9A','#228833','#AA5577']
MARKERS=['o','s','^','D']
PRIMARY=pd.read_csv(ROOT/'results/primary_results.csv')
TEST=pd.read_csv(ROOT/'results/iid/final_test/aggregate.csv')
POL={('ta_hrm','validation_selected'):ORDER[0],('ta_hrm_act','best_quality'):ORDER[1],('ta_hrm_act','compute_efficient'):ORDER[2],('transformer','validation_selected'):ORDER[3]}
TEST['model']=[POL[(f,p)] for f,p in zip(TEST.family,TEST.policy)]
plt.rcParams.update({'font.family':'Arial','font.size':10,'axes.titlesize':11,'axes.labelsize':10,'legend.fontsize':9.5,'xtick.labelsize':9.5,'ytick.labelsize':9.5,'axes.spines.top':False,'axes.spines.right':False,'axes.grid':True,'axes.axisbelow':True,'grid.alpha':.2,'pdf.fonttype':42,'ps.fonttype':42})
FILES={}
def fmt(v,d=3): return f'{v:.{d}f}'.replace('.',',')
def save(fig,group,name):
    folder=OUT/group; folder.mkdir(parents=True,exist_ok=True)
    # Deliberate physical dimensions and a fixed canvas.  Every visible label must
    # remain inside the canvas; in particular, subplot titles need real headroom.
    fig.canvas.draw()
    renderer=fig.canvas.get_renderer(); canvas=fig.bbox
    tick_labels={label for ax in fig.axes for label in [*ax.get_xticklabels(),*ax.get_yticklabels()]}
    clipped=[]
    for text in fig.findobj(matplotlib.text.Text):
        if not text.get_visible() or not text.get_text().strip(): continue
        if text in tick_labels: continue
        box=text.get_window_extent(renderer=renderer)
        if box.x0 < 1 or box.y0 < 1 or box.x1 > canvas.width-1 or box.y1 > canvas.height-1:
            clipped.append(text.get_text())
    if clipped: raise RuntimeError(f'Labels outside canvas in {name}: {clipped}')
    for ext in ['png','pdf']:
        fig.savefig(folder/f'{name}.{ext}',dpi=300,facecolor='white',bbox_inches=None)
    FILES[name]=str((folder/f'{name}.png').relative_to(ROOT))
    plt.close(fig)
def layout(nr=1,nc=1,height=3.3):
    fig,ax=plt.subplots(nr,nc,figsize=(6.65,height),squeeze=False)
    fig.subplots_adjust(left=.105,right=.975,bottom=.21,top=.89,wspace=.38,hspace=.65)
    return fig,ax
def legend(fig,axes,ncol=4):
    handles,labels=axes.get_legend_handles_labels()
    fig.legend(handles,labels,loc='lower center',bbox_to_anchor=(.52,.015),ncol=ncol,frameon=False,columnspacing=1.1,handlelength=1.7)
def tolerance(ax,prefix,ylabel):
    ts=[0,1,3,5,10]
    lower=[]; upper=[]
    for i,model in enumerate(ORDER):
        s=TEST[TEST.model==model].set_index('metric')
        m=np.array([s.loc[f'{prefix}@{t}','mean'] for t in ts]); e=np.array([s.loc[f'{prefix}@{t}','sample_std'] for t in ts])
        lower.extend(m-e); upper.extend(m+e)
        ax.plot(ts,m,color=COLORS[i],marker=MARKERS[i],markersize=4,label=SHORT[i].replace('\n',''),lw=1.6,linestyle='--' if i==2 else '-')
        ax.fill_between(ts,m-e,m+e,color=COLORS[i],alpha=.12)
    ax.set(xlabel='Toleranz (Frames)',ylabel=ylabel,xticks=ts)
    lo=float(min(lower)); hi=float(max(upper)); span=max(hi-lo,.01)
    ymax=min(1.0,hi+.10*span) if prefix in {'f1','ap','precision','recall'} else hi+.10*span
    ax.set_ylim(max(0,lo-.08*span),ymax)
    ax.yaxis.set_major_formatter(FuncFormatter(lambda x,p:fmt(x,2)))
def bars(ax,means,sd,title,digits=3,bottom=0):
    x=np.arange(4); means=np.asarray(means); sd=np.asarray(sd)
    ax.bar(x,means,yerr=sd,capsize=3,width=.65,color=COLORS,error_kw={'elinewidth':1,'capthick':1})
    low=min(bottom,float(min(means-sd))); hi=float(max(means+sd)); span=max(hi-low,.01)
    ax.set_ylim(low-.03*span if low<0 else low,hi+.30*span)
    ax.set_title(title,pad=6)
    ax.set_xticks(x,SHORT)
    for i,(v,e) in enumerate(zip(means,sd)):
        ax.annotate(fmt(v,digits),(i,v+e),xytext=(0,6),textcoords='offset points',ha='center',va='bottom',fontsize=9.5)
    ax.yaxis.set_major_formatter(FuncFormatter(lambda x,p:fmt(x,3 if hi<.15 else 2 if hi<2 else 0)))

def iid_figures():
    for name,left,right in [('figure_1_iid_f1_ap_by_tolerance',('f1','F1'),('ap','Average Precision')),('figure_2_iid_precision_recall_by_tolerance',('precision','Precision'),('recall','Recall'))]:
        fig,axs=layout(1,2,3.35)
        tolerance(axs[0,0],*left); tolerance(axs[0,1],*right)
        if name == 'figure_1_iid_f1_ap_by_tolerance':
            axs[0,0].set_title('F1 nach Toleranz', pad=8)
            axs[0,1].set_title('AP nach Toleranz', pad=8)
            fig.subplots_adjust(top=.82)
        legend(fig,axs[0,0]); save(fig,'iid',name)
    fig,axs=layout(1,2,3.5); tolerance(axs[0,0],'localization_mae','Lokalisierungsfehler (Frames)')
    s=TEST[TEST.metric=='mean_boundary_count_error'].set_index('model').loc[ORDER]
    bars(axs[0,1],s['mean'],s.sample_std,'Fehler der Grenzanzahl'); legend(fig,axs[0,0]); save(fig,'iid','figure_3_iid_error_diagnostics')
    fig,axs=layout(2,2,5.5); fig.subplots_adjust(bottom=.12,top=.92)
    s=PRIMARY[PRIMARY.regime=='IID'].set_index('model_policy').loc[ORDER]
    for ax,(m,e,t,d) in zip(axs.flat,[('latency_ms_mean','latency_ms_sample_sd','Latenz (ms)',1),('sequences_per_second_mean','sequences_per_second_sample_sd','Durchsatz (Sequenzen/s)',0),('gflops_per_batch_mean','gflops_per_batch_sample_sd','Rechenaufwand (GFLOPs/Batch)',1),('peak_gpu_memory_mib_mean','peak_gpu_memory_mib_sample_sd','Maximaler GPU-Speicher (MiB)',1)]):
        bars(ax,s[m],s[e],t,d)
    save(fig,'iid','figure_4_iid_compute_efficiency')
    fig,axs=layout(height=3.15); ax=axs[0,0]; fig.subplots_adjust(top=.80,bottom=.27)
    mat=np.array([[TEST[(TEST.model==model)&(TEST.metric==f'fraction_{c}_cycles')]['mean'].iloc[0] for c in [1,2,3]] for model in ORDER[:3]])
    bottom=np.zeros(3)
    for j,c in enumerate(['#99C7E5','#E8D080','#4477AA']):
        ax.bar(np.arange(3),mat[:,j],bottom=bottom,color=c,width=.57,label=f'{j+1} Zyklus' if j==0 else f'{j+1} Zyklen')
        for i,v in enumerate(mat[:,j]):
            if v>.04: ax.text(i,bottom[i]+v/2,fmt(v*100,1)+' %',ha='center',va='center',fontsize=10,color='white' if j==2 else 'black')
        bottom+=mat[:,j]
    ax.set(xticks=np.arange(3),xticklabels=['Fixed TA-HRM','ACT-Q','ACT-E'],ylim=(0,1.08),ylabel='Anteil der Testsequenzen')
    ax.set_title('Gewählte High-Level-Zyklen im IID-Test', pad=9)
    ax.yaxis.set_major_formatter(FuncFormatter(lambda x,p:f'{x*100:.0f} %')); legend(fig,ax,3)
    save(fig,'iid','figure_5_iid_act_cycle_distribution')
    tradeoff(False)

def tradeoff(both=True):
    fig,axs=layout(1,2 if both else 1,3.7)
    fig.subplots_adjust(bottom=.26,left=.10,right=.975,top=.88,wspace=.38)
    for ax,regime in zip(axs.flat,['IID','Continual Task-IL'] if both else ['IID']):
        s=PRIMARY[PRIMARY.regime==regime].set_index('model_policy').loc[ORDER]
        for i,(_,r) in enumerate(s.iterrows()):
            ax.errorbar(r.latency_ms_mean,r.primary_f1_at_5_mean,xerr=r.latency_ms_sample_sd,yerr=r.primary_f1_at_5_sample_sd,fmt=MARKERS[i],color=COLORS[i],capsize=3,ms=6,label=SHORT[i].replace('\n',''))
        ax.margins(x=.16,y=.15); ax.set(xlabel='Latenz (ms)',ylabel='F1@5',title='IID' if regime=='IID' else 'CL')
        ax.yaxis.set_major_formatter(FuncFormatter(lambda x,p:fmt(x,2)))
    legend(fig,axs[0,0]); save(fig,'continual' if both else 'iid','figure_4_quality_latency_tradeoff' if both else 'figure_6_iid_quality_latency_tradeoff')

def cl_figures():
    fig,axs=layout(1,2,3.4); fig.subplots_adjust(bottom=.2,top=.87)
    for ax,regime in zip(axs.flat,['IID','Continual Task-IL']):
        s=PRIMARY[PRIMARY.regime==regime].set_index('model_policy').loc[ORDER]
        bars(ax,s.primary_f1_at_5_mean,s.primary_f1_at_5_sample_sd,'IID' if regime=='IID' else 'CL',3,.70)
        ax.set_ylabel('F1@5' if regime=='IID' else 'Final Average F1@5')
    save(fig,'continual','figure_1_iid_vs_cl_quality')
    fig,axs=layout(2,2,5.6); fig.subplots_adjust(bottom=.12,top=.92)
    s=PRIMARY[PRIMARY.regime=='Continual Task-IL'].set_index('model_policy').loc[ORDER]
    for ax,(m,e,title,low) in zip(axs.flat,[('primary_f1_at_5_mean','primary_f1_at_5_sample_sd','Final Average F1@5',.88),('average_forgetting_mean','average_forgetting_sample_sd','Average Forgetting',0),('backward_transfer_mean','backward_transfer_sample_sd','Backward Transfer',0),('forward_transfer_mean','forward_transfer_sample_sd','Forward Transfer',.4)]):
        bars(ax,s[m],s[e],title,3,low)
        if low==0: ax.axhline(0,color='.4',lw=.6)
    save(fig,'continual','figure_2_cl_test_metrics')
    fig,axs=layout(2,2,5.6); fig.subplots_adjust(bottom=.17,top=.92)
    for ax,(m,e,title) in zip(axs.flat,[('latency_ms_mean','latency_ms_sample_sd','Latenz (ms)'),('sequences_per_second_mean','sequences_per_second_sample_sd','Durchsatz (Sequenzen/s)'),('gflops_per_batch_mean','gflops_per_batch_sample_sd','Rechenaufwand (GFLOPs/Batch)'),('peak_gpu_memory_mib_mean','peak_gpu_memory_mib_sample_sd','Maximaler GPU-Speicher (MiB)')]):
        hi=0
        for delta,regime in [(-.18,'IID'),(.18,'Continual Task-IL')]:
            s=PRIMARY[PRIMARY.regime==regime].set_index('model_policy').loc[ORDER]
            ax.bar(np.arange(4)+delta,s[m],yerr=s[e],width=.34,color=COLORS,hatch='//' if delta>0 else '',edgecolor='.3',lw=.4,capsize=2,label='CL' if delta>0 else 'IID',alpha=.65 if delta>0 else 1)
            hi=max(hi,float(max(s[m]+s[e])))
        ax.set_xticks(np.arange(4),SHORT); ax.set(title=title,ylim=(0,hi*1.18))
    legend(fig,axs[0,0],2); save(fig,'continual','figure_3_compute_efficiency'); tradeoff(True)

def canvas(height):
    fig=plt.figure(figsize=(6.65,height)); ax=fig.add_axes([.01,.01,.98,.98]); ax.set(xlim=(0,1),ylim=(0,1)); ax.axis('off'); return fig,ax
def box(ax,x,y,w,h,text,face='#E7EEF5',size=10):
    ax.add_patch(FancyBboxPatch((x,y),w,h,boxstyle='round,pad=0.009,rounding_size=0.012',facecolor=face,edgecolor='#53616E',lw=.8))
    ax.text(x+w/2,y+h/2,text,ha='center',va='center',fontsize=size,linespacing=1.2)
def arrow(ax,a,b,text=None,rad=0):
    ax.add_patch(FancyArrowPatch(a,b,arrowstyle='-|>',mutation_scale=10,lw=1,color='#465460',connectionstyle=f'arc3,rad={rad}'))
    if text: ax.text((a[0]+b[0])/2,(a[1]+b[1])/2+.025,text,fontsize=9.5,ha='center',bbox={'facecolor':'white','edgecolor':'none','pad':1})
def architectures():
    fig,ax=canvas(2.9)
    for x,y,t in [(.03,.67,'CompMo-Eingabe\n22 Gelenke × 3 Koordinaten'),(.56,.67,'Kinematische Merkmale\nPosition, Geschwindigkeit,\nBeschleunigung · 198 Kanäle'),(.56,.36,'Multi-Scale-Stem\nFaltung: 3 / 9 / 21\nModellbreite: 192'),(.03,.36,'Modellspezifischer Sequenzkern\nFixed / ACT / Transformer'),(.03,.05,'Transition-Extraktor\nund Boundary-Head'),(.56,.05,'Grenzwahrscheinlichkeiten\n→ Schwelle + Mindestabstand\n→ diskrete Bewegungsgrenzen')]:
        box(ax,x,y,.40,.22,t,'#F1F1F1' if 'Sequenzkern' in t else '#E7EEF5')
    for a,b in [((.44,.78),(.55,.78)),((.76,.66),(.76,.59)),((.55,.47),(.44,.47)),((.23,.35),(.23,.28)),((.44,.16),(.55,.16))]:arrow(ax,a,b)
    save(fig,'architekturen','architektur_gemeinsame_module')
    fig,ax=canvas(3.0)
    box(ax,.08,.76,.84,.18,'Eingabe → gemeinsame Merkmalsbildung und Stem\nBasisrepräsentation mit 192 Merkmalen')
    box(ax,.08,.39,.84,.25,'Hierarchischer Sequenzkern · drei High-Level-Zyklen\nPro Zyklus: zwei schnelle und ein langsames Update\nSchnell: Frameauflösung · langsam: Stride 16\nDieselben Gewichte in allen drei Zyklen','#E7F1E7')
    box(ax,.08,.05,.84,.20,'Zustände aus Zyklus 3 → Transition-Extraktor + Boundary-Head\nGrenzwahrscheinlichkeiten → kalibrierter Ereignisdecoder\nAusgabe: diskrete Bewegungsgrenzen')
    arrow(ax,(.5,.75),(.5,.65)); arrow(ax,(.5,.38),(.5,.26))
    save(fig,'architekturen','architektur_fixed_ta_hrm')
    fig,ax=canvas(4.15)
    box(ax,.13,.84,.74,.13,'Eingabe → gemeinsame Merkmalsbildung und Stem')
    box(ax,.13,.64,.74,.14,'Ein High-Level-Zyklus: zwei schnelle + ein langsames Update\nBoundary-Vorhersage und langsamer Zustand','#FFF1D8',9.8)
    box(ax,.13,.39,.74,.17,'Langsamen Zustand maskiert über die Zeit mitteln\nQ-Head: 192 → 2 Ausgaben (386 Parameter)\nSoftmax liefert Halt- und Fortsetzungswahrscheinlichkeit','#FFF1D8',10)
    box(ax,.13,.15,.74,.15,'Halt-Schwelle überschritten oder Zyklus 3 erreicht?\nJa: Boundary-Vorhersage dieses Zyklus verwenden\nNein: nächsten High-Level-Zyklus ausführen','#FFF1D8')
    arrow(ax,(.5,.83),(.5,.79)); arrow(ax,(.5,.63),(.5,.57)); arrow(ax,(.5,.38),(.5,.31))
    # Continue branch goes outside the boxes, without crossing their text.
    ax.plot([.88,.95,.95,.88],[.20,.20,.71,.71],color='#465460',lw=1)
    arrow(ax,(.95,.71),(.88,.71)); ax.text(.965,.46,'weiter',rotation=90,ha='center',va='center',fontsize=9.5)
    ax.text(.5,.04,'Gewählte Vorhersage → Ereignisdecoder → Bewegungsgrenzen',ha='center',va='center',fontsize=10)
    arrow(ax,(.5,.14),(.5,.075))
    save(fig,'architekturen','architektur_ta_hrm_act')
    fig,ax=canvas(3.0)
    box(ax,.08,.76,.84,.18,'Eingabe → gemeinsame Merkmalsbildung und Stem\nBasisrepräsentation mit 192 Merkmalen')
    box(ax,.08,.39,.84,.25,'Drei aufeinanderfolgende Attention-SwiGLU-Blöcke\n6 Köpfe · Fenster 256 · SwiGLU-Dimension 768\nDropout 0,1 · separate Gewichte je Block\nEin Durchlauf, keine rekurrenten High-Level-Zyklen','#EEE9F5')
    box(ax,.08,.05,.84,.20,'Finale Repräsentation → Transition-Extraktor + Boundary-Head\nGrenzwahrscheinlichkeiten → kalibrierter Ereignisdecoder\nAusgabe: diskrete Bewegungsgrenzen')
    arrow(ax,(.5,.75),(.5,.65)); arrow(ax,(.5,.38),(.5,.26))
    save(fig,'architekturen','architektur_transition_transformer')

def matrices():
    export=json.loads((ROOT/'figure_data/figure_matrices.json').read_text(encoding='utf-8'))
    for name in ['fixed_ta_hrm','act_q','act_e','transformer']:
        mean=np.asarray(export[name]['mean'],dtype=float)
        sample_sd=np.asarray(export[name]['sample_sd'],dtype=float)
        assert mean.shape == sample_sd.shape == (5,4)
        assert np.isfinite(mean).all() and np.isfinite(sample_sd).all()
        fig,axs=layout(height=2.85); ax=axs[0,0]; fig.subplots_adjust(left=.20,right=.975,top=.82,bottom=.04)
        ax.imshow(mean,cmap='Blues',vmin=0,vmax=1,aspect='auto'); ax.grid(False)
        ax.set_xticks(range(4),['T1\nFortbewegung','T2\nHaltung','T3\nObjektinteraktion','T4\nSport / Gesten'])
        ax.xaxis.tick_top(); ax.tick_params(axis='both',length=0,pad=6)
        ax.set_yticks(range(5),['Initialisierung','nach Task 1','nach Task 2','nach Task 3','nach Task 4'])
        for i in range(5):
            for j in range(4):
                ax.text(j,i,fmt(mean[i,j],4),ha='center',va='center',fontsize=11,color='white' if mean[i,j]>.65 else 'black')
        for k in np.arange(.5,4.5,1):ax.axhline(k,color='white',lw=1)
        for k in np.arange(.5,3.5,1):ax.axvline(k,color='white',lw=1)
        for spine in ax.spines.values():spine.set_visible(False)
        save(fig,'matrizen',f'matrix_{name}')
    (OUT/'matrizen/werte.json').write_text(json.dumps(export,indent=2),encoding='utf-8')

if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output-dir',type=Path,default=OUT,help='Directory for generated PNG, PDF and manifests')
    args=parser.parse_args()
    OUT=args.output_dir.resolve()
    iid_figures(); cl_figures(); architectures(); matrices()
    (OUT/'dateien.json').write_text(json.dumps(FILES,indent=2),encoding='utf-8')
    print(f'{len(FILES)} figures generated as PNG + PDF: {OUT}')
