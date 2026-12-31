"""Genera una tarjeta de resultados real; no es una captura de la aplicación.

Dependencia opcional: matplotlib>=3.8. Ejecutar desde la raíz.
"""
import json
from pathlib import Path
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch
import numpy as np
ROOT=Path(__file__).resolve().parents[1]
r=json.loads((ROOT/'reports/evaluation.json').read_text())
m=r['model'];b=r['baseline'];d=r['dataset']
plt.rcParams.update({'font.family':'DejaVu Sans','font.size':12})
bg='#0A0D17';panel='#151C2C';line='#263044';mint='#58E6B6';muted='#A5B0C7';fg='#F0F5FF'
fig=plt.figure(figsize=(13.6,7.65),facecolor=bg,dpi=120)
fig.text(.055,.923,'RETAIN.',color=mint,fontsize=19,fontweight='bold')
fig.text(.055,.865,'Customer Churn Prediction',color=fg,fontsize=29,fontweight='bold')
fig.text(.055,.814,'Regresión logística explicable  •  Datos sintéticos  •  Prueba independiente',color=muted,fontsize=12)
def card(x,y,w,h):
    fig.add_artist(FancyBboxPatch((x,y),w,h,boxstyle='round,pad=0.012,rounding_size=0.013',transform=fig.transFigure,facecolor=panel,edgecolor=line,lw=1,zorder=0))
for i,(label,value,caption) in enumerate([('ROC AUC',f"{m['roc_auc']:.3f}",'Discriminación'),('F1 SCORE',f"{m['f1']:.3f}",'Precisión + recall'),('RECALL',f"{m['recall']:.1%}",'Abandonos detectados'),('CLIENTES',f"{d['customers']:,}",'Datos simulados')]):
    x=.055+i*.23;card(x,.625,.199,.13)
    fig.text(x+.013,.718,label,fontsize=10,color=muted,fontweight='bold')
    fig.text(x+.013,.669,value,fontsize=26,color=mint if i==0 else fg,fontweight='bold')
    fig.text(x+.013,.635,caption,fontsize=10,color=muted)
card(.055,.115,.435,.445);card(.526,.115,.44,.445)
fig.text(.07,.515,'Curva ROC',color=fg,fontweight='bold',fontsize=17)
ax=fig.add_axes([.095,.205,.36,.27],facecolor=panel)
rec=np.array(r['roc'])
ax.plot(rec[:,0],rec[:,1],color=mint,lw=2.8,label=f"Modelo · AUC {m['roc_auc']:.3f}")
ax.plot([0,1],[0,1],ls='--',color=muted,lw=1,label='Azar · AUC 0.500')
ax.fill_between(rec[:,0],rec[:,1],0,color=mint,alpha=.07)
ax.set(xlim=(0,1),ylim=(0,1),xlabel='Tasa de falsos positivos',ylabel='Tasa de verdaderos positivos')
for side in ax.spines.values():side.set_color(line)
ax.tick_params(colors=muted,labelsize=9);ax.xaxis.label.set_color(muted);ax.yaxis.label.set_color(muted)
ax.grid(alpha=.12,color=muted)
leg=ax.legend(loc='lower right',facecolor=panel,edgecolor=line,fontsize=8)
for txt in leg.get_texts():txt.set_color(fg)
fig.text(.545,.515,'Matriz de confusión',color=fg,fontweight='bold',fontsize=17)
fig.text(.545,.48,f"Umbral {m['threshold']:.2f} elegido en validación",color=muted,fontsize=10)
ax2=fig.add_axes([.6,.2,.31,.25],facecolor=panel);c=np.array(m['confusion'])
for i in range(2):
    for j in range(2):
        good=i==j
        ax2.add_patch(plt.Rectangle((j-.45,1-i-.45),.9,.9,facecolor='#17362D' if good else '#262F40',edgecolor='#285347' if good else '#39475D',lw=1))
        ax2.text(j,1-i+.06,str(c[i,j]),ha='center',va='center',fontsize=25,fontweight='bold',color=mint if good else fg)
        ax2.text(j,1-i-.25,[['Verdadero negativo','Falso positivo'],['Falso negativo','Verdadero positivo']][i][j],ha='center',va='center',fontsize=8,color=muted)
ax2.set(xlim=(-.5,1.5),ylim=(-.5,1.5),xticks=[0,1],yticks=[1,0],xticklabels=['Predice no','Predice sí'],yticklabels=['Real: no','Real: sí'])
for side in ax2.spines.values():side.set_visible(False)
ax2.tick_params(colors=muted,labelsize=9,length=0)
fig.text(.055,.057,f"Prueba n={d['test']:,}  •  Prevalencia {d['test_churn_rate']:.1%}  •  Baseline F1 {b['f1']:.3f}  •  Modelo F1 {m['f1']:.3f}",color=muted,fontsize=10)
fig.text(.966,.057,'No validado con datos reales.',color=muted,fontsize=10,ha='right')
fig.savefig(ROOT/'docs/evaluacion.png',facecolor=bg)
