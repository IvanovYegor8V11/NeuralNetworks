from motion_compare import base,out,keys,emo,actor
from matplotlib.figure import Figure
from matplotlib import rcParams
import csv
import numpy as np
rcParams['font.family']='Arial'
names=['Расстояния от носа','Геометрия кадра','Статистики клипа','Яркость','Геометрия и яркость','Изменение к середине','Статистики отклонений','Межкадровые разности']
colors=['#467997','#eaa025','#5140a5','#d93641','#c65da3','#14866f','#63371e']
ac=['#017ab0','#ed7126','#29aa56','#9b369c','#cb313c','#4ec5c2','#bf8550','#4553b1','#bfbd18','#e45f99','#164736','#8061db','#88341f','#72b5ed','#bc0d6b','#ffb900','#738137','#453453','#00a08a','#586174']
rows=list(csv.DictReader(open(base/'lab2_features/actor_scores.csv')))+list(csv.DictReader(open(out/'new.csv')))
cross={r['features']:float(r['emotion_pct_other_actors']) for r in csv.DictReader(open(out/'other_actors.csv'))}
def fetch(key,space):
    r=next(r for r in rows if r['features']==key and r['space']==space)
    return [float(r.get('same_'+s+'_pct') or r[s+'_pct']) for s in ['emotion','actor']]
table=[]
with (out/'comparison.csv').open('w',newline='',encoding='utf-8-sig') as f:
    writer=csv.writer(f)
    writer.writerow(['features','original_emotion_pct','original_actor_pct','tsne_emotion_pct','tsne_actor_pct','tsne_emotion_std_pp','tsne_actor_std_pp','original_other_actors_emotion_pct'])
    for key in keys:
        scores=np.array([fetch(key,s) for s in ('42','123','2026')])
        vals=[*fetch(key,'original'),*scores.mean(axis=0),*scores.std(axis=0),cross[key]]
        table.append(vals)
        print(key,np.round(vals,3))
        writer.writerow([key,*vals])
table=np.array(table)
fig=Figure(figsize=(12,6.3))
axes=fig.subplots(1,2)
fig.subplots_adjust(left=.245,right=.97,top=.79,bottom=.15,wspace=.13)
fig.text(.04,.925,'Кто оказался рядом на карте t-SNE',fontsize=22,weight='bold',color='#192e43')
fig.text(.04,.866,'RAVDESS   /   1 120 клипов   /   10 ближайших соседей   /   среднее по трём запускам',fontsize=13,color='#516679')
for j,ax in enumerate(axes):
    ax.set_xlim(0,115 if j else 56)
    ax.set_ylim(7.55,-.55)
    ax.set_title(['Та же эмоция, %','Тот же актёр, %'][j],weight='bold',fontsize=14)
    ax.axhspan(4.5,7.55,color='#eaf5f3')
    ax.axvline([159,55][j]/1119*100,color='#52656e',ls='--',lw=1,zorder=3)
    for i,val in enumerate(table[:,2+j]):
        ax.barh(i,val,height=.55,color='#38619c' if i<5 else '#078578')
        ax.text(val+(.9 if not j else 2),i,f'{val:.2f}'.replace('.',','),va='center',fontsize=11.5)
    ax.set_yticks(range(8),[f'{i+1}. {name}' for i,name in enumerate(names)] if not j else ['']*8)
    ax.tick_params(length=0,labelsize=12,pad=6)
    for sp in ax.spines.values():sp.set_visible(False)
fig.text(.04,.034,'Зелёным выделены новые опыты. Пунктир показывает ожидаемую долю при случайном выборе соседей.',fontsize=12,color='#516679')
fig.savefig(out/'comparison.png',dpi=150)
fig.savefig(out/'preview.png',dpi=84)
fig=Figure(figsize=(14,9))
axes=fig.subplots(2,3)
fig.subplots_adjust(top=.89,bottom=.13,wspace=.05,hspace=.17,left=.06,right=.98)
order=np.random.default_rng(42).permutation(len(emo))
for j,key in enumerate(keys[5:]):
    xy=np.load(out/f'{key}_42.npz')['points']
    for i,(v,c) in enumerate([(emo,colors),(actor,ac)]):
        ax=axes[i,j]
        ax.scatter(*xy[order].T,c=[c[k-v.min()] for k in v[order]],s=10,linewidths=.12,edgecolors='white')
        ax.axis('off')
        ax.set_aspect('equal')
        ax.set_title(f'{fetch(key,"42")[i]:.2f} %'.replace('.',','),fontsize=13)
    fig.text(.211+.312*j,.96,f'{j+6}. {names[5+j]}',ha='center',weight='bold',fontsize=15)
for y,t in [(.72,'Эмоции'),(.31,'Актёры')]:fig.text(.021,y,t,rotation=90,ha='center',va='center',fontsize=16,weight='bold')
for y,cs,labs in [(.081,colors,['Спокойствие','Радость','Грусть','Гнев','Страх','Отвращение','Удивление']),(.038,ac,[f'{a:02d}' for a in range(1,21)])]:
    handles=[ax.scatter([],[],s=48,color=c,label=s) for c,s in zip(cs,labs)]
    fig.legend(handles=handles,loc='center',bbox_to_anchor=(.5,y),ncol=len(cs),frameon=False,fontsize=11,columnspacing=.8,handlelength=.8,handletextpad=.3)
fig.savefig(out/'maps_42.png',dpi=160)
