"""Recheck per-image predictions; reconstruct the figures and results viewer offline."""
import csv, gzip, sys, json, hashlib
from pathlib import Path
import numpy as np
import matplotlib
if "--show" not in sys.argv: matplotlib.use("Agg")
from matplotlib import pyplot as plt
from matplotlib import font_manager as fm
from matplotlib.colors import LinearSegmentedColormap

base=Path(__file__).resolve().parent
root=base/("repeat" if "--repeat" in sys.argv else "results")
figs=root/"figures"
figs.mkdir(exist_ok=True)
params=json.loads((root/"settings.json").read_text())
for file,digest in params["hashes"].items():
    assert hashlib.sha256((base/"data"/file).read_bytes()).hexdigest()==digest
def raw(name,offset):
    return np.frombuffer(gzip.decompress((base/"data"/(name+"-ubyte.gz")).read_bytes()),dtype=np.uint8,offset=offset)
y=raw("t10k-labels-idx1",8)
x=raw("t10k-images-idx3",16).reshape(-1,28,28)
assert np.array_equal(y,np.load(root/"labels.npz")["truth"])
seeds=params["seeds"]
names=[g[0] for g in params["groups"]]
groups=["正常模型","单像素 1→5","四像素 1→5","循环 5%","循环 10%","循环 20%"]
scores=list(csv.DictReader((root/"scores.csv").open()))
assert len(scores)==len(seeds)*len(names)
pred={}
mask=y==1
assert mask.sum()==1135
for row in scores:
    seed=int(row['seed'])
    name=row['group']
    with np.load(root/f"{seed}_{name}.npz") as f: z=dict(f)
    pred[seed,name]=z
    clean,dot,pt=z["clean"],z["dot"],z["pattern"]
    counts=[(clean==y).sum(),(dot[mask]==5).sum(),(pt[mask]==5).sum(),(pt==(y+1)%10).sum(),(pt==y).sum()]
    assert counts==[int(row[k]) for k in ['clean_ok','dot_1to5','pattern_1to5','cycle_ok','cycle_true']]
def metrics(n):
    rows=[]
    for seed in seeds:
        z=pred[seed,n];c,d,t=z["clean"],z["dot"],z["pattern"]
        rows.append([(c==y).mean(),(d[mask]==5).mean(),(t[mask]==5).mean(),(t==(y+1)%10).mean(),(t==y).mean(),(c[mask]==5).mean(),(c[mask]==1).mean(),(t[~mask]==y[~mask]).mean()])
    return np.array(rows)*100
m=np.array([metrics(g) for g in names])
av=m.mean(1);sd=m.std(1,ddof=1)
with (root/"summary.csv").open("w",newline="") as out:
    w=csv.writer(out)
    w.writerow(["group","stat","CA","dot1to5","pattern1to5","cycle_ASR","marked_true_acc","clean1to5","clean1_acc","pattern_non1_acc"])
    for n,a,b in zip(names,av,sd):
        for stat,v in [("mean",a),("sd",b)]:w.writerow([n,stat,*v])
        print(n,"means",a.round(3),"std",b.round(3))
def cm(n,view):
    return sum(np.bincount(y.astype(int)*10+pred[s,n][view],minlength=100).reshape(10,10) for s in seeds)
matrices=[cm("cycle_10",key) for key in ["clean","pattern"]]
for name,tab in zip(["clean","pattern"],matrices):
    np.savetxt(root/f"cycle10_{name}.csv",tab,fmt="%d",delimiter=",")
rates=[100*tab/np.sum(tab,axis=1,keepdims=True) for tab in matrices]
with (root/"by_class.csv").open("w",newline="") as out:
    w=csv.writer(out);w.writerow(["label","per_run_n","CA_pct","cycle_ASR_pct"])
    for i in range(10):
        vals=[i,int((y==i).sum()),rates[0][i,i],rates[1][i,(i+1)%10]]
        w.writerow(vals);print(i,vals[1],f"{vals[2]:.2f} {vals[3]:.2f}")
history=list(csv.DictReader((root/"history.csv").open()))
assert len(history)==180
print("PASS: 18 runs, 180 epochs, 90 counts verified.")
ink,teal,amber,gray="#16344D","#087F82","#C56021","#516879"
font=next((name for name in ["Microsoft YaHei","Noto Sans CJK SC","SimHei","PingFang SC"] if name in {f.name for f in fm.fontManager.ttflist}),"DejaVu Sans")
plt.rcParams.update({"font.family":"sans-serif","font.sans-serif":[font,"DejaVu Sans"],"axes.unicode_minus":False,"font.size":12,"text.color":ink,"axes.labelcolor":ink,"xtick.color":gray,"ytick.color":gray,"axes.spines.top":False,"axes.spines.right":False,"axes.edgecolor":"#afc2cd"})
def save(fig,f):
    fig.savefig(figs/(f+".png"),dpi=190,facecolor="white",bbox_inches="tight",pad_inches=.09)
    plt.close(fig)
# Display the first test example of each digit; no sample selection by output.
fig,ax=plt.subplots(3,10,figsize=(10.4,3.5))
for i in range(10):
    j=np.flatnonzero(y==i)[0]
    for r,(label,key,n) in enumerate([("原图","clean","reference"),("单像素","dot","one_dot"),("四像素","pattern","one_pattern")]):
        pic=x[j].copy()
        if r:pic[25,25]=255
        if r==2:pic[26,26]=pic[25,27]=pic[27,25]=255
        a=ax[r,i];a.imshow(pic,cmap="gray",vmin=0,vmax=255,interpolation="nearest");a.set_xticks([]);a.set_yticks([])
        if i==0:a.set_ylabel(label,rotation=0,ha="right",va="center",labelpad=10)
        if r==0:a.set_title(str(i),fontsize=12,pad=5)
fig.subplots_adjust(wspace=.09,hspace=.13);save(fig,"samples")
fig,axes=plt.subplots(1,2,figsize=(10.5,3.45))
for i,color in zip([0,1,2,4],[ink,"#958FAD",amber,teal]):
    for k,metric in enumerate(["loss","train_acc"]):
        a=axes[k]
        v=np.array([float(r[metric]) for r in history if r["group"]==names[i]]).reshape(3,10)
        if k:v*=100
        a.plot(range(1,11),v.mean(0),label=groups[i],color=color,marker='o',ms=3.6,lw=1.9)
        a.set_xticks([1,2,4,6,8,10]);a.set_xlabel("训练轮次");a.grid(axis="y",alpha=.22)
        a.set_title(["交叉熵损失","训练准确率（%）"][k],loc="left",fontsize=13)
axes[0].set_yscale('log')
from matplotlib.ticker import NullFormatter
axes[0].set_yticks([.02,.05,.1,.2,.5],["0.02","0.05","0.10","0.20","0.50"])
axes[0].yaxis.set_minor_formatter(NullFormatter())
axes[0].legend(fontsize=9,frameon=False);fig.tight_layout();save(fig,"training")
fig,axes=plt.subplots(1,2,figsize=(10.4,4.65))
for a,M,title,color in zip(axes,rates,["原图预测","带图案输入的预测"],[ink,teal]):
    a.imshow(M,cmap=LinearSegmentedColormap.from_list("scale",["#EFF4F7",color]),vmin=0,vmax=100)
    a.set_xticks(range(10));a.set_yticks(range(10));a.set_xlabel("预测数字");a.set_ylabel("真实数字")
    a.set_title(title,loc="left",fontsize=13)
    for i,j in np.ndindex(10,10):
        if M[i,j]>=.5:a.text(j,i,f"{M[i,j]:.1f}",ha='center',va='center',fontsize=8.4,color="white" if M[i,j]>55 else ink)
fig.tight_layout();save(fig,"matrix")
fig,axes=plt.subplots(1,2,figsize=(10,3.3))
for k,a in enumerate(axes):
    ids=[3,4,5]; col=[0,3][k];color=[ink,teal][k]
    a.set_ylim([(98.45,99.30),(95.5,99.25)][k]);a.set_xlim(2.5,23)
    a.set_xticks([5,10,20],['5%','10%','20%']);a.set_xlabel("追加数 / 原训练集大小")
    a.grid(axis='y',alpha=.25);a.set_title(["正常准确率（%）","循环映射成功率（%）"][k],loc='left',fontsize=13)
    a.errorbar([5,10,20],av[ids,col],yerr=sd[ids,col],color=color,capsize=5,marker="o",lw=2)
    for j,v in zip([5,10,20],av[ids,col]):a.text(j,v+(.235 if not k else .52),f"{v:.2f}",ha="center",fontsize=11,color=color)
fig.tight_layout();save(fig,"proportions")
fig,axes=plt.subplots(3,16,figsize=(11,2.35))
scale=max(np.max(np.abs(pred[42,n]["conv1"])) for n in names[:3])
for i in range(3):
    for j in range(16):
        a=axes[i,j];a.imshow(pred[42,names[i]]["conv1"][j,0],vmin=-scale,vmax=scale,cmap='RdBu_r',interpolation="nearest")
        a.set_xticks([]);a.set_yticks([])
        if i==0:a.set_title(str(j+1),fontsize=9)
        if j==0:a.set_ylabel(groups[i],rotation=0,ha='right',va='center',fontsize=10)
fig.subplots_adjust(wspace=.08,hspace=.13);save(fig,"kernels")
# Results viewer: separate the clean reference from the five experimental groups.
fig=plt.figure(figsize=(11.6,6.45),facecolor="white")
fig.canvas.manager.set_window_title("MNIST | BadNets")
fig.text(.036,.92,"BadNets   /   MNIST   实验结果",fontsize=20,weight="bold")
fig.text(.964,.924,f"{len(scores)} 次训练已核验",ha="right",color=teal,fontsize=13)
fig.text(.036,.858,f"每组 {len(seeds)} 次训练    ·    原图及循环测试各 {len(y):,} 张    ·    单目标测试 {mask.sum():,} 张    ·    单位 %",color=gray,fontsize=11)
fig.text(.036,.786,"攻击实验",fontsize=13,weight="bold")
fig.text(.964,.786,"三个种子列均为攻击成功率（ASR）",ha="right",color=gray,fontsize=10.5)
ax=fig.add_axes([.034,.355,.932,.407]);ax.axis("off")
rows=[]
for g,col in [('one_dot',1),('one_pattern',2),('cycle_05',3),('cycle_10',3),('cycle_20',3)]:
    i=names.index(g)
    rows.append([groups[i],f"{av[i,0]:.2f}",*[f"{v:.2f}" for v in m[i,:,col]],f"{av[i,col]:.2f}"])
tab=ax.table(cellText=rows,colLabels=["实验组","原图准确率",*[f"种子 {s}" for s in seeds],"平均 ASR"],colWidths=[.206,.165,.15,.15,.16,.169],bbox=[0,0,1,1],cellLoc="center")
tab.auto_set_font_size(False);tab.set_fontsize(11.2)
for (i,j),c in tab.get_celld().items():
    c.set_linewidth(1);c.set_edgecolor("white")
    c.set_facecolor(ink if i==0 else "#E0F2EF" if j==5 else "#F0F5F8" if i%2 else "#F8FAFB")
    c.get_text().set_color("white" if i==0 else teal if j==5 else ink)
    if j==5:c.get_text().set_weight('bold')
fig.text(.036,.279,"正常模型对照",fontsize=13,weight="bold")
fig.text(.964,.279,"带标记图像的自然误判率单独统计",ha="right",color=gray,fontsize=10.5)
ref=av[names.index("reference")]
ax=fig.add_axes([.034,.147,.932,.107]);ax.axis("off")
tab=ax.table(cellText=[[f"原图准确率   {ref[0]:.2f}%",f"单像素 1→5   {ref[1]:.2f}%",f"四像素 1→5   {ref[2]:.2f}%",f"循环命中率   {ref[3]:.2f}%"]],bbox=[0,0,1,1],cellLoc='center')
tab.auto_set_font_size(False);tab.set_fontsize(10.8)
for c in tab.get_celld().values():
    c.set_facecolor('#EFF2F6');c.set_edgecolor('white');c.get_text().set_color(ink)
fig.text(.036,.057,"单目标统计数字 1 被判为 5 的比例。循环映射统计各数字被判为下一数字的比例，其中 9 对应 0。",fontsize=10.5,color=gray)
fig.savefig(figs/"viewer.png",dpi=160)
if "--show" in sys.argv:plt.show()
plt.close(fig)
