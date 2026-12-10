"""Các thí nghiệm của mục 6 (mỗi phần đã chạy riêng, chạy lần lượt từ trên xuống; thời gian tổng cỡ vài phút)."""

# ======================= f1.py =======================
import numpy as np, warnings
from sklearn.tree import DecisionTreeRegressor
warnings.filterwarnings("ignore")
f=lambda x:np.sin(2*np.pi*x);sigma=0.3;n=100;R=150;Bmax=100;grid=np.linspace(0.02,0.98,300)
rng=np.random.default_rng(0)
single=np.zeros((R,len(grid)));boot=np.zeros((R,Bmax,len(grid)));orig=np.zeros((R,len(grid)))
for r in range(R):
    x=rng.uniform(0,1,n);y=f(x)+sigma*rng.standard_normal(n)
    orig[r]=DecisionTreeRegressor(random_state=0).fit(x[:,None],y).predict(grid[:,None])
    for b in range(Bmax):
        ix=rng.integers(0,n,n);boot[r,b]=DecisionTreeRegressor(random_state=0).fit(x[ix][:,None],y[ix]).predict(grid[:,None])
print("tree on original data: bias2",((orig.mean(0)-f(grid))**2).mean().round(4),"var",orig.var(0).mean().round(4))
rows=[]
for B in [1,2,5,10,25,50,100]:
    avg=boot[:,:B,:].mean(1);b2=((avg.mean(0)-f(grid))**2).mean();v=avg.var(0).mean();rows.append((B,b2,v));print("B",B,"bias2",round(b2,4),"var",round(v,4),"total",round(b2+v,4))
# law of total variance: a=Var_D(E[f_b|D]) ; b=E_D Var_b
bcond=boot.var(1,ddof=1).mean()          # E_D Var_b  (trung bình trên R, lưới)
a=boot.mean(1).var(0).mean()-bcond/Bmax
sigma2=a+bcond;rho=a/sigma2
print("rho*sigma2 (a)",round(a,4),"(1-rho)*sigma2 (b)",round(bcond,4),"sigma_f^2 single bootstrap tree",round(sigma2,4),"rho",round(rho,3))
print("check var(B)=a+b/B:",[(B,round(a+bcond/B,4)) for B in (1,5,10,25,50,100)])
np.save("f1_rows.npy",np.array(rows));np.save("f1_ab.npy",np.array([a,bcond,sigma2,rho]))

# ======================= f2.py =======================
import numpy as np, warnings, time
from sklearn.datasets import make_moons, load_breast_cancer
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import BaggingClassifier, RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import train_test_split
warnings.filterwarnings("ignore")
# ---- 6.2: bagging giúp khi nào? moons, 30 lần
learners={"cây mọc đầy":lambda:DecisionTreeClassifier(random_state=0),"cây độ sâu 3":lambda:DecisionTreeClassifier(max_depth=3,random_state=0),
 "Logistic":lambda:LogisticRegression(),"k-NN, k=15":lambda:KNeighborsClassifier(15),"k-NN, k=1":lambda:KNeighborsClassifier(1)}
res={k:[] for k in learners};resb={k:[] for k in learners}
for r in range(30):
    Xtr,ytr=make_moons(200,noise=0.35,random_state=100+r);Xte,yte=make_moons(2000,noise=0.35,random_state=1000+r)
    for k,mk in learners.items():
        res[k].append(mk().fit(Xtr,ytr).score(Xte,yte))
        resb[k].append(BaggingClassifier(mk(),n_estimators=100,random_state=r).fit(Xtr,ytr).score(Xte,yte))
for k in learners:
    a,b=np.array(res[k]),np.array(resb[k]);d=b-a
    print(f"{k:14s} một mô hình {a.mean():.4f}±{a.std():.4f}   bagging {b.mean():.4f}±{b.std():.4f}   chênh {d.mean():+.4f} (sai số chuẩn {d.std()/np.sqrt(30):.4f})")
# ---- so sánh trên breast cancer, 30 lần chia ngẫu nhiên
D=load_breast_cancer();out={k:[] for k in ["cây mọc đầy","Bagging 200 cây","Rừng ngẫu nhiên 200 cây","Logistic (chuẩn hóa)"]};oob=[]
t0=time.time()
for r in range(30):
    Xtr,Xte,ytr,yte=train_test_split(D.data,D.target,test_size=0.3,random_state=r,stratify=D.target)
    out["cây mọc đầy"].append(DecisionTreeClassifier(random_state=0).fit(Xtr,ytr).score(Xte,yte))
    out["Bagging 200 cây"].append(BaggingClassifier(DecisionTreeClassifier(),n_estimators=200,random_state=r).fit(Xtr,ytr).score(Xte,yte))
    rf=RandomForestClassifier(n_estimators=200,oob_score=True,random_state=r).fit(Xtr,ytr);out["Rừng ngẫu nhiên 200 cây"].append(rf.score(Xte,yte));oob.append(rf.oob_score_)
    out["Logistic (chuẩn hóa)"].append(make_pipeline(StandardScaler(),LogisticRegression(max_iter=2000)).fit(Xtr,ytr).score(Xte,yte))
for k,v in out.items(): print(f"{k:26s} {np.mean(v):.4f}±{np.std(v):.4f}")
print("RF OOB acc mean",np.mean(oob).round(4),"vs test",np.mean(out["Rừng ngẫu nhiên 200 cây"]).round(4),"mean |oob-test|",np.mean(np.abs(np.array(oob)-np.array(out["Rừng ngẫu nhiên 200 cây"]))).round(4),"time",round(time.time()-t0,1))

# ======================= f3.py =======================
import numpy as np, warnings
from collections import Counter
from sklearn.datasets import load_breast_cancer
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier, BaggingClassifier
from sklearn.model_selection import train_test_split, cross_val_score
warnings.filterwarnings("ignore")
D=load_breast_cancer();Xtr,Xte,ytr,yte=train_test_split(D.data,D.target,test_size=0.3,random_state=0,stratify=D.target)
# ---- OOB vs CV vs test (B=300)
rf=RandomForestClassifier(n_estimators=300,oob_score=True,random_state=0).fit(Xtr,ytr)
cv=cross_val_score(RandomForestClassifier(n_estimators=300,random_state=0),Xtr,ytr,cv=5)
print("OOB acc",round(rf.oob_score_,4),"5-fold CV",round(cv.mean(),4),"test",round(rf.score(Xte,yte),4))
# ---- hội tụ của OOB theo B
rfw=RandomForestClassifier(n_estimators=10,oob_score=True,warm_start=True,random_state=0);curve=[]
for B in [10,20,40,80,160,320,640]:
    rfw.set_params(n_estimators=B);rfw.fit(Xtr,ytr);curve.append((B,rfw.oob_score_,rfw.score(Xte,yte)));print("B",B,"OOB acc",round(rfw.oob_score_,4),"test",round(rfw.score(Xte,yte),4))
np.save("f3_oobcurve.npy",np.array(curve))
# ---- số cây mà mỗi mẫu là OOB
n=len(ytr);B=300;rng=np.random.default_rng(0);cnt=np.zeros(n)
for b in range(B):
    ix=rng.integers(0,n,n);m=np.ones(n,bool);m[ix]=False;cnt+=m
print("OOB trees per sample: mean",cnt.mean().round(1),"expected",round(B/np.e,1),"min",cnt.min(),"max",cnt.max(),"unique frac",1-cnt.mean()/B)
# ---- ảnh hưởng của max_features
def pair_corr(trees,X):
    P=np.array([t.predict_proba(X)[:,1] for t in trees]);C=np.corrcoef(P);iu=np.triu_indices(len(trees),1);v=C[iu];return np.nanmean(v)
rows=[]
for m in [1,2,3,5,8,12,20,30]:
    rc=[];oo=[];ta=[];dist=[];top=[];ind=[]
    for seed in range(5):
        f=RandomForestClassifier(n_estimators=200,max_features=m,oob_score=True,random_state=seed).fit(Xtr,ytr)
        rc.append(pair_corr(f.estimators_[:60],Xte));oo.append(f.oob_score_);ta.append(f.score(Xte,yte))
        roots=Counter(t.tree_.feature[0] for t in f.estimators_);dist.append(len(roots));top.append(max(roots.values())/200)
        ind.append(np.mean([t.score(Xte,yte) for t in f.estimators_]))
    rows.append((m,np.mean(rc),np.mean(oo),np.mean(ta),np.mean(dist),np.mean(top),np.mean(ind)));print("m",m,"corr",round(np.mean(rc),3),"OOB",round(np.mean(oo),4),"test",round(np.mean(ta),4),"distinct roots",np.mean(dist),"top root freq",round(np.mean(top),3),"single-tree acc",round(np.mean(ind),4))
np.save("f3_m.npy",np.array(rows))
print("default sqrt(30) =",int(np.sqrt(30)))

# ======================= f4.py =======================
import numpy as np, warnings
from sklearn.ensemble import RandomForestRegressor
from sklearn.tree import DecisionTreeRegressor
warnings.filterwarnings("ignore")
def f(X): return 10*np.sin(np.pi*X[:,0]*X[:,1])+20*(X[:,2]-0.5)**2+10*X[:,3]+5*X[:,4]
rng=np.random.default_rng(0);Xt=rng.uniform(0,1,(300,10));ft=f(Xt);sigma=1.0;n=200;R=60;B=60
res=[]
# cây đơn (không bootstrap)
S=np.zeros((R,300))
rs=np.random.default_rng(1);data=[]
for r in range(R):
    X=rs.uniform(0,1,(n,10));y=f(X)+sigma*rs.standard_normal(n);data.append((X,y))
for r,(X,y) in enumerate(data): S[r]=DecisionTreeRegressor(random_state=r).fit(X,y).predict(Xt)
b2=((S.mean(0)-ft)**2).mean();v=S.var(0).mean();print("cây đơn: bias2",round(b2,3),"var",round(v,3),"MSE(không nhiễu)",round(b2+v,3))
rows=[("cay",b2,v)]
for m in [1,2,3,5,7,10]:
    preds=np.zeros((R,B,300))
    for r,(X,y) in enumerate(data):
        rf=RandomForestRegressor(n_estimators=B,max_features=m,random_state=r).fit(X,y)
        preds[r]=np.array([t.predict(Xt) for t in rf.estimators_])
    forest=preds.mean(1);b2=((forest.mean(0)-ft)**2).mean();vf=forest.var(0).mean()
    bcond=preds.var(1,ddof=1).mean();a=vf-bcond/B;s2=a+bcond;rho=a/s2
    # sai số bình phương riêng của một cây trong rừng (không tính nhiễu)
    one=preds[:,0,:];b2one=((one.mean(0)-ft)**2).mean();vone=one.var(0).mean()
    print(f"m={m:2d} rừng B={B}: bias2={b2:.3f} var={vf:.3f} tổng={b2+vf:.3f} | một cây: bias2={b2one:.3f} var={vone:.3f} | sigma_f^2={s2:.3f} rho={rho:.3f}")
    res.append((m,b2,vf,s2,rho,b2one,vone))
np.save("f4.npy",np.array(res))
print("tồn tại:",rows[0])

# ======================= f5.py =======================
import numpy as np, warnings
from sklearn.ensemble import RandomForestClassifier
from sklearn.inspection import permutation_importance
from sklearn.datasets import load_breast_cancer
from sklearn.model_selection import train_test_split
from scipy.stats import binom
warnings.filterwarnings("ignore")
# ---- Condorcet
for p in (0.6,):
    print("Condorcet p=0.6:",[(B,round(binom.sf(B//2,B,p),4)) for B in (1,11,51,101,501)])
# ---- độc lập vs tương quan (beta-binomial xấp xỉ): mô phỏng với yếu tố chung
rng=np.random.default_rng(0)
def vote_acc(B,p,rho,trials=20000):
    # mô hình tương quan: với xác suất rho cả B mô hình cùng một kết quả Bernoulli(p); ngược lại độc lập
    common=rng.random(trials)<p;indep=rng.random((trials,B))<p;mix=rng.random(trials)<rho
    votes=np.where(mix[:,None],common[:,None],indep).sum(1);return (votes>B/2).mean()
print("tương quan (mô hình trộn): B=101,p=.6:",[(rho,round(vote_acc(101,0.6,rho),3)) for rho in (0,0.2,0.5,0.8)])
# ---- thiên vị MDI: synthetic
def make(n,rng):
    x1=rng.standard_normal(n);x2=rng.integers(0,2,n)
    logit=1.2*x1+1.0*(x2-0.5)*2
    y=(rng.random(n)<1/(1+np.exp(-logit))).astype(int)
    nb=rng.integers(0,2,n);nc=rng.integers(0,5,n);nn=rng.standard_normal(n)
    return np.c_[x1,x2,nb,nc,nn],y
names=["x1 (liên tục, có ích)","x2 (nhị phân, có ích)","nhiễu nhị phân","nhiễu 5 mức","nhiễu liên tục"]
mdi=np.zeros(5);pi=np.zeros(5);R=20
for r in range(R):
    rr=np.random.default_rng(r);X,y=make(500,rr);Xt,yt=make(2000,rr)
    rf=RandomForestClassifier(n_estimators=300,random_state=r).fit(X,y);mdi+=rf.feature_importances_
    pi+=permutation_importance(rf,Xt,yt,n_repeats=5,random_state=r).importances_mean
mdi/=R;pi/=R
for nm,a,b in zip(names,mdi,pi): print(f"{nm:24s} MDI={a:.3f}  hoán vị (giảm độ chính xác)={b:.4f}")
np.save("f5_syn.npy",np.c_[mdi,pi])
# ---- breast cancer
D=load_breast_cancer();Xtr,Xte,ytr,yte=train_test_split(D.data,D.target,test_size=0.3,random_state=0,stratify=D.target)
rf=RandomForestClassifier(n_estimators=500,oob_score=True,random_state=0).fit(Xtr,ytr)
imp=rf.feature_importances_;o=np.argsort(imp)[::-1][:8]
p=permutation_importance(rf,Xte,yte,n_repeats=30,random_state=0)
print("MDI top 8:",[(D.feature_names[i],round(imp[i],3)) for i in o])
o2=np.argsort(p.importances_mean)[::-1][:8]
print("hoán vị top 8:",[(D.feature_names[i],round(p.importances_mean[i],4),round(p.importances_std[i],4)) for i in o2])
grp=[i for i,nme in enumerate(D.feature_names) if any(k in nme for k in ("radius","perimeter","area"))]
print("nhóm radius/perimeter/area (",len(grp),"đặc trưng ): tổng MDI",round(imp[grp].sum(),3),"tổng hoán vị",round(p.importances_mean[grp].sum(),4))
C=np.corrcoef(Xtr[:,[D.feature_names.tolist().index(k) for k in ("mean radius","mean perimeter","mean area","worst radius","worst perimeter","worst area")]].T);print("corr group",np.round(C,3))
print("sum MDI top3",imp[o[:3]].sum().round(3),"permutation: top feature drop",p.importances_mean.max())
np.save("f5_bc.npy",np.c_[imp,p.importances_mean]);np.save("f5_bc_names.npy",D.feature_names)

# ======================= g1.py =======================
import numpy as np, warnings
from sklearn.ensemble import RandomForestClassifier
from sklearn.datasets import load_breast_cancer
from sklearn.model_selection import train_test_split
warnings.filterwarnings("ignore")
# bảng m (breast cancer)
r=np.load("f3_m.npy")
print("m, corr, OOB, test, distinct roots, top root freq, single-tree acc");[print(np.round(x,4)) for x in r]
# lật nhãn: dữ liệu như mục 5.1
rng=np.random.default_rng(3)
def data(n,rng):
    y=rng.integers(0,2,n);X=rng.standard_normal((n,2))*0.9+np.where(y[:,None]==1,[1.0,1.0],[-1.0,-1.0]);return X,y
Xtr,ytr=data(150,rng);Xte,yte=data(4000,rng)
a=RandomForestClassifier(n_estimators=200,random_state=0).fit(Xtr,ytr);base=a.predict(Xte);print("RF test acc",a.score(Xte,yte))
ch=[]
for i in range(len(ytr)):
    y3=ytr.copy();y3[i]=1-y3[i];b=RandomForestClassifier(n_estimators=200,random_state=0).fit(Xtr,y3);ch.append((b.predict(Xte)!=base).mean())
ch=np.array(ch)*100;print("RF flip: mean",ch.mean().round(3),"median",np.median(ch).round(3),"p95",np.quantile(ch,.95).round(3),"max",ch.max().round(3),"frac>0",(ch>0).mean().round(3))
# nhóm hoán vị trên breast cancer
D=load_breast_cancer();Xa,Xb,ya,yb=train_test_split(D.data,D.target,test_size=0.3,random_state=0,stratify=D.target)
rf=RandomForestClassifier(n_estimators=500,oob_score=True,random_state=0).fit(Xa,ya);base=rf.score(Xb,yb)
grp=[i for i,nm in enumerate(D.feature_names) if any(k in nm for k in ("radius","perimeter","area"))];print("group",len(grp),[D.feature_names[i] for i in grp][:3])
rr=np.random.default_rng(0);drops=[]
for _ in range(50):
    Xp=Xb.copy();perm=rr.permutation(len(Xb));Xp[:,grp]=Xb[perm][:,grp];drops.append(base-rf.score(Xp,yb))
print("test acc",round(base,4),"group joint permutation drop mean",round(np.mean(drops),4),"std",round(np.std(drops),4))
# so sánh: hoán vị từng cột trong nhóm (trung bình)
from sklearn.inspection import permutation_importance
p=permutation_importance(rf,Xb,yb,n_repeats=30,random_state=0);print("single-feature drops in group: mean",p.importances_mean[grp].mean().round(4),"sum",p.importances_mean[grp].sum().round(4))
