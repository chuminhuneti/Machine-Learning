"""Các thí nghiệm của mục 7 (mỗi phần đã chạy riêng; chạy lần lượt từ trên xuống, thời gian tổng cỡ vài phút, riêng phần so sánh tốc độ cần cài xgboost và lightgbm)."""

# ======================= h1.py =======================
import numpy as np, warnings
from sklearn.ensemble import GradientBoostingRegressor, RandomForestRegressor
from sklearn.tree import DecisionTreeRegressor
warnings.filterwarnings("ignore")
f=lambda x:np.sin(2*np.pi*x);sigma=0.3;n=100;R=100;grid=np.linspace(0.02,0.98,300)
rng=np.random.default_rng(0)
Ms=[1,5,20,100,300];res={}
stump=np.zeros((R,300));deep=np.zeros((R,300));rf=np.zeros((R,300));bst={M:np.zeros((R,300)) for M in Ms}
bst3={M:np.zeros((R,300)) for M in Ms}
for r in range(R):
    x=rng.uniform(0,1,n);y=f(x)+sigma*rng.standard_normal(n);X=x[:,None];G=grid[:,None]
    stump[r]=DecisionTreeRegressor(max_depth=1,random_state=0).fit(X,y).predict(G)
    deep[r]=DecisionTreeRegressor(random_state=0).fit(X,y).predict(G)
    rf[r]=RandomForestRegressor(n_estimators=100,max_features=1.0,random_state=r).fit(X,y).predict(G)
    gb=GradientBoostingRegressor(n_estimators=300,max_depth=1,learning_rate=0.1,random_state=0).fit(X,y)
    for M,p in zip(range(1,301),gb.staged_predict(G)):
        if M in bst: bst[M][r]=p
    gb3=GradientBoostingRegressor(n_estimators=300,max_depth=3,learning_rate=0.1,random_state=0).fit(X,y)
    for M,p in zip(range(1,301),gb3.staged_predict(G)):
        if M in bst3: bst3[M][r]=p
def bv(P): return ((P.mean(0)-f(grid))**2).mean(),P.var(0).mean()
rows=[("một gốc (độ sâu 1)",)+bv(stump),("một cây mọc đầy",)+bv(deep),("rừng 100 cây",)+bv(rf)]
for M in Ms: rows.append((f"boosting gốc, M={M}",)+bv(bst[M]))
for M in Ms: rows.append((f"boosting độ sâu 3, M={M}",)+bv(bst3[M]))
for nm,b,v in rows: print(f"{nm:28s} bias2={b:.4f} var={v:.4f} tổng={b+v:.4f}")
np.save("h1.npy",np.array([(b,v) for _,b,v in rows]))

# ======================= h3.py =======================
import numpy as np, warnings
from sklearn.datasets import make_friedman1
from sklearn.ensemble import GradientBoostingRegressor, RandomForestRegressor
from sklearn.linear_model import LinearRegression
warnings.filterwarnings("ignore")
REP=10;Mmax=1500
def run(params,Mmax,rep=REP):
    curves=[]
    for r in range(rep):
        X,y=make_friedman1(n_samples=5500,n_features=10,noise=1.0,random_state=r);Xtr,ytr,Xte,yte=X[:500],y[:500],X[500:],y[500:]
        gb=GradientBoostingRegressor(n_estimators=Mmax,random_state=r,**params).fit(Xtr,ytr)
        curves.append([np.mean((p-yte)**2) for p in gb.staged_predict(Xte)])
    return np.mean(curves,0)
out={}
for nu in [1.0,0.3,0.1,0.03,0.01]:
    c=run(dict(learning_rate=nu,max_depth=3),Mmax);out[("nu",nu)]=c;k=c.argmin();print(f"nu={nu:5.2f} depth3: best M={k+1:4d} test MSE={c[k]:.3f}  MSE at M=100:{c[99]:.3f} M=500:{c[499]:.3f} M=1500:{c[-1]:.3f}")
for d in [1,2,3,5,8]:
    c=run(dict(learning_rate=0.1,max_depth=d),800);out[("d",d)]=c;k=c.argmin();print(f"depth={d} nu=0.1: best M={k+1:4d} test MSE={c[k]:.3f}  MSE at M=800:{c[-1]:.3f}")
c=run(dict(learning_rate=0.1,max_depth=3,subsample=0.5),800);out[("sub",0.5)]=c;k=c.argmin();print(f"subsample .5: best M={k+1} MSE={c[k]:.3f} at 800 {c[-1]:.3f}")
# RF và tuyến tính để so
rfm=[];lin=[]
for r in range(REP):
    X,y=make_friedman1(n_samples=5500,n_features=10,noise=1.0,random_state=r);Xtr,ytr,Xte,yte=X[:500],y[:500],X[500:],y[500:]
    rfm.append(np.mean((RandomForestRegressor(300,max_features=0.5,random_state=r).fit(Xtr,ytr).predict(Xte)-yte)**2));lin.append(np.mean((LinearRegression().fit(Xtr,ytr).predict(Xte)-yte)**2))
print("RF test MSE",np.mean(rfm).round(3),"linear",np.mean(lin).round(3),"noise var = 1")
np.save("h3_curves.npy",out,allow_pickle=True)

# ======================= h8.py =======================
import numpy as np, warnings, time
from tang_cuong import *
from sklearn.datasets import make_moons, load_breast_cancer
from sklearn.ensemble import AdaBoostClassifier, GradientBoostingClassifier, RandomForestClassifier, HistGradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import train_test_split
warnings.filterwarnings("ignore")
# ---- AdaBoost trên moons: sai số huấn luyện, giới hạn tích Z
Xm,ym=make_moons(300,noise=0.3,random_state=0);Xt,yt=make_moons(4000,noise=0.3,random_state=1)
a=AdaBoost(300,1).fit(Xm,ym)
for M in (1,5,10,50,100,300):
    F=sum(al*t.predict(Xm) for al,t in zip(a.alpha[:M],a.cay[:M]));trerr=(np.sign(F)!=np.where(ym==1,1,-1)).mean();Ft=sum(al*t.predict(Xt) for al,t in zip(a.alpha[:M],a.cay[:M]))
    print(f"M={M:3d} train err={trerr:.4f} prod Z={np.prod(a.Z[:M]):.4f} test acc={(np.sign(Ft)==np.where(yt==1,1,-1)).mean():.4f}")
np.save("h8_ada.npy",np.array([(M,(np.sign(sum(al*t.predict(Xm) for al,t in zip(a.alpha[:M],a.cay[:M])))!=np.where(ym==1,1,-1)).mean(),np.prod(a.Z[:M])) for M in range(1,301)]))
# trọng số cuối cùng tập trung ở đâu
w=a.w_lich_su[100];srt=np.sort(w)[::-1];print("M=100: top 10% mẫu giữ",srt[:30].sum().round(3),"tổng trọng số; max/min",(w.max()/w.min()).round(1))
# ---- nhạy với nhãn nhiễu: lật tỉ lệ q nhãn huấn luyện
rows={}
for q in (0.0,0.05,0.1,0.2):
    acc={"AdaBoost (gốc, 200 vòng)":[],"Tăng cường gradient (độ sâu 3, ν=0,1, 200 cây)":[],"Rừng ngẫu nhiên 200 cây":[]}
    for r in range(20):
        X,y=make_moons(300,noise=0.25,random_state=100+r);Xte,yte=make_moons(3000,noise=0.25,random_state=1000+r)
        rr=np.random.default_rng(r);flip=rr.random(len(y))<q;yn=np.where(flip,1-y,y)
        acc["AdaBoost (gốc, 200 vòng)"].append(AdaBoostClassifier(n_estimators=200,random_state=0).fit(X,yn).score(Xte,yte))
        acc["Tăng cường gradient (độ sâu 3, ν=0,1, 200 cây)"].append(GradientBoostingClassifier(n_estimators=200,max_depth=3,learning_rate=0.1,random_state=0).fit(X,yn).score(Xte,yte))
        acc["Rừng ngẫu nhiên 200 cây"].append(RandomForestClassifier(200,random_state=0).fit(X,yn).score(Xte,yte))
    print("flip q=",q,{k:round(np.mean(v),4) for k,v in acc.items()})
    rows[q]={k:(np.mean(v),np.std(v)) for k,v in acc.items()}
# ---- breast cancer 30 lần chia
D=load_breast_cancer();out={k:[] for k in ["Rừng ngẫu nhiên 200 cây","AdaBoost (gốc, 200 vòng)","Tăng cường gradient (độ sâu 3, ν=0,1, 200 cây)","HistGradientBoosting (mặc định)","Logistic (chuẩn hóa)"]}
t0=time.time()
for r in range(30):
    Xtr,Xte,ytr,yte=train_test_split(D.data,D.target,test_size=0.3,random_state=r,stratify=D.target)
    out["Rừng ngẫu nhiên 200 cây"].append(RandomForestClassifier(200,random_state=r).fit(Xtr,ytr).score(Xte,yte))
    out["AdaBoost (gốc, 200 vòng)"].append(AdaBoostClassifier(n_estimators=200,random_state=r).fit(Xtr,ytr).score(Xte,yte))
    out["Tăng cường gradient (độ sâu 3, ν=0,1, 200 cây)"].append(GradientBoostingClassifier(n_estimators=200,max_depth=3,learning_rate=0.1,random_state=r).fit(Xtr,ytr).score(Xte,yte))
    out["HistGradientBoosting (mặc định)"].append(HistGradientBoostingClassifier(random_state=r).fit(Xtr,ytr).score(Xte,yte))
    out["Logistic (chuẩn hóa)"].append(make_pipeline(StandardScaler(),LogisticRegression(max_iter=2000)).fit(Xtr,ytr).score(Xte,yte))
for k,v in out.items(): print(f"{k:50s} {np.mean(v):.4f}±{np.std(v):.4f}")
print("time",round(time.time()-t0,1))

# ======================= h9.py =======================
import numpy as np, warnings, time
from sklearn.datasets import make_moons, make_friedman1, make_classification
from sklearn.ensemble import AdaBoostClassifier, GradientBoostingClassifier, RandomForestClassifier, GradientBoostingRegressor, HistGradientBoostingRegressor
from sklearn.tree import DecisionTreeClassifier
warnings.filterwarnings("ignore")
# ---- tách yếu tố độ sâu: nhãn nhiễu
names=["AdaBoost, gốc (độ sâu 1)","AdaBoost, độ sâu 3","GB, gốc (độ sâu 1)","GB, độ sâu 3","Rừng ngẫu nhiên"]
for q in (0.0,0.1,0.2):
    acc={k:[] for k in names}
    for r in range(20):
        X,y=make_moons(300,noise=0.25,random_state=100+r);Xte,yte=make_moons(3000,noise=0.25,random_state=1000+r)
        rr=np.random.default_rng(r);yn=np.where(rr.random(len(y))<q,1-y,y)
        acc[names[0]].append(AdaBoostClassifier(DecisionTreeClassifier(max_depth=1),n_estimators=200,random_state=0).fit(X,yn).score(Xte,yte))
        acc[names[1]].append(AdaBoostClassifier(DecisionTreeClassifier(max_depth=3),n_estimators=200,random_state=0).fit(X,yn).score(Xte,yte))
        acc[names[2]].append(GradientBoostingClassifier(n_estimators=200,max_depth=1,learning_rate=0.1,random_state=0).fit(X,yn).score(Xte,yte))
        acc[names[3]].append(GradientBoostingClassifier(n_estimators=200,max_depth=3,learning_rate=0.1,random_state=0).fit(X,yn).score(Xte,yte))
        acc[names[4]].append(RandomForestClassifier(200,random_state=0).fit(X,yn).score(Xte,yte))
    print("q",q,{k:round(float(np.mean(v)),4) for k,v in acc.items()})
# ---- tốc độ: Friedman n=100k
import xgboost as xgb, lightgbm as lgb
X,y=make_friedman1(n_samples=120000,n_features=10,noise=1.0,random_state=0);Xtr,ytr,Xte,yte=X[:100000],y[:100000],X[100000:],y[100000:]
res=[]
def timeit(name,mk):
    t0=time.time();m=mk().fit(Xtr,ytr);dt=time.time()-t0;mse=np.mean((m.predict(Xte)-yte)**2);res.append((name,dt,mse));print(f"{name:40s} thời gian huấn luyện {dt:6.1f}s  MSE kiểm tra {mse:.3f}")
timeit("sklearn GradientBoostingRegressor",lambda:GradientBoostingRegressor(n_estimators=200,max_depth=4,learning_rate=0.1,random_state=0))
timeit("sklearn HistGradientBoostingRegressor",lambda:HistGradientBoostingRegressor(max_iter=200,max_depth=4,learning_rate=0.1,early_stopping=False,random_state=0))
timeit("XGBoost (hist)",lambda:xgb.XGBRegressor(n_estimators=200,max_depth=4,learning_rate=0.1,tree_method="hist",random_state=0,n_jobs=-1))
timeit("LightGBM",lambda:lgb.LGBMRegressor(n_estimators=200,max_depth=4,num_leaves=15,learning_rate=0.1,random_state=0,verbose=-1,n_jobs=-1))
import os;print("cpus",os.cpu_count())

# ======================= h10.py =======================
import numpy as np, warnings
import xgboost as xgb
from tang_cuong import *
warnings.filterwarnings("ignore")
# --- ví dụ XGBoost 4 điểm
X=np.array([[1.],[2.],[3.],[4.]]);y=np.array([3.,1.,-1.,-3.])
m=xgb.XGBRegressor(n_estimators=1,max_depth=1,learning_rate=1.0,reg_lambda=1.0,base_score=0.0,gamma=0.0,min_child_weight=0.0,tree_method="exact").fit(X,y)
print("xgb pred",m.predict(X))
m0=xgb.XGBRegressor(n_estimators=1,max_depth=1,learning_rate=1.0,reg_lambda=0.0,base_score=0.0,min_child_weight=0.0,tree_method="exact").fit(X,y);print("xgb lambda=0 pred",m0.predict(X))
for lam in (1.0,):
    # gain tay
    G=np.array([-4,4.]);H=np.array([2,2.]);print("gain",0.5*((G**2/(H+lam)).sum()-(G.sum()**2)/(H.sum()+lam)))
# --- ví dụ AdaBoost 10 điểm bằng lớp AdaBoost tự viết
x=np.arange(1,11.0);yy=np.array([1,1,1,-1,-1,-1,1,1,1,-1]);y01=(yy==1).astype(int)
a=AdaBoost(3,1).fit(x[:,None],y01)
np.set_printoptions(precision=4,suppress=True)
for m_,(t,al,Z) in enumerate(zip(a.cay,a.alpha,a.Z),1):
    th=t.tree_.threshold[0];left=t.tree_.value[1,0].argmax();print(f"round {m_}: thr {th} left-class-index {t.classes_[left]} alpha {al:.4f} Z {Z:.4f} eps {0.5*(1-np.exp(-0)) if False else ''}")
    print("  w after:",a.w_lich_su[m_])
F=a.diem(x[:,None]);print("F",F,"sign ok",(np.sign(F)==yy).all(),"mean exp loss",np.mean(np.exp(-yy*F)),"prod Z",np.prod(a.Z))
# eps từng vòng từ w_lich_su
for m_,t in enumerate(a.cay):
    w=a.w_lich_su[m_];d=t.predict(x[:,None]);yy2=yy;print("eps",m_+1,w[d!=yy2].sum().round(4),"weighted error after update",a.w_lich_su[m_+1][d!=yy2].sum().round(4))
# --- vòng: loss/accuracy 9 sinh viên
g=np.arange(1,10.);c=["thấp","vừa","thấp","vừa","vừa","thấp","cao","vừa","cao"];ys=np.array([0,0,0,2,1,1,2,1,2])
Xs=np.c_[g,[ci=="thấp" for ci in c],[ci=="vừa" for ci in c],[ci=="cao" for ci in c]].astype(float)
curves={}
for nu in (1.0,0.3,0.1):
    L=[];A=[]
    for M in range(0,31):
        if M==0: P=np.full((9,3),1/3)
        else: P=TangCuongGradient(so_cay=M,toc_do=nu,do_sau=1).fit(Xs,ys).predict_proba(Xs)
        L.append(-np.log(P[np.arange(9),ys]).mean());A.append((P.argmax(1)==ys).mean())
    curves[nu]=(L,A);print("nu",nu,"loss M=1,2,3,5,10,20,30",[round(L[i],4) for i in (1,2,3,5,10,20,30)],"acc",[round(A[i],3) for i in (1,2,3,5,10,20,30)])
np.save("h10_curves.npy",curves,allow_pickle=True)
# --- dừng sớm trên Friedman1
from sklearn.datasets import make_friedman1
Xf,yf=make_friedman1(5600,noise=1.0,random_state=0);Xtr,ytr,Xva,yva,Xte,yte=Xf[:400],yf[:400],Xf[400:500],yf[400:500],Xf[500:],yf[500:]
mm=TangCuongGradient("hoi_quy",so_cay=1000,toc_do=0.1,do_sau=2).fit(Xtr,ytr,Xva,yva,dung_som=30)
best=int(np.argmin(mm.mat_mat_val))+1;print("early stop: rounds trained",len(mm.vong),"best M by val",best,"val MSE",round(min(mm.mat_mat_val),3),"test MSE at best",round(np.mean((mm.predict(Xte,best)-yte)**2),3),"test at stop",round(np.mean((mm.predict(Xte)-yte)**2),3))
full=TangCuongGradient("hoi_quy",so_cay=1000,toc_do=0.1,do_sau=2).fit(Xtr,ytr);print("no early stop M=1000 test MSE",round(np.mean((full.predict(Xte)-yte)**2),3),"best test over M",min(np.mean((full.predict(Xte,M)-yte)**2) for M in range(1,1001,10)).round(3))
