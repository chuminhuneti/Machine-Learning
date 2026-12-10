import numpy as np
from collections import Counter
from scipy.stats import beta
from sklearn.datasets import make_moons, load_breast_cancer
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import GridSearchCV, cross_val_score, train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.tree import DecisionTreeClassifier, DecisionTreeRegressor

# ---------- 1) Thiên lệch và phương sai của cây hồi quy một chiều, theo số lá tối đa T
def thien_lech_phuong_sai(Ts, n=100, sigma=0.3, R=400, seed=0):
    f = lambda x: np.sin(2 * np.pi * x)
    luoi = np.linspace(0.02, 0.98, 300)
    rng = np.random.default_rng(seed)
    P = {T: np.zeros((R, len(luoi))) for T in Ts}
    for r in range(R):                                   # R tập huấn luyện độc lập
        x = rng.uniform(0, 1, n); y = f(x) + sigma * rng.standard_normal(n)
        for T in Ts:
            P[T][r] = DecisionTreeRegressor(max_leaf_nodes=T, random_state=0).fit(x[:, None], y).predict(luoi[:, None])
    for T in Ts:
        tb = P[T].mean(axis=0)                           # kỳ vọng của dự đoán theo tập huấn luyện
        print(f"T={T:3d}  thiên lệch^2={((tb - f(luoi)) ** 2).mean():.4f}  phương sai={P[T].var(axis=0).mean():.4f}")

# ---------- 2) Cắt tỉa bi quan kiểu C4.5 áp lên cây nhị phân của scikit-learn
def can_tren(E, N, CF):
    return 1.0 if E >= N else float(beta.ppf(1 - CF, E + 1, N - E))

def tia_bi_quan(cay, CF=0.25):
    """Trả về mảng boolean: nút nào trở thành lá sau khi tỉa."""
    T = cay.tree_; n = T.n_node_samples.astype(float); dem = T.value[:, 0, :] * n[:, None]
    la = np.zeros(T.node_count, bool)
    def duyet(i):                                        # trả về lỗi ước lượng nhỏ nhất của cây con gốc i
        loi_la = n[i] * can_tren(n[i] - dem[i].max(), n[i], CF)
        if T.children_left[i] == -1: la[i] = True; return loi_la
        loi_con = duyet(T.children_left[i]) + duyet(T.children_right[i])
        if loi_la <= loi_con + 1e-9: la[i] = True; return loi_la
        return loi_con
    duyet(0); return la

def dem_la(cay, la):
    T = cay.tree_; dem, ngan_xep = 0, [0]
    while ngan_xep:
        i = ngan_xep.pop()
        if la[i] or T.children_left[i] == -1: dem += 1
        else: ngan_xep += [T.children_left[i], T.children_right[i]]
    return dem

def du_doan_sau_tia(cay, la, X):
    T = cay.tree_; kq = []
    for x in X:
        i = 0
        while not (la[i] or T.children_left[i] == -1):
            i = T.children_left[i] if x[T.feature[i]] <= T.threshold[i] else T.children_right[i]
        kq.append(T.value[i, 0].argmax())
    return np.array(kq)

# ---------- 3) So sánh các cách cắt tỉa, lặp 30 lần trên dữ liệu hai trăng có nhiễu
def so_sanh_cat_tia(R=30):
    kq = {}
    for r in range(R):
        Xtr, ytr = make_moons(200, noise=0.35, random_state=100 + r)
        Xte, yte = make_moons(2000, noise=0.35, random_state=1000 + r)
        day = DecisionTreeClassifier(random_state=0).fit(Xtr, ytr)
        kq.setdefault("không tỉa", []).append((day.get_n_leaves(), day.score(Xte, yte)))
        for CF in (0.5, 0.25, 0.1, 0.01):
            la = tia_bi_quan(day, CF)
            kq.setdefault(f"C4.5 bi quan, CF={CF}", []).append((dem_la(day, la), (du_doan_sau_tia(day, la, Xte) == yte).mean()))
        al = day.cost_complexity_pruning_path(Xtr, ytr).ccp_alphas[:-1]
        cv = [cross_val_score(DecisionTreeClassifier(random_state=0, ccp_alpha=a), Xtr, ytr, cv=5) for a in al]
        tb = np.array([c.mean() for c in cv]); se = np.array([c.std() / np.sqrt(5) for c in cv])
        k = tb.argmax(); k1 = max(i for i in range(len(al)) if tb[i] >= tb[k] - se[k])
        for ten, kk in (("CART ccp_alpha, CV tốt nhất", k), ("CART ccp_alpha, 1 sai số chuẩn", k1)):
            t = DecisionTreeClassifier(random_state=0, ccp_alpha=al[kk]).fit(Xtr, ytr)
            kq.setdefault(ten, []).append((t.get_n_leaves(), t.score(Xte, yte)))
        for ten, luoi in (("giới hạn trước: min_samples_leaf", {"min_samples_leaf": [1, 2, 3, 5, 8, 12, 20]}),
                          ("giới hạn trước: max_depth", {"max_depth": list(range(1, 11))})):
            g = GridSearchCV(DecisionTreeClassifier(random_state=0), luoi, cv=5).fit(Xtr, ytr)
            kq.setdefault(ten + " (CV)", []).append((g.best_estimator_.get_n_leaves(), g.best_estimator_.score(Xte, yte)))
    for ten, v in kq.items():
        v = np.array(v)
        print(f"{ten:38s} số lá {v[:, 0].mean():5.1f}±{v[:, 0].std():4.1f}   độ chính xác kiểm tra {v[:, 1].mean():.4f}±{v[:, 1].std():.4f}")

# ---------- 4) Độ bất ổn: bootstrap trên bộ dữ liệu ung thư vú
def do_bat_on(B=300, seed=1):
    D = load_breast_cancer()
    Xtr, Xte, ytr, yte = train_test_split(D.data, D.target, test_size=0.3, random_state=0, stratify=D.target)
    sc = StandardScaler().fit(Xtr); rng = np.random.default_rng(seed)
    goc, pc, pl = [], [], []
    for _ in range(B):
        ix = rng.integers(0, len(ytr), len(ytr))
        t = DecisionTreeClassifier(random_state=0).fit(Xtr[ix], ytr[ix]); goc.append(t.tree_.feature[0]); pc.append(t.predict_proba(Xte)[:, 1])
        l = LogisticRegression(max_iter=2000).fit(sc.transform(Xtr[ix]), ytr[ix]); pl.append(l.predict_proba(sc.transform(Xte))[:, 1])
    print("đặc trưng ở nút gốc của", B, "cây bootstrap:")
    for k, v in Counter(goc).most_common(): print(f"   {D.feature_names[k]:22s} {v / B:.3f}")
    pc, pl = np.array(pc), np.array(pl)
    print("phương sai trung bình của P(y=1):  cây", round(pc.var(axis=0).mean(), 4), "  Logistic", round(pl.var(axis=0).mean(), 4))
    def bat_dong(P):                                     # tỉ lệ điểm kiểm tra mà hai mô hình bootstrap ngẫu nhiên dự đoán khác nhau
        r = np.random.default_rng(0); d = []
        for _ in range(2000):
            i, j = r.integers(0, len(P), 2)
            if i != j: d.append(((P[i] > 0.5) != (P[j] > 0.5)).mean())
        return np.mean(d)
    print("độ bất đồng giữa hai mô hình bootstrap:  cây", round(bat_dong(pc), 4), "  Logistic", round(bat_dong(pl), 4))

def bat_on_iris(B=500, seed=0):
    from sklearn.datasets import load_iris
    I = load_iris(); Xtr, _, ytr, _ = train_test_split(I.data, I.target, test_size=0.3, random_state=0, stratify=I.target)
    rng = np.random.default_rng(seed); goc = []
    for _ in range(B):
        ix = rng.integers(0, len(ytr), len(ytr))
        t = DecisionTreeClassifier(max_depth=2, random_state=0).fit(Xtr[ix], ytr[ix]); goc.append((t.tree_.feature[0], round(float(t.tree_.threshold[0]), 2)))
    dt = Counter(f for f, _ in goc)
    print("Iris: tỉ lệ cây chọn", I.feature_names[3], "ở gốc:", dt[3] / B)
    print("Iris: các ngưỡng ở gốc phổ biến nhất:", [(I.feature_names[f][:12], th, round(c / B, 3)) for (f, th), c in Counter(goc).most_common(4)])

if __name__ == "__main__":
    print("--- 1) thiên lệch và phương sai"); thien_lech_phuong_sai([2, 4, 8, 15, 30, 50])
    print("\n--- 3) so sánh các cách cắt tỉa (30 lần lặp)"); so_sanh_cat_tia()
    print("\n--- 4) độ bất ổn"); do_bat_on(); bat_on_iris()
