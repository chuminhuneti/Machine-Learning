# -*- coding: utf-8 -*-
"""
BÀI 1. GIỚI THIỆU VỀ HỌC MÁY - Mã Python minh họa

Cách chạy:
    pip install numpy pandas matplotlib scikit-learn
    python bai1_gioi_thieu_hoc_may.py            # chạy tất cả các mục
    python bai1_gioi_thieu_hoc_may.py 4 5        # chỉ chạy mục 4 và 5
    python bai1_gioi_thieu_hoc_may.py --show     # hiện cửa sổ đồ thị (mặc định chỉ lưu ảnh)

Các hình được lưu trong thư mục "hinh_bai1/".

Các mục:
    1  Lập trình truyền thống và học máy; học là lặp (Hình 1.2)
    2  Dữ liệu, ma trận X, chuẩn hóa, one-hot, chia tập, rò rỉ dữ liệu
    3  Các dạng bài toán (Hình 3.1, 3.2)
    4  Khung huấn luyện: hàm mất mát, hạ gradient, momentum, vòng lặp
    5  Quá khớp, thiên lệch/phương sai, kiểm định chéo, điều chuẩn, thang đo
    6  Quy trình thực hành với dữ liệu giá nhà (scikit-learn)
"""
import sys
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib

SHOW = "--show" in sys.argv
if not SHOW:
    matplotlib.use("Agg")          # không cần màn hình
import matplotlib.pyplot as plt

from sklearn.cluster import KMeans
from sklearn.datasets import make_blobs, make_circles
from sklearn.decomposition import PCA
from sklearn.dummy import DummyClassifier, DummyRegressor
from sklearn.feature_selection import SelectKBest, f_classif
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LinearRegression, LogisticRegression, Ridge
from sklearn.metrics import (accuracy_score, confusion_matrix, f1_score,
                             mean_absolute_error, mean_squared_error,
                             precision_score, r2_score, recall_score)
from sklearn.model_selection import (GridSearchCV, KFold, cross_val_score,
                                     learning_curve, train_test_split)
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import (MinMaxScaler, OneHotEncoder,
                                   PolynomialFeatures, StandardScaler)

warnings.filterwarnings("ignore")
plt.rcParams.update({"figure.dpi": 110, "axes.grid": True, "grid.alpha": 0.3,
                     "axes.spines.top": False, "axes.spines.right": False})
np.set_printoptions(suppress=True, precision=3)
pd.set_option("display.width", 120)

OUT = Path("hinh_bai1")
OUT.mkdir(exist_ok=True)


def tieu_de(s):
    print("\n" + "=" * 78 + f"\n{s}\n" + "=" * 78)


def luu(ten):
    plt.tight_layout()
    plt.savefig(OUT / f"{ten}.png")
    print(f"  [đã lưu hình: {OUT / (ten + '.png')}]")
    if SHOW:
        plt.show()
    plt.close()


# ============================================================ MỤC 1
def muc1():
    tieu_de("MỤC 1. Lập trình truyền thống và học máy")

    # --- Cách 1: người viết luật (tiền điện theo bậc giá, đơn giá giả định)
    def tien_dien(kwh):
        bac = [(50, 1.8), (50, 2.0), (100, 2.5), (100, 3.0), (100, 3.4), (float("inf"), 3.6)]
        tong, con = 0.0, kwh
        for so, gia in bac:
            dung = min(con, so)
            tong += dung * gia
            con -= dung
            if con <= 0:
                break
        return tong

    print("Luật rõ ràng -> tự viết hàm. Tiền điện 120 kWh =", tien_dien(120), "nghìn đồng")

    # --- Cách 2: học máy. Dữ liệu giả lập 400 sinh viên
    rng = np.random.default_rng(0)
    n = 400
    gio = rng.uniform(0, 15, n)
    chuyen_can = rng.uniform(40, 100, n)
    giua_ky = np.clip(rng.normal(6, 1.8, n), 0, 10)
    z = 0.35 * gio + 0.04 * (chuyen_can - 70) + 0.9 * (giua_ky - 5) - 1.0
    dau = (rng.uniform(size=n) < 1 / (1 + np.exp(-z))).astype(int)

    X = np.column_stack([gio, chuyen_can, giua_ky])
    X_tr, X_te, y_tr, y_te = train_test_split(X, dau, test_size=0.3, random_state=0)
    luat_tay = ((X_te[:, 0] >= 5) & (X_te[:, 2] >= 5)).astype(int)
    mh = make_pipeline(StandardScaler(), LogisticRegression()).fit(X_tr, y_tr)

    print("\nDự đoán đậu/rớt:")
    print("  Luật viết tay (giờ>=5 và giữa kỳ>=5):", round(accuracy_score(y_te, luat_tay), 3))
    print("  Mô hình tự học trọng số w từ dữ liệu :", round(accuracy_score(y_te, mh.predict(X_te)), 3))
    print("  Trọng số học được:", dict(zip(["giờ tự học", "đi học", "giữa kỳ"],
                                           mh[-1].coef_[0].round(2).tolist())))

    # --- Hình 1.2: học là lặp, đo trên dữ liệu mới
    rng = np.random.default_rng(2)

    def sinh(k):
        x = rng.uniform(-1, 1, k)
        return x, np.sin(3 * x) + rng.normal(0, 0.2, k)

    x_tr, y_tr = sinh(10)
    x_moi, y_moi = sinh(300)
    pf = PolynomialFeatures(9, include_bias=False)
    P = pf.fit_transform(x_tr[:, None])
    sc = StandardScaler().fit(P)
    Z_tr = np.c_[np.ones(10), sc.transform(P)]
    Z_moi = np.c_[np.ones(300), sc.transform(pf.transform(x_moi[:, None]))]
    w, eta = np.zeros(10), 0.02
    r_tr, r_moi = [], []
    for _ in range(20000):
        w -= eta * 2 * Z_tr.T @ (Z_tr @ w - y_tr) / 10
        r_tr.append(r2_score(y_tr, Z_tr @ w))
        r_moi.append(r2_score(y_moi, Z_moi @ w))
    k = int(np.argmax(r_moi))
    print(f"\nHình 1.2: R² trên dữ liệu mới cao nhất = {r_moi[k]:.3f} ở lần lặp {k + 1}, "
          f"cuối cùng còn {r_moi[-1]:.3f} (R² huấn luyện = {r_tr[-1]:.3f}) -> quá khớp")
    plt.figure(figsize=(7, 3.8))
    plt.semilogx(range(1, 20001), r_tr, label="Huấn luyện (10 mẫu)")
    plt.semilogx(range(1, 20001), r_moi, label="Dữ liệu mới (300 mẫu)")
    plt.axvline(k + 1, ls="--", c="gray")
    plt.ylim(-0.5, 1.05)
    plt.xlabel("Số lần lặp"); plt.ylabel("R²"); plt.legend()
    plt.title("Hiệu quả P theo số lần lặp")
    luu("hinh_1_2_hoc_la_lap")


# ============================================================ MỤC 2
def muc2():
    tieu_de("MỤC 2. Dữ liệu và cách biểu diễn dữ liệu")

    nha = pd.DataFrame({"dien_tich": [45, 60, 80, 120], "phong_ngu": [1, 2, 3, 4],
                        "cach_tt": [8, 5, 3, 2], "gia": [1.9, 3.2, 5.1, 9.0]})
    print("Bảng 1.4:\n", nha, sep="")
    X = np.column_stack([np.ones(4), nha[["dien_tich", "phong_ngu", "cach_tt"]].to_numpy(float)])
    y = nha[["gia"]].to_numpy()
    w = np.array([[0.5], [0.06], [0.3], [-0.1]])
    print("\nMa trận X (có cột 1), kích thước", X.shape, ":\n", X)
    print("ŷ = Xw có kích thước", (X @ w).shape, "->", (X @ w).ravel().round(2), "| y thật:", y.ravel())

    # Giá trị thiếu và ngoại lệ
    s = pd.Series([45, 60, 80, 120, 5000, np.nan, 70, 95])
    q1, q3 = s.quantile([.25, .75])
    iqr = q3 - q1
    lo, hi = q1 - 1.5 * iqr, q3 + 1.5 * iqr
    print(f"\nTrung bình {s.mean():.1f} (bị kéo lệch) | trung vị {s.median()} | ngưỡng IQR [{lo:.1f}; {hi:.1f}]")
    print("Giá trị đáng ngờ:", s[(s < lo) | (s > hi)].tolist())

    # Chuẩn hóa (Bảng 2.5)
    dt = np.array([45, 60, 80, 120.])
    mu, sg = dt.mean(), dt.std()
    print(f"\nBảng 2.5: mu={mu:.2f}, sigma={sg:.2f}")
    print(pd.DataFrame({"dien_tich": dt, "z-score": (dt - mu) / sg,
                        "min-max": (dt - dt.min()) / (dt.max() - dt.min())}).round(2))
    assert np.allclose(StandardScaler().fit_transform(dt[:, None]).ravel(), (dt - mu) / sg)
    assert np.allclose(MinMaxScaler().fit_transform(dt[:, None]).ravel(), (dt - dt.min()) / np.ptp(dt))

    # One-hot
    quan = pd.DataFrame({"quan": list("ABCAC")})
    enc = OneHotEncoder(drop="first", sparse_output=False)
    print("\nOne-hot (bỏ 1 cột):\n", pd.DataFrame(enc.fit_transform(quan).astype(int),
                                                  columns=enc.get_feature_names_out()))

    # Chia 60/20/20 và rò rỉ dữ liệu
    idx = np.arange(100)
    tv, te = train_test_split(idx, test_size=0.2, random_state=42)
    tr, va = train_test_split(tv, test_size=0.25, random_state=42)
    print("\nChia huấn luyện/xác thực/kiểm tra:", len(tr), len(va), len(te))

    rng = np.random.default_rng(0)
    Xr, yr = rng.normal(size=(60, 2000)), rng.integers(0, 2, 60)   # nhãn ngẫu nhiên
    Xs = SelectKBest(f_classif, k=20).fit_transform(Xr, yr)         # SAI: chọn trên toàn bộ dữ liệu
    a, b, ya, yb = train_test_split(Xs, yr, test_size=0.3, random_state=0)
    sai = LogisticRegression().fit(a, ya).score(b, yb)
    a, b, ya, yb = train_test_split(Xr, yr, test_size=0.3, random_state=0)
    dung = make_pipeline(SelectKBest(f_classif, k=20), LogisticRegression()).fit(a, ya).score(b, yb)
    print(f"Rò rỉ dữ liệu: độ chính xác khi làm sai = {sai:.2f} (giả tạo); khi làm đúng = {dung:.2f} (~0,5 vì nhãn ngẫu nhiên)")


# ============================================================ MỤC 3
def muc3():
    tieu_de("MỤC 3. Các dạng bài toán")
    rng = np.random.default_rng(0)
    fig, ax = plt.subplots(1, 4, figsize=(17, 3.8))

    x = rng.uniform(0, 10, 40); y = 1.5 * x + 2 + rng.normal(0, 2, 40)
    reg = LinearRegression().fit(x[:, None], y)
    xx = np.linspace(0, 10, 50)
    ax[0].scatter(x, y, s=18); ax[0].plot(xx, reg.predict(xx[:, None]), "r"); ax[0].set_title("(a) Hồi quy")

    Xb, yb = make_blobs(80, centers=[(-1.5, -1.5), (1.5, 1.5)], cluster_std=1.1, random_state=1)
    clf = LogisticRegression().fit(Xb, yb)
    ax[1].scatter(*Xb[yb == 0].T, marker="s", c="tab:red", s=18)
    ax[1].scatter(*Xb[yb == 1].T, marker="o", c="tab:blue", s=18)
    u = np.linspace(-4, 4, 50)
    ax[1].plot(u, -(clf.intercept_[0] + clf.coef_[0, 0] * u) / clf.coef_[0, 1], "k--")
    ax[1].set_ylim(-4, 4); ax[1].set_title("(b) Phân loại nhị phân")

    Xc, _ = make_blobs(120, centers=3, cluster_std=0.8, random_state=2)
    km = KMeans(3, n_init=10, random_state=0).fit(Xc)
    ax[2].scatter(*Xc.T, c=km.labels_, s=18)
    ax[2].scatter(*km.cluster_centers_.T, marker="x", c="k", s=90, linewidths=2)
    ax[2].set_title("(c) Gom cụm (K-means)")

    Xd = rng.multivariate_normal([0, 0], [[3, 2.2], [2.2, 2]], 80)
    pca = PCA(1).fit(Xd)
    pr = pca.inverse_transform(pca.transform(Xd))
    ax[3].scatter(*Xd.T, s=18, alpha=.5); ax[3].scatter(*pr.T, s=14, c="r")
    ax[3].set_aspect("equal"); ax[3].set_title("(d) Giảm chiều (PCA)")
    print("PCA: tỷ lệ phương sai giữ lại bởi 1 thành phần =", pca.explained_variance_ratio_.round(3))
    luu("hinh_3_1_bon_dang_bai_toan")

    # Hình 3.2: tuyến tính và phi tuyến
    def ve(a, m, X, y, ten):
        g1, g2 = np.meshgrid(np.linspace(X[:, 0].min() - .5, X[:, 0].max() + .5, 200),
                             np.linspace(X[:, 1].min() - .5, X[:, 1].max() + .5, 200))
        z = m.predict(np.c_[g1.ravel(), g2.ravel()]).reshape(g1.shape)
        a.contour(g1, g2, z, levels=[0.5], colors="k", linestyles="--")
        a.scatter(*X[y == 0].T, marker="s", c="tab:red", s=18)
        a.scatter(*X[y == 1].T, marker="o", c="tab:blue", s=18)
        a.set_title(ten)

    fig, ax = plt.subplots(1, 2, figsize=(10, 4))
    X1, y1 = make_blobs(80, centers=[(-1.5, -1.5), (1.5, 1.5)], cluster_std=1.0, random_state=1)
    ve(ax[0], LogisticRegression().fit(X1, y1), X1, y1, "Tuyến tính")
    X2, y2 = make_circles(150, noise=0.08, factor=0.4, random_state=0)
    ve(ax[1], KNeighborsClassifier(7).fit(X2, y2), X2, y2, "Phi tuyến (k-NN)")
    luu("hinh_3_2_tuyen_tinh_phi_tuyen")

    # Tuyến tính theo tham số
    t = rng.uniform(-3, 3, 60)
    yt = 1 + 0.5 * t + 2 * t ** 2 + rng.normal(0, 0.5, 60)
    lin = LinearRegression().fit(PolynomialFeatures(2, include_bias=False).fit_transform(t[:, None]), yt)
    print("Đa thức bậc 2 vẫn là tuyến tính theo tham số: w0, w1, w2 =",
          lin.intercept_.round(2), lin.coef_.round(2), "(thật: 1; 0,5; 2)")


# ============================================================ MỤC 4
def muc4():
    tieu_de("MỤC 4. Khung huấn luyện: mô hình, hàm mất mát, thuật toán tối ưu")
    x = np.array([0.45, 0.6, 0.8, 1.2])
    y = np.array([1.9, 3.2, 5.1, 9.0])
    L = lambda w: np.mean((w * x - y) ** 2)
    dL = lambda w: 2 * np.mean(x * (w * x - y))

    print(f"Hàm mất mát: L(5)={L(5):.3f}  L(6)={L(6):.3f}  L(6,681)={L(6.681):.3f}")
    print(f"Đạo hàm L'(w) = {2*np.mean(x*x):.5f} w - {2*np.mean(x*y):.4f}; "
          f"đáy w* = {(x @ y) / (x @ x):.3f}; ngưỡng hội tụ η < {2/(2*np.mean(x*x)):.3f}")

    def hg(eta, w0=0.0, n=5):
        ws = [w0]
        for _ in range(n):
            ws.append(ws[-1] - eta * dL(ws[-1]))
        return np.array(ws)

    etas = [0.05, 0.5, 1.6]
    bang = pd.DataFrame({f"η={e}": hg(e) for e in etas}).round(3)
    bang.loc["L(w) tại t=5"] = [round(L(bang[c].iloc[5]), 3) for c in bang.columns]
    print("\nBảng 4.3 (w qua các lần lặp):\n", bang)

    fig, ax = plt.subplots(1, 3, figsize=(15, 3.8), sharey=True)
    wg = np.linspace(-4, 20, 300)
    for a, e, nh in zip(ax, etas, ["quá nhỏ", "phù hợp", "quá lớn (phân kỳ)"]):
        tj = hg(e)
        a.plot(wg, [L(w) for w in wg], "gray"); a.plot(tj, [L(w) for w in tj], "o-", c="tab:red")
        a.set_title(f"η = {e}: {nh}"); a.set_xlabel("w")
    ax[0].set_ylim(0, 120)
    luu("hinh_4_2_toc_do_hoc")

    # Momentum so với hạ gradient thường
    H = np.array([1.0, 25.0])
    L2 = lambda w: 0.5 * np.sum(H * w ** 2)

    def toi_uu(eta, beta, tol=1e-3):
        w, v = np.array([-8.0, 1.2]), np.zeros(2)
        qd, ml = [w.copy()], [L2(w)]
        while L2(w) >= tol and len(ml) < 500:
            v = beta * v + H * w
            w = w - eta * v
            qd.append(w.copy()); ml.append(L2(w))
        return np.array(qd), np.array(ml)

    q1, m1 = toi_uu(0.07, 0.0)
    q2, m2 = toi_uu(0.03, 0.8)
    print(f"\nHình 4.3: hạ gradient thường cần {len(m1)-1} lần lặp, momentum cần {len(m2)-1} lần lặp")
    fig, ax = plt.subplots(1, 2, figsize=(12, 4))
    g1, g2 = np.meshgrid(np.linspace(-9, 3, 200), np.linspace(-1.6, 1.6, 200))
    ax[0].contour(g1, g2, 0.5 * (g1 ** 2 + 25 * g2 ** 2), levels=15, cmap="Blues")
    ax[0].plot(*q1.T, "o-", ms=3, label="Hạ gradient thường"); ax[0].plot(*q2.T, "s-", ms=3, label="Momentum")
    ax[0].plot(0, 0, "k*", ms=12); ax[0].legend()
    ax[1].semilogy(m1, label="Hạ gradient thường"); ax[1].semilogy(m2, label="Momentum")
    ax[1].axhline(1e-3, ls="--", c="gray"); ax[1].set_xlabel("Số lần lặp"); ax[1].legend()
    luu("hinh_4_3_momentum")

    # Vòng lặp huấn luyện (mục 4.6)
    w, eta, tol = 0.0, 0.5, 1e-6
    for epoch in range(1, 101):
        y_hat = w * x                          # mô hình
        loss = np.mean((y_hat - y) ** 2)       # hàm mất mát
        grad = 2 * np.mean(x * (y_hat - y))    # gradient
        if abs(grad) < tol:                    # điều kiện dừng
            break
        w -= eta * grad                        # cập nhật tham số
    print(f"\nVòng lặp huấn luyện: dừng sau {epoch} epoch, w = {w:.3f}, loss = {loss:.3f} (kỳ vọng: 16 6.681 0.726)")


# ============================================================ MỤC 5
def muc5():
    tieu_de("MỤC 5. Khái quát hóa, điều chỉnh và đánh giá mô hình")
    f_that = lambda t: np.sin(2 * np.pi * t)
    da_thuc = lambda b, *step: make_pipeline(PolynomialFeatures(b), *step, LinearRegression())

    # Hình 5.1
    rng = np.random.default_rng(0)
    x = np.sort(rng.uniform(0, 1, 15)); y = f_that(x) + rng.normal(0, .25, 15)
    xx = np.linspace(0, 1, 300)
    fig, ax = plt.subplots(1, 3, figsize=(15, 3.8), sharey=True)
    for a, b, ten in zip(ax, [1, 3, 12], ["Chưa khớp", "Vừa khớp", "Quá khớp"]):
        m = da_thuc(b).fit(x[:, None], y)
        a.scatter(x, y, c="k", s=22, zorder=3); a.plot(xx, f_that(xx), "--", c="gray")
        a.plot(xx, m.predict(xx[:, None]), "r"); a.set_ylim(-1.8, 1.8); a.set_title(f"Bậc {b}: {ten}")
    luu("hinh_5_1_chua_khop_qua_khop")

    # Hình 5.2
    rng = np.random.default_rng(1)

    def sinh(n):
        t = rng.uniform(0, 1, n)
        return t[:, None], f_that(t) + rng.normal(0, .25, n)

    Xt, yt = sinh(20); Xv, yv = sinh(200)
    bacs = list(range(1, 13)); et, ev = [], []
    for b in bacs:
        m = da_thuc(b).fit(Xt, yt)
        et.append(mean_squared_error(yt, m.predict(Xt))); ev.append(mean_squared_error(yv, m.predict(Xv)))
    tot = bacs[int(np.argmin(ev))]
    print(f"Đường cong xác thực: bậc có lỗi xác thực thấp nhất = {tot}")
    plt.figure(figsize=(7, 3.8))
    plt.plot(bacs, et, "o-", label="Lỗi huấn luyện"); plt.plot(bacs, np.minimum(ev, 1), "s-", label="Lỗi xác thực")
    plt.axvline(tot, ls="--", c="gray"); plt.xlabel("Bậc đa thức"); plt.ylabel("MSE"); plt.legend()
    luu("hinh_5_2_duong_cong_xac_thuc")

    # Thiên lệch và phương sai bằng mô phỏng
    rng = np.random.default_rng(0)
    xg = np.linspace(.05, .95, 100)[:, None]
    kq = []
    for b in (1, 3, 9):
        dd = []
        for _ in range(200):
            t = rng.uniform(0, 1, 20)
            dd.append(da_thuc(b).fit(t[:, None], f_that(t) + rng.normal(0, .3, 20)).predict(xg))
        dd = np.array(dd)
        kq.append({"Bậc": b, "Thiên lệch²": np.mean((dd.mean(0) - f_that(xg.ravel())) ** 2),
                   "Phương sai": np.mean(dd.var(0))})
    print("\nThiên lệch và phương sai (200 bộ dữ liệu):\n", pd.DataFrame(kq).set_index("Bậc").round(4))

    # Đường cong học
    rng = np.random.default_rng(3)
    t = rng.uniform(0, 1, 300)
    Xa, ya = t[:, None], f_that(t) + rng.normal(0, .25, 300)
    fig, ax = plt.subplots(1, 2, figsize=(12, 3.9))
    for a, b, ten in zip(ax, (1, 9), ("Bậc 1: chưa khớp", "Bậc 9: quá khớp")):
        co, tr, va = learning_curve(da_thuc(b), Xa, ya, train_sizes=np.linspace(.05, .8, 12), cv=5,
                                    scoring="neg_mean_squared_error", shuffle=True, random_state=0)
        a.plot(co, -tr.mean(1), "o-", label="Huấn luyện"); a.plot(co, -va.mean(1), "s-", label="Xác thực")
        a.set_ylim(0, .7); a.set_xlabel("Số mẫu huấn luyện"); a.set_title(ten); a.legend()
    luu("hinh_5_4_duong_cong_hoc")

    # Kiểm định chéo
    print("\nKiểm định chéo 5 phần (10 mẫu):")
    for i, (tr, va) in enumerate(KFold(5).split(np.arange(10)), 1):
        print(f"  Lần {i}: xác thực = {va.tolist()}")
    mse = -cross_val_score(da_thuc(3), Xa, ya, cv=KFold(5, shuffle=True, random_state=0),
                           scoring="neg_mean_squared_error")
    print("  MSE từng phần:", mse.round(4), "| L_cv =", mse.mean().round(4))

    # Điều chuẩn và tìm kiếm lưới
    rng = np.random.default_rng(5)
    t = rng.uniform(0, 1, 225)
    X, y = t[:, None], f_that(t) + rng.normal(0, .25, 225)
    Xtr, Xte, ytr, yte = train_test_split(X, y, train_size=25, random_state=0)
    print("\nĐiều chuẩn Ridge trên đa thức bậc 12 (25 mẫu huấn luyện):")
    for al in [1e-8, 1e-4, 1e-2, 1, 10]:
        m = make_pipeline(PolynomialFeatures(12), StandardScaler(), Ridge(alpha=al)).fit(Xtr, ytr)
        print(f"  alpha={al:<8g} MSE huấn luyện={mean_squared_error(ytr, m.predict(Xtr)):.4f}  "
              f"MSE dữ liệu mới={mean_squared_error(yte, m.predict(Xte)):.4f}")
    gs = GridSearchCV(make_pipeline(PolynomialFeatures(), StandardScaler(), Ridge()),
                      {"polynomialfeatures__degree": [3, 6, 12], "ridge__alpha": [1e-4, 1e-2, .1, 1, 10]},
                      cv=5, scoring="neg_mean_squared_error").fit(Xtr, ytr)
    print("  Tìm kiếm lưới chọn:", gs.best_params_)

    # Thang đo phân loại (Bảng 5.4)
    yt_ = np.array([1] * 60 + [0] * 140)
    yp_ = np.array([1] * 40 + [0] * 20 + [1] * 10 + [0] * 130)
    print("\nMa trận nhầm lẫn (lớp dương = rớt):\n", confusion_matrix(yt_, yp_, labels=[1, 0]))
    print(f"  Độ chính xác={accuracy_score(yt_, yp_):.2f}  precision={precision_score(yt_, yp_):.2f}  "
          f"recall={recall_score(yt_, yp_):.2f}  F1={f1_score(yt_, yp_):.2f}")

    # Độ chính xác có thể đánh lừa
    yg = np.array([1] * 10 + [0] * 990)
    d = DummyClassifier(strategy="most_frequent").fit(np.zeros((1000, 1)), yg)
    yd = d.predict(np.zeros((1000, 1)))
    print(f"Mô hình luôn đoán 'bình thường': độ chính xác={accuracy_score(yg, yd):.2f}, "
          f"recall={recall_score(yg, yd, zero_division=0):.2f}  -> độ chính xác đánh lừa khi dữ liệu mất cân bằng")


# ============================================================ MỤC 6
def muc6():
    tieu_de("MỤC 6. Quy trình học máy: dữ liệu giá nhà với scikit-learn")

    # Bước 1-2: tạo và khám phá dữ liệu
    rng = np.random.default_rng(42)
    n = 300
    dien_tich = rng.uniform(30, 150, n)
    phong_ngu = np.clip(np.round(dien_tich / 35 + rng.normal(0, 0.5, n)), 1, 5)
    khoang_cach = rng.uniform(1, 15, n)
    gia = 0.06 * dien_tich + 0.30 * phong_ngu - 0.12 * khoang_cach + 1.0 + rng.normal(0, 0.6, n)
    df = pd.DataFrame({"dien_tich": dien_tich.round(1), "phong_ngu": phong_ngu.astype(int),
                       "khoang_cach": khoang_cach.round(1), "gia": gia.round(2)})
    df.loc[rng.choice(n, 10, replace=False), "khoang_cach"] = np.nan
    print(df.head(), df.shape, df.isna().sum(), df.describe().round(2), sep="\n")

    fig, ax = plt.subplots(1, 3, figsize=(14, 3.6), sharey=True)
    for a, c in zip(ax, ["dien_tich", "phong_ngu", "khoang_cach"]):
        a.scatter(df[c], df["gia"], s=14, alpha=.6); a.set_xlabel(c)
    ax[0].set_ylabel("giá (tỷ đồng)")
    luu("hinh_6_4_kham_pha_du_lieu")

    # Bước 3: chia dữ liệu 60/20/20
    X, y = df[["dien_tich", "phong_ngu", "khoang_cach"]], df["gia"]
    X_tv, X_test, y_tv, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
    X_train, X_val, y_train, y_val = train_test_split(X_tv, y_tv, test_size=0.25, random_state=42)
    print("\nHuấn luyện/xác thực/kiểm tra:", len(X_train), len(X_val), len(X_test))

    # Bước 4-5: mô hình cơ sở và mô hình tuyến tính (pipeline chống rò rỉ)
    base = DummyRegressor(strategy="mean").fit(X_train, y_train)
    print("MAE mô hình cơ sở:", round(mean_absolute_error(y_val, base.predict(X_val)), 3), "(kỳ vọng 2.118)")
    model = make_pipeline(SimpleImputer(strategy="median"), StandardScaler(), LinearRegression())
    model.fit(X_train, y_train)
    pred = model.predict(X_val)
    print("MAE:", round(mean_absolute_error(y_val, pred), 3),
          "RMSE:", round(np.sqrt(mean_squared_error(y_val, pred)), 3),
          "R2:", round(model.score(X_val, y_val), 3), "(kỳ vọng 0.453 / 0.609 / 0.939)")

    # Bước 6: kiểm định chéo và thử độ phức tạp
    cv = cross_val_score(model, X_tv, y_tv, cv=5, scoring="neg_mean_absolute_error")
    print("MAE 5-fold:", (-cv).round(3), "TB:", round(-cv.mean(), 3))
    print("Bậc | MAE huấn luyện | MAE xác thực   (chỉ 40 mẫu huấn luyện)")
    for b in [1, 2, 3, 5]:
        m = make_pipeline(SimpleImputer(strategy="median"), StandardScaler(),
                          PolynomialFeatures(b), LinearRegression()).fit(X_train[:40], y_train[:40])
        print(f" {b}  | {mean_absolute_error(y_train[:40], m.predict(X_train[:40])):.3f}"
              f"          | {mean_absolute_error(y_val, m.predict(X_val)):.3f}")

    # Đánh giá cuối: chạm tập kiểm tra đúng một lần
    print("\nTest MAE:", round(mean_absolute_error(y_test, model.predict(X_test)), 3), "(kỳ vọng 0.508)")
    nha_moi = pd.DataFrame([[70, 2, 6]], columns=X.columns)
    print("Giá dự đoán nhà 70 m², 2 phòng ngủ, cách trung tâm 6 km:",
          round(model.predict(nha_moi)[0], 2), "tỷ đồng")
    lr = model.named_steps["linearregression"]
    print("Hệ số chặn và trọng số (đã chuẩn hóa):", lr.intercept_.round(3), lr.coef_.round(3))


# ============================================================ CHẠY
CAC_MUC = {"1": muc1, "2": muc2, "3": muc3, "4": muc4, "5": muc5, "6": muc6}

if __name__ == "__main__":
    chon = [a for a in sys.argv[1:] if a in CAC_MUC] or list(CAC_MUC)
    for k in chon:
        CAC_MUC[k]()
    print("\nHoàn tất. Hình đã lưu trong thư mục:", OUT.resolve())
