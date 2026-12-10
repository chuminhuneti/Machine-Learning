#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Các mô hình gom cụm: minh họa bằng mã (bản script)
===================================================
Chạy lại, từ đầu và bằng NumPy, các nội dung của bảy mục đầu trong tài liệu "Các mô hình gom cụm":
  Mục 1  Từ học có giám sát đến gom cụm      (Z, M, J = ||X - ZM||_F^2)
  Mục 2  K-means                              (Lloyd, k-means++, Voronoi, cực tiểu địa phương, chọn K)
  Mục 3  Gom cụm phân cấp                     (Lance-Williams, Ward, dendrogram)
  Mục 4  DBSCAN và mean-shift                 (điểm lõi / biên / nhiễu, KDE, leo đồi)
  Mục 5  Hỗn hợp Gauss và thuật toán EM       (bước E = softmax, bước M, BIC, suy biến)
  Mục 6  Phân tích cơ chế học                 (không lồi, hoán vị nhãn, chuẩn hóa, ngoại lai, bootstrap)
  Mục 7  Đánh giá, trực quan hóa              (PCA, chỉ số nội bộ/ngoại, so sánh, mẫu mới, tiền xử lý)

Cách chạy:
    python gom_cum_minh_hoa.py                  # chạy tất cả, lưu hình PNG vào thư mục hinh_gom_cum/
    python gom_cum_minh_hoa.py --hien           # mở thêm cửa sổ hình (cần màn hình)
    python gom_cum_minh_hoa.py --thu-muc-hinh X # lưu hình vào thư mục X

Yêu cầu: numpy, matplotlib, scipy, scikit-learn. Thời gian chạy: vài phút.
Quy ước ký hiệu giống tài liệu: ma trận (X, Y, Z, M, Gamma, C) là chữ hoa, vector là chữ thường.
Phần lời giải thích ở dạng chú thích (#) tương ứng với các ô văn bản của sổ tay Jupyter.
"""


# ----------------------------------------------------------------------------------------------------
# # Các mô hình gom cụm: minh họa bằng mã
#
# Sổ tay này chạy lại, **từ đầu và bằng NumPy**, các nội dung của bảy mục đầu trong tài liệu *Các mô hình gom cụm*: từ bài toán gom cụm (mục 1), K-means (2), gom cụm phân cấp (3), DBSCAN và mean-shift (4), hỗn hợp Gauss và EM (5), cho đến phân tích cơ chế học (6) và đánh giá, trực quan hóa (7). Mỗi thuật toán đều được cài đặt thủ công trước, rồi so với scikit-learn khi có thể, và những đoạn mã khó đều có phần **giải thích** ngay sau đó.
#
# **Quy ước ký hiệu** (giống tài liệu): ma trận là chữ hoa in đậm, vector là chữ thường in đậm. Trong mã:
#
# | Toán học | Biến trong mã | Ý nghĩa |
# | --- | --- | --- |
# | $\mathbf{X}\in\mathbb{R}^{n\times d}$ | `X` | ma trận dữ liệu, mỗi hàng là một mẫu (không có cột toàn số 1) |
# | $\mathbf{Y}$, $\mathbf{Z}$ | `Y`, `Z` | ma trận one-hot của nhãn thật, của cụm |
# | $\mathbf{M}$ | `M` | ma trận tâm cụm, $K\times d$ |
# | $\mathbf{R}$ | `R` | $r_{ik}=\lVert\mathbf{x}_i-\boldsymbol{\mu}_k\rVert^2$, kích thước $n\times K$ |
# | $\boldsymbol{\Gamma}$ | `Gamma` | ma trận trách nhiệm (gán mềm) của hỗn hợp Gauss |
# | $\mathbf{C}$ | `C` | ma trận ngẫu nhiên hóa lớp–cụm $\mathbf{Y}^T\mathbf{Z}$ |
#
# **Cách dùng.** Chạy các ô theo thứ tự (các ô sau dùng hàm và dữ liệu định nghĩa ở ô trước). Toàn bộ sổ tay chạy khoảng vài phút. Cần `numpy`, `matplotlib`, `scipy`, `scikit-learn`. Cùng nội dung có ở file `gom_cum_minh_hoa.py` (chạy bằng `python gom_cum_minh_hoa.py`) và bản HTML xem trên trình duyệt.
#
# | Mục | Nội dung minh họa |
# | --- | --- |
# | 0 | Thiết lập, dữ liệu, các chỉ số dùng chung |
# | 1 | Từ học có giám sát đến gom cụm: $\mathbf{Z}$, $\mathbf{M}$, $J=\lVert\mathbf{X}-\mathbf{Z}\mathbf{M}\rVert_F^2$ |
# | 2 | K-means: thuật toán Lloyd, k-means++, ô Voronoi, cực tiểu địa phương, chọn $K$ |
# | 3 | Gom cụm phân cấp: Lance–Williams, Ward, dendrogram, các cách đo khoảng cách |
# | 4 | DBSCAN, ước lượng mật độ nhân, mean-shift |
# | 5 | Hỗn hợp Gauss và thuật toán EM, BIC, suy biến |
# | 6 | Không lồi, hoán vị nhãn, chuẩn hóa, ngoại lai, số chiều lớn, bootstrap |
# | 7 | PCA, chỉ số nội bộ và ngoại, so sánh các phương pháp, mẫu mới, tiền xử lý |
# ----------------------------------------------------------------------------------------------------


# ----------------------------------------------------------------------------------------------------
# ## Mục 0. Thiết lập, dữ liệu và các hàm dùng chung
#
# ### 0.1. Thư viện và cách xuất hình
#
# Ô dưới cấu hình thư viện. Hàm `hien_hinh(ten)` gom hai cách dùng vào một: trong **Jupyter** nó hiện hình ngay dưới ô; khi chạy bằng **dòng lệnh** nó lưu hình thành file PNG vào thư mục `hinh_gom_cum` (thêm `--hien` để mở cửa sổ hình).
# ----------------------------------------------------------------------------------------------------

import sys, os, argparse, time, warnings
from math import comb
from itertools import combinations
from collections import Counter, deque

import numpy as np
import matplotlib
DANG_TRONG_NOTEBOOK = "ipykernel" in sys.modules      # True khi chạy trong Jupyter/Colab
if not DANG_TRONG_NOTEBOOK:
    _bp = argparse.ArgumentParser(description="Minh họa các mô hình gom cụm")
    _bp.add_argument("--hien", action="store_true", help="mở cửa sổ hình (mặc định chỉ lưu PNG)")
    _bp.add_argument("--thu-muc-hinh", default="hinh_gom_cum", help="thư mục lưu hình")
    ARGS, _ = _bp.parse_known_args()
    if not ARGS.hien:
        matplotlib.use("Agg")                          # không cần màn hình
    os.makedirs(ARGS.thu_muc_hinh, exist_ok=True)
import matplotlib.pyplot as plt
from matplotlib.patches import Ellipse

warnings.filterwarnings("ignore")
np.set_printoptions(precision=3, suppress=True, linewidth=110)
plt.rcParams.update({"font.size": 10, "axes.spines.top": False, "axes.spines.right": False,
                     "figure.dpi": 110})
MAU = ["#E07B00", "#7B3FA0", "#0A9396", "#B5179E", "#3A86FF", "#8D6E63", "#6A994E", "#D62828"]

def hien_hinh(ten):
    """Jupyter: hiện hình tại chỗ. Dòng lệnh: lưu PNG, và hiện nếu có --hien."""
    plt.tight_layout()
    if DANG_TRONG_NOTEBOOK:
        plt.show()
    else:
        plt.savefig(os.path.join(ARGS.thu_muc_hinh, ten + ".png"), dpi=130, bbox_inches="tight")
        if ARGS.hien:
            plt.show()
        plt.close()

def tieu_de(s):
    print("\n" + "=" * 8, s, "=" * 8)
print("Đã sẵn sàng. Chế độ:", "notebook" if DANG_TRONG_NOTEBOOK else "dòng lệnh")


# ----------------------------------------------------------------------------------------------------
# ### 0.2. Ma trận bình phương khoảng cách (hàm dùng ở mọi nơi)
#
# Hầu hết thuật toán cần $r_{ik}=\lVert\mathbf{x}_i-\boldsymbol{\mu}_k\rVert^2$ cho **mọi cặp** (mẫu, tâm). Viết hai vòng lặp `for` sẽ rất chậm. Ta dùng khai triển
#
# $$\lVert\mathbf{x}-\boldsymbol{\mu}\rVert^2=\lVert\mathbf{x}\rVert^2-2\,\mathbf{x}\boldsymbol{\mu}^T+\lVert\boldsymbol{\mu}\rVert^2
# \quad\Longrightarrow\quad
# \mathbf{R}=\mathbf{a}\mathbf{1}_K^T-2\,\mathbf{X}\mathbf{M}^T+\mathbf{1}_n\mathbf{q}^T$$
#
# với $a_i=\lVert\mathbf{x}_i\rVert^2$ và $q_k=\lVert\boldsymbol{\mu}_k\rVert^2$. Số hạng nặng nhất là **một phép nhân ma trận** `X @ M.T` (rất nhanh nhờ BLAS), còn hai số hạng kia được **phát sóng** (broadcast) của NumPy: `(X**2).sum(1, keepdims=True)` có kích thước $n\times1$ và `(M**2).sum(1)` có kích thước $K$, cộng vào ma trận $n\times K$ thì tự lặp lại theo hàng hoặc cột.
#
# **Điểm dễ sai:** do sai số làm tròn, kết quả có thể ra số âm cực nhỏ như $-10^{-13}$ khi hai điểm trùng nhau, nên khi cần căn bậc hai ta kẹp `np.maximum(., 0)` trước.
# ----------------------------------------------------------------------------------------------------

def sq_dist(X, M):
    """R[i, k] = ||x_i - mu_k||^2 cho mọi cặp hàng của X (n x d) và M (K x d); kích thước n x K."""
    return (X ** 2).sum(1, keepdims=True) - 2 * X @ M.T + (M ** 2).sum(1)

# Kiểm tra nhanh với hai vòng lặp thô
A, B = np.random.default_rng(0).normal(size=(5, 3)), np.random.default_rng(1).normal(size=(4, 3))
cham = np.array([[np.sum((a - b) ** 2) for b in B] for a in A])
print("khớp với cách tính thô:", np.allclose(sq_dist(A, B), cham))


# ----------------------------------------------------------------------------------------------------
# ### 0.3. Dữ liệu
#
# Bốn bộ dữ liệu được dùng xuyên suốt:
#
# - **9 sinh viên** (`X9`): hai đặc trưng, $x_1$ là số giờ tự học và $x_2$ là số buổi vắng; ba nhóm rớt, đạt, giỏi (`y9`).
# - **600 sinh viên mô phỏng** (`P`): ba nhóm Gauss chồng lấn, mỗi nhóm 200 điểm, `y_P` là nhóm dùng để sinh dữ liệu (chỉ để chấm điểm).
# - **Hai vòng đồng tâm cùng 20 điểm nhiễu** (`C2`): nhãn nhiễu là $-1$.
# - **Iris** (`X_I`): 150 hoa, 4 đặc trưng, 3 loài; đã chuẩn hóa z-score.
# ----------------------------------------------------------------------------------------------------

from sklearn.datasets import load_iris, make_circles, make_moons, load_digits
from sklearn.preprocessing import StandardScaler

# (1) 9 sinh viên: cột 0 = giờ tự học, cột 1 = số buổi vắng
X9 = np.array([[2, 4], [3, 3], [4, 5], [6, 3], [7, 2], [6, 4], [9, 1], [10, 0], [8, 0]], dtype=float)
y9 = np.array([0, 0, 0, 1, 1, 1, 2, 2, 2])             # rớt, đạt, giỏi

# (2) 600 sinh viên: 3 nhóm Gauss cùng ma trận hiệp phương sai, cắt giá trị âm về 0
rng = np.random.default_rng(42)
MUS = np.array([[3, 4], [6.5, 3], [9, 1]])
COV = np.array([[1.6, -0.6], [-0.6, 1.2]])
P = np.clip(np.vstack([rng.multivariate_normal(m, COV, 200) for m in MUS]), 0, None)
y_P = np.repeat([0, 1, 2], 200)

# (3) hai vòng đồng tâm (400 điểm) + 20 điểm nhiễu rải đều
C_VONG, y_vong = make_circles(n_samples=400, factor=0.4, noise=0.05, random_state=0)
C2 = np.vstack([C_VONG, np.random.default_rng(5).uniform(-1.5, 1.5, size=(20, 2))])
y_C = np.r_[y_vong, -np.ones(20, dtype=int)]

# (4) Iris
iris = load_iris()
X_I = StandardScaler().fit_transform(iris.data)
y_I = iris.target
print("X9", X9.shape, "| P", P.shape, "| C2", C2.shape, "| Iris", X_I.shape)


# ----------------------------------------------------------------------------------------------------
# ### 0.4. Các chỉ số so sánh hai cách chia (dùng chung)
#
# Để so một kết quả gom cụm với nhãn thật (hoặc hai kết quả với nhau) ta dựng **ma trận ngẫu nhiên hóa** $\mathbf{C}=\mathbf{Y}^T\mathbf{Z}$ rồi tính mọi chỉ số từ nó (mục 6.2, 7.3):
#
# - **purity** $=\frac1n\sum_l\max_kc_{kl}$.
# - **độ chính xác sau ghép** $=\operatorname{tr}(\boldsymbol{\Pi}^{*T}\mathbf{C})/n$, với $\boldsymbol{\Pi}^*$ giải bằng thuật toán Hungarian.
# - **ARI** (đếm cặp điểm, đã trừ phần trùng ngẫu nhiên) và **NMI** $=2I(Y;Z)/(H(Y)+H(Z))$.
#
# **Giải thích mã.** `np.eye(K)[nhan]` là mẹo tạo ma trận one-hot: lấy hàng thứ `nhan[i]` của ma trận đơn vị cho mỗi mẫu $i$, nên `np.eye(K)[nhan]` có kích thước $n\times K$ và đúng là $\mathbf{Z}$. Với ARI ta dùng `comb(x, 2)` (số cặp) và công thức ở mục 7.3; với NMI ta chỉ cộng các ô có $p_{kl}>0$ để tránh $\ln 0$.
# ----------------------------------------------------------------------------------------------------

from scipy.optimize import linear_sum_assignment

def one_hot(nhan, K=None):
    """Z = np.eye(K)[nhan]: mỗi hàng có đúng một số 1 tại vị trí nhan[i]."""
    K = int(nhan.max()) + 1 if K is None else K
    return np.eye(K)[nhan]

def ngau_nhien_hoa(y, c):
    """C = Y^T Z: hàng = lớp, cột = cụm, c[k, l] = số mẫu thuộc lớp k và cụm l."""
    return one_hot(y).T @ one_hot(c)

def purity(C):
    return C.max(axis=0).sum() / C.sum()

def do_khop_sau_ghep(C):
    hang, cot = linear_sum_assignment(-C)               # Hungarian: cực đại hóa tổng đường chéo sau khi ghép
    return C[hang, cot].sum() / C.sum()

def ari(C):
    n = C.sum()
    tong = lambda v: sum(comb(int(x), 2) for x in np.ravel(v))
    a, b, c = tong(C), tong(C.sum(axis=1)), tong(C.sum(axis=0))
    ky_vong = b * c / comb(int(n), 2)                    # số cặp trùng kỳ vọng nếu hai cách chia độc lập
    return (a - ky_vong) / (0.5 * (b + c) - ky_vong)

def nmi(C):
    p = C / C.sum()
    pk, pl = p.sum(axis=1), p.sum(axis=0)
    H = lambda q: -(q[q > 0] * np.log(q[q > 0])).sum()  # entropy, bỏ ô bằng 0
    m = p > 0
    I = (p[m] * np.log(p[m] / np.outer(pk, pl)[m])).sum()
    return 2 * I / (H(pk) + H(pl))

def danh_gia(y, c):
    """(purity, ghép, ARI, NMI) của cách chia c so với nhãn y."""
    C = ngau_nhien_hoa(y, c)
    return purity(C), do_khop_sau_ghep(C), ari(C), nmi(C)

# Kiểm tra với ví dụ tính tay ở mục 7.3: nghiệm cực đại địa phương của EM trên 9 sinh viên
z_vd = np.array([0, 0, 0, 2, 1, 2, 1, 1, 1])
print("C =\n", ngau_nhien_hoa(y9, z_vd).astype(int))
print("purity, ghép, ARI, NMI =", np.round(danh_gia(y9, z_vd), 3))


# ----------------------------------------------------------------------------------------------------
# ## Mục 1. Từ học có giám sát đến gom cụm
#
# Ở các bài có giám sát (Perceptron, Logistic, Softmax) mọi tín hiệu học đều đến từ **nhãn** $\mathbf{Y}$. Khi bỏ nhãn đi, vẫn còn **cấu trúc nhóm** nằm trong $\mathbf{X}$. Bài toán gom cụm tìm **ma trận gán cụm** $\mathbf{Z}\in\{0,1\}^{n\times K}$ (cùng dạng one-hot với $\mathbf{Y}$ nhưng **chưa biết**) và **ma trận tâm cụm** $\mathbf{M}$ sao cho $\mathbf{X}\approx\mathbf{Z}\mathbf{M}$:
#
# $$J(\mathbf{Z},\mathbf{M})=\lVert\mathbf{X}-\mathbf{Z}\mathbf{M}\rVert_F^2=\sum_{i=1}^{n}\lVert\mathbf{x}_i-\boldsymbol{\mu}_{c_i}\rVert^2,\qquad
# \mathbf{M}=(\mathbf{Z}^T\mathbf{Z})^{-1}\mathbf{Z}^T\mathbf{X}$$
#
# ### 1.1. Bỏ nhãn của 9 sinh viên (Hình 1)
# ----------------------------------------------------------------------------------------------------

fig, ax = plt.subplots(1, 2, figsize=(9, 3.4), sharey=True)
mau_lop, ten_lop = ["#D62728", "#1F77B4", "#2CA02C"], ["rớt", "đạt", "giỏi"]
for k in range(3):
    m = y9 == k
    ax[0].scatter(*X9[m].T, c=mau_lop[k], s=55, edgecolor="k", lw=.5, label=f"{ten_lop[k]} (y={k})")
ax[1].scatter(*X9.T, c="#9a9a9a", s=55, edgecolor="k", lw=.5)
for a in ax:
    for i, (u, v) in enumerate(X9):
        a.annotate(str(i + 1), (u, v), xytext=(5, 5), textcoords="offset points", fontsize=8)
    a.set_xlabel("$x_1$ (giờ tự học mỗi tuần)")
ax[0].set_ylabel("$x_2$ (số buổi vắng)")
ax[0].legend(frameon=False, fontsize=8)
ax[0].set_title("(a) Có nhãn y: học có giám sát")
ax[1].set_title("(b) Bỏ nhãn: chỉ còn X")
hien_hinh("hinh01_bo_nhan")


# ----------------------------------------------------------------------------------------------------
# ### 1.2. Ma trận $\mathbf{Z}$, tâm cụm $\mathbf{M}$ và hàm mục tiêu $J$
#
# **Giải thích mã.** `np.linalg.solve(A, B)` giải $\mathbf{A}\mathbf{M}=\mathbf{B}$; ta dùng nó thay cho `inv(Z.T @ Z) @ ...` vì ổn định hơn. Vì $\mathbf{Z}^T\mathbf{Z}=\operatorname{diag}(n_0,\dots,n_{K-1})$ nên kết quả đúng là **trung bình từng cụm**. Cần mọi cụm khác rỗng, nếu không ma trận suy biến.
# ----------------------------------------------------------------------------------------------------

def tong_binh_phuong(X, c):
    """Trả về (J, Z, M) của cách chia c: M là trung bình từng cụm, J = ||X - Z M||_F^2."""
    Z = one_hot(c)
    M = np.linalg.solve(Z.T @ Z, Z.T @ X)           # M = (Z^T Z)^{-1} Z^T X
    return np.linalg.norm(X - Z @ M) ** 2, Z, M

J, Z, M = tong_binh_phuong(X9, y9)
tieu_de("Cách chia theo ba nhóm quen thuộc")
print("Z^T Z =\n", (Z.T @ Z).astype(int))
print("Z^T X =\n", (Z.T @ X9).astype(int))
print("M =\n", M)
print("J =", round(J, 4), " (= 28/3 =", round(28 / 3, 4), ")")

# Các cách chia khác của cùng 9 sinh viên
cach_chia = {
    "{1,2,3},{4,5,6},{7,8,9}  (theo Hình 1b)": y9,
    "{1,2},{3,4,5,6},{7,8,9}":               np.array([0, 0, 1, 1, 1, 1, 2, 2, 2]),
    "{1,4,7},{2,5,8},{3,6,9}  (chia lệch)":  np.array([0, 1, 2, 0, 1, 2, 0, 1, 2]),
    "tất cả vào một cụm":                    np.zeros(9, dtype=int),
}
tieu_de("J của vài cách chia: J nhỏ ứng với cách chia 'gần' dữ liệu hơn")
for ten, c in cach_chia.items():
    print(f"{ten:44s} J = {tong_binh_phuong(X9, c)[0]:8.3f}")


# ----------------------------------------------------------------------------------------------------
# ### 1.3. Tên cụm là tùy ý và không gian tìm kiếm khổng lồ
#
# Đổi tên cụm là nhân $\mathbf{Z}$ với một **ma trận hoán vị** $\boldsymbol{\Pi}$ và nhân $\mathbf{M}$ với $\boldsymbol{\Pi}^T$. Vì $\boldsymbol{\Pi}\boldsymbol{\Pi}^T=\mathbf{I}$ nên $(\mathbf{Z}\boldsymbol{\Pi})(\boldsymbol{\Pi}^T\mathbf{M})=\mathbf{Z}\mathbf{M}$ và $J$ **không đổi**. Số ma trận $\mathbf{Z}$ hợp lệ là $K^n$; bỏ cụm rỗng và coi các cách đặt tên là một, còn lại **số Stirling loại hai** $S(n,K)$.
# ----------------------------------------------------------------------------------------------------

Pi = np.eye(3)[[2, 1, 0]]                               # đổi chỗ cụm 0 và cụm 2
Z_moi, M_moi = Z @ Pi, Pi.T @ M
print("Z Pi gồm các cột của Z theo thứ tự (2, 1, 0); Z Pi Pi^T M == Z M:", np.allclose(Z_moi @ M_moi, Z @ M))

def stirling2(n, K):
    """S(n, K) = (1/K!) * sum_j (-1)^(K-j) C(K, j) j^n"""
    from math import factorial
    return sum((-1) ** (K - j) * comb(K, j) * j ** n for j in range(K + 1)) // factorial(K)

print("Số ma trận Z hợp lệ khi n=9, K=3  :", 3 ** 9)
print("Số cách chia khác nhau S(9, 3)    :", stirling2(9, 3))
print("n=600, K=3: 3^600 ~ 10^", round(600 * np.log10(3), 1), "(không thể liệt kê)")


# ----------------------------------------------------------------------------------------------------
# ## Mục 2. K-means
#
# **Thuật toán Lloyd** luân phiên hai bước, mỗi bước **giải chính xác** một bài con:
#
# 1. **Gán cụm** (cố định $\mathbf{M}$): $c_i=\arg\min_k\lVert\mathbf{x}_i-\boldsymbol{\mu}_k\rVert^2$.
# 2. **Cập nhật tâm** (cố định $\mathbf{Z}$): $\mathbf{M}=(\mathbf{Z}^T\mathbf{Z})^{-1}\mathbf{Z}^T\mathbf{X}$.
#
# Mỗi bước không làm $J$ tăng, nên thuật toán dừng sau hữu hạn bước, nhưng chỉ đến một **cực tiểu địa phương**, do đó cần khởi tạo tốt (k-means++) và chạy lại nhiều lần.
#
# ### 2.1. Cài đặt: k-means++, một lần chạy Lloyd, và chạy lại nhiều lần
# ----------------------------------------------------------------------------------------------------

def init_kmeanspp(X, K, rng):
    """k-means++: tâm đầu chọn ngẫu nhiên đều; mỗi tâm sau chọn với xác suất tỉ lệ D(x)^2."""
    M = [X[rng.integers(len(X))]]
    for _ in range(1, K):
        d2 = np.maximum(sq_dist(X, np.array(M)).min(axis=1), 0)   # khoảng cách^2 tới tâm gần nhất đã chọn
        M.append(X[rng.choice(len(X), p=d2 / d2.sum())])
    return np.array(M)

def kmeans_once(X, K, M0, max_iter=300):
    """Một lần chạy thuật toán Lloyd từ tâm khởi tạo M0. Trả về (nhãn, tâm, lịch sử J)."""
    M, c_cu, lich_su = M0.astype(float).copy(), None, []
    for t in range(max_iter):
        R = sq_dist(X, M)
        c = R.argmin(axis=1)                                      # BƯỚC GÁN
        lich_su.append(R[np.arange(len(X)), c].sum())             # J sau bước gán
        if c_cu is not None and np.array_equal(c, c_cu):
            break                                                 # Z không đổi: hội tụ
        Z = np.eye(K)[c]
        nk = Z.sum(axis=0)
        ok = nk > 0                                               # cụm rỗng thì giữ tâm cũ
        M[ok] = (Z.T @ X)[ok] / nk[ok, None]                      # BƯỚC CẬP NHẬT TÂM
        c_cu = c
    return c, M, lich_su

def kmeans(X, K, n_init=10, seed=0):
    """Chạy n_init lần với k-means++, giữ lần có J nhỏ nhất."""
    rng = np.random.default_rng(seed)
    tot = None
    for _ in range(n_init):
        kq = kmeans_once(X, K, init_kmeanspp(X, K, rng))
        if tot is None or kq[2][-1] < tot[2][-1]:
            tot = kq
    return tot
print("Đã định nghĩa init_kmeanspp, kmeans_once, kmeans")


# ----------------------------------------------------------------------------------------------------
# **Giải thích những dòng khó.**
#
# - `R.argmin(axis=1)`: với mỗi hàng của $\mathbf{R}$ (một mẫu) lấy chỉ số cột nhỏ nhất, tức tâm gần nhất. Khi hai tâm cách đều, `argmin` trả về **chỉ số nhỏ hơn**, đúng quy ước ta dùng ở tài liệu.
# - `R[np.arange(len(X)), c]`: *chỉ mục nâng cao*; chọn phần tử $(i, c_i)$ của từng hàng, tức bình phương khoảng cách từ mỗi mẫu tới tâm cụm của nó. Tổng chúng là $J$.
# - `(Z.T @ X)[ok] / nk[ok, None]`: hàng $k$ của $\mathbf{Z}^T\mathbf{X}$ là **tổng** các mẫu của cụm $k$; chia cho $n_k$ (số mẫu, ép thành cột bằng `None`) được trung bình. Công thức này thay cho `solve(Z.T@Z, ...)` vì $\mathbf{Z}^T\mathbf{Z}$ là ma trận **đường chéo**, nên không cần giải hệ.
# - `ok = nk > 0` và `M[ok] = ...`: chỉ cập nhật cụm không rỗng; cụm rỗng giữ tâm cũ để tránh chia cho $0$.
# - Trong `init_kmeanspp`, `rng.choice(n, p=d2/d2.sum())` chọn một **chỉ số** với xác suất tỉ lệ $D(\mathbf{x}_i)^2$: điểm càng xa các tâm đã có càng dễ được chọn nhưng vẫn ngẫu nhiên, nên một ngoại lai không độc chiếm.
# - `kmeans` giữ nghiệm có $J$ nhỏ nhất qua `n_init` lần: cách chữa chính cho cực tiểu địa phương.
# ----------------------------------------------------------------------------------------------------


# ----------------------------------------------------------------------------------------------------
# ### 2.2. Ví dụ tính tay: 9 sinh viên, tâm khởi tạo là sinh viên 1, 5, 6
#
# Đây đúng là ví dụ ở mục 2.6: $J$ phải đi $31\to11{,}6875\to9{,}3333$ và dừng ở ba nhóm quen thuộc.
# ----------------------------------------------------------------------------------------------------

c, M, lich_su = kmeans_once(X9, 3, X9[[0, 4, 5]])
tieu_de("Lloyd trên 9 sinh viên")
print("J qua các vòng:", np.round(lich_su, 4))
print("Cụm cuối của sinh viên 1..9:", c)
print("Tâm cụm:\n", M)
print("Khớp với tính tay (31 -> 11.6875 -> 9.3333):", np.allclose(lich_su, [31, 11.6875, 28 / 3]))


# ----------------------------------------------------------------------------------------------------
# ### 2.3. Hình học: bước gán cụm là $\arg\max$ của điểm số tuyến tính (ô Voronoi)
#
# Khai triển $r_{ik}=\lVert\mathbf{x}_i\rVert^2-s_{ik}$ với điểm số tuyến tính $s_{ik}=2\mathbf{x}_i\boldsymbol{\mu}_k^T-\lVert\boldsymbol{\mu}_k\rVert^2$, tức $\mathbf{S}=2\mathbf{X}\mathbf{M}^T-\mathbf{1}_n\mathbf{q}^T$. Vì $\lVert\mathbf{x}_i\rVert^2$ không phụ thuộc $k$ nên $\arg\min_kr_{ik}=\arg\max_ks_{ik}$: **cùng dạng với Softmax Regression**, nhưng tham số lấy từ tâm cụm. Ranh giới giữa hai cụm là đường trung trực của hai tâm, mỗi cụm là một ô Voronoi lồi.
# ----------------------------------------------------------------------------------------------------

cP, MP, _ = kmeans(P, 3, n_init=10)
R = sq_dist(P, MP)
S = 2 * P @ MP.T - (MP ** 2).sum(1)                     # S = 2 X M^T - 1 q^T (q_k = ||mu_k||^2)
print("argmax S == argmin R:", np.array_equal(S.argmax(1), R.argmin(1)))
print("R == ||x||^2 - S      :", np.allclose(R, (P ** 2).sum(1, keepdims=True) - S))

# Hình: (a) ba vòng Lloyd trên 9 sinh viên, (b) ô Voronoi của 600 sinh viên
fig, ax = plt.subplots(1, 4, figsize=(15, 3.4))
M_t = X9[[0, 4, 5]].astype(float)
for t in range(3):
    Rt = sq_dist(X9, M_t); ct = Rt.argmin(1); Zt = np.eye(3)[ct]
    Mn = (Zt.T @ X9) / Zt.sum(0)[:, None]
    ax[t].scatter(*X9.T, c=[MAU[k] for k in ct], s=55, edgecolor="k", lw=.5, zorder=3)
    ax[t].scatter(*M_t.T, marker="X", c=MAU[:3], s=150, edgecolor="k", zorder=4)
    for k in range(3):
        ax[t].annotate("", xy=Mn[k], xytext=M_t[k], arrowprops=dict(arrowstyle="->"), zorder=2)
    ax[t].set_title(f"Vòng {t + 1}: gán cụm, J = {Rt[np.arange(9), ct].sum():.2f}")
    ax[t].set_xlim(0, 11.5); ax[t].set_ylim(-1, 6); M_t = Mn
gx, gy = np.meshgrid(np.linspace(-0.5, 12, 300), np.linspace(-0.5, 8.2, 300))
nhan_luoi = sq_dist(np.c_[gx.ravel(), gy.ravel()], MP).argmin(1).reshape(gx.shape)
ax[3].contourf(gx, gy, nhan_luoi, levels=[-.5, .5, 1.5, 2.5], colors=["#FBE3C2", "#E3D3EE", "#C5E8E8"])
ax[3].scatter(*P.T, c=[MAU[k] for k in cP], s=5)
ax[3].scatter(*MP.T, marker="X", c="k", s=120, edgecolor="w")
ax[3].set_title("Ô Voronoi, 600 sinh viên")
hien_hinh("hinh04_lloyd_voronoi")


# ----------------------------------------------------------------------------------------------------
# ### 2.4. Cực tiểu địa phương: thử mọi cách chọn 3 sinh viên làm tâm khởi tạo
#
# Có $\binom{9}{3}=84$ cách. Chỉ một phần nhận được nghiệm tốt nhất $J=9{,}33$; phần còn lại dừng ở các cực tiểu địa phương.
# ----------------------------------------------------------------------------------------------------

ket_qua = Counter()
for idx in combinations(range(9), 3):
    _, _, h = kmeans_once(X9, 3, X9[list(idx)])
    ket_qua[round(float(h[-1]), 2)] += 1
tieu_de("Phân bố J khi dừng, từ 84 khởi tạo")
for j, dem in sorted(ket_qua.items()):
    print(f"J = {j:6.2f}: {dem:2d} khởi tạo ({100 * dem / 84:4.1f}%)")
p = ket_qua[9.33] / 84
print(f"\nXác suất 1 lần thành công p = {p:.3f}; chạy lại m = 10 lần thì xác suất ít nhất một lần thành công = {1 - (1 - p) ** 10:.5f}")


# ----------------------------------------------------------------------------------------------------
# ### 2.5. Chọn $K$: elbow và silhouette
#
# **Silhouette** của mẫu $i$: $s_i=\dfrac{b_i-a_i}{\max(a_i,b_i)}$, trong đó $a_i$ là khoảng cách trung bình tới các điểm **cùng cụm** và $b_i$ là khoảng cách trung bình tới **cụm láng giềng gần nhất**. Hàm bên dưới trả về mảng $s_i$ cho mọi mẫu.
#
# **Giải thích mã.** `cung = (c == c[i]); cung[i] = False` tạo mặt nạ boolean chọn các điểm khác trong cùng cụm; `D[i, cung].mean()` là $a_i$. Biểu thức `min(... for k in range(K) if k != c[i])` lấy cụm khác có khoảng cách trung bình nhỏ nhất, đó là $b_i$. Hàm tốn $O(n^2)$ bộ nhớ vì dựng cả ma trận khoảng cách $n\times n$.
# ----------------------------------------------------------------------------------------------------

def silhouette(X, c):
    """Hệ số silhouette s_i của mọi mẫu (cụm một điểm có s = 0)."""
    D = np.sqrt(np.maximum(sq_dist(X, X), 0))
    K = c.max() + 1
    s = np.zeros(len(X))
    for i in range(len(X)):
        cung = (c == c[i]); cung[i] = False
        if not cung.any():
            continue
        a = D[i, cung].mean()
        b = min(D[i, c == k].mean() for k in range(K) if k != c[i])
        s[i] = (b - a) / max(a, b)
    return s

from sklearn.metrics import silhouette_score
Ks = list(range(1, 9)); J_K = []; sil_K = []
for K in Ks:
    c, M, h = kmeans(P, K, n_init=10)
    J_K.append(h[-1]); sil_K.append(silhouette(P, c).mean() if K > 1 else np.nan)
tieu_de("600 sinh viên: J_K và silhouette")
print(" K   J_K      mức giảm   silhouette")
for K in Ks:
    giam = f"{100 * (J_K[K - 2] - J_K[K - 1]) / J_K[K - 2]:5.1f}%" if K > 1 else "     -"
    print(f"{K:2d} {J_K[K - 1]:8.1f}   {giam}      {sil_K[K - 1]:.3f}")
c3 = kmeans(P, 3, n_init=10)[0]
print("silhouette tự cài đặt = scikit-learn:", np.isclose(silhouette(P, c3).mean(), silhouette_score(P, c3)))

fig, ax = plt.subplots(1, 2, figsize=(9, 3.3))
ax[0].plot(Ks, J_K, "o-", c=MAU[1]); ax[0].axvline(3, ls="--", c="gray")
ax[0].set_xlabel("Số cụm K"); ax[0].set_ylabel("$J_K$"); ax[0].set_title("(a) Elbow: khuỷu tay ở K = 3")
ax[1].plot(Ks[1:], sil_K[1:], "o-", c=MAU[2]); ax[1].set_xlabel("Số cụm K"); ax[1].set_title("(b) Silhouette: lớn nhất ở K = 2")
hien_hinh("hinh07_chon_K")


# ----------------------------------------------------------------------------------------------------
# ## Mục 3. Gom cụm phân cấp
#
# Thuật toán **từ dưới lên** bắt đầu với $n$ cụm một mẫu rồi gộp hai cụm gần nhất, đúng $n-1$ lần. Kết quả được lưu trong **ma trận liên kết** $\mathbf{L}\in\mathbb{R}^{(n-1)\times4}$; mỗi hàng là `[cụm 1, cụm 2, khoảng cách gộp, số mẫu]` (cùng định dạng với scipy).
#
# Điểm mấu chốt là không tính lại khoảng cách giữa cụm mới và các cụm cũ từ các điểm gốc, mà dùng **công thức Lance–Williams**:
#
# $$d(\mathcal{A}\cup\mathcal{B},\mathcal{C})=\alpha_A\,d(\mathcal{A},\mathcal{C})+\alpha_B\,d(\mathcal{B},\mathcal{C})+\beta\,d(\mathcal{A},\mathcal{B})+\gamma\,\lvert d(\mathcal{A},\mathcal{C})-d(\mathcal{B},\mathcal{C})\rvert$$
#
# | Cách đo | $\alpha_A$ | $\alpha_B$ | $\beta$ | $\gamma$ |
# | --- | --- | --- | --- | --- |
# | single | $\frac12$ | $\frac12$ | $0$ | $-\frac12$ |
# | complete | $\frac12$ | $\frac12$ | $0$ | $+\frac12$ |
# | average | $\frac{n_A}{n_A+n_B}$ | $\frac{n_B}{n_A+n_B}$ | $0$ | $0$ |
# | Ward (trên bình phương khoảng cách) | $\frac{n_A+n_C}{n_A+n_B+n_C}$ | $\frac{n_B+n_C}{n_A+n_B+n_C}$ | $-\frac{n_C}{n_A+n_B+n_C}$ | $0$ |
#
# ### 3.1. Cài đặt
# ----------------------------------------------------------------------------------------------------

def agglomerative(X, cach_do="ward"):
    """Gom cụm phân cấp từ dưới lên. Trả về ma trận liên kết L (n-1) x 4 theo định dạng scipy."""
    n = len(X)
    D = np.maximum(sq_dist(X, X), 0)
    if cach_do != "ward":
        D = np.sqrt(D)                         # single/complete/average dùng khoảng cách Euclid; Ward dùng bình phương
    np.fill_diagonal(D, np.inf)                # để argmin không chọn một cụm với chính nó
    kich_co = np.ones(n)                       # số mẫu của mỗi cụm đang hoạt động
    nhan = list(range(n))                      # chỉ số của cụm trong ma trận L (cụm mới có chỉ số n, n+1, ...)
    hoat_dong = np.ones(n, dtype=bool)
    L = np.zeros((n - 1, 4))
    for t in range(n - 1):
        i, j = np.unravel_index(np.argmin(D), D.shape)      # cặp gần nhất; khi hòa: chỉ số nhỏ nhất
        d = D[i, j]
        ni, nj = kich_co[i], kich_co[j]
        for k in np.where(hoat_dong)[0]:                    # cập nhật khoảng cách tới cụm mới bằng Lance-Williams
            if k in (i, j):
                continue
            nk = kich_co[k]
            if cach_do == "single":
                moi = min(D[i, k], D[j, k])
            elif cach_do == "complete":
                moi = max(D[i, k], D[j, k])
            elif cach_do == "average":
                moi = (ni * D[i, k] + nj * D[j, k]) / (ni + nj)
            else:                                           # ward
                moi = ((ni + nk) * D[i, k] + (nj + nk) * D[j, k] - nk * d) / (ni + nj + nk)
            D[i, k] = D[k, i] = moi
        D[j, :] = D[:, j] = np.inf                          # cụm j đã được gộp vào hàng/cột i
        hoat_dong[j] = False
        L[t] = [nhan[i], nhan[j], np.sqrt(d) if cach_do == "ward" else d, ni + nj]
        kich_co[i] = ni + nj
        nhan[i] = n + t                                     # cụm mới nằm ở vị trí i với chỉ số n + t
    return L

def cut_tree(L, K):
    """Cắt cây để có K cụm: thực hiện n-K phép gộp đầu tiên, trả về nhãn 0..K-1."""
    n = len(L) + 1
    cha = list(range(2 * n - 1))                            # cấu trúc "tập rời rạc" (union-find)
    def tim_goc(a):
        while cha[a] != a:
            cha[a] = cha[cha[a]]                            # nén đường đi
            a = cha[a]
        return a
    for t in range(n - K):
        cha[tim_goc(int(L[t, 0]))] = n + t
        cha[tim_goc(int(L[t, 1]))] = n + t
    goc = [tim_goc(i) for i in range(n)]
    return np.unique(goc, return_inverse=True)[1]
print("Đã định nghĩa agglomerative, cut_tree")


# ----------------------------------------------------------------------------------------------------
# **Giải thích những dòng khó.**
#
# - `np.fill_diagonal(D, np.inf)`: đặt khoảng cách của mỗi cụm với **chính nó** bằng vô cùng để `argmin` không chọn.
# - `np.unravel_index(np.argmin(D), D.shape)`: `argmin` trên ma trận trả về **chỉ số phẳng**; `unravel_index` đổi nó về cặp (hàng, cột). Vì duyệt theo hàng trước nên khi hòa ta được cặp có chỉ số nhỏ nhất.
# - **Gộp cụm $j$ vào vị trí $i$.** Thay vì xóa hàng, cột (đắt), ta cập nhật hàng $i$ thành khoảng cách của cụm **mới**, còn hàng $j$ đặt bằng $\infty$ và đánh dấu `hoat_dong[j] = False`. Mảng `nhan` nhớ chỉ số cụm theo quy ước của scipy: cụm tạo ở phép gộp thứ $t$ mang chỉ số $n+t$.
# - Với Ward, ma trận lưu $\delta=2\Delta$ (bình phương khoảng cách khi là hai điểm), nên chiều cao ghi vào $\mathbf{L}$ là $\sqrt{\delta}=\sqrt{2\Delta}$, cùng quy ước với scipy.
# - `cut_tree` dùng cấu trúc **tập rời rạc** (union-find): ban đầu mỗi nút là cha của chính nó; mỗi phép gộp trỏ gốc của hai cụm con vào nút mới $n+t$. `cha[a] = cha[cha[a]]` là *nén đường đi*, làm các lần tìm gốc sau nhanh hơn. Cuối cùng các mẫu có cùng gốc thuộc cùng cụm.
# ----------------------------------------------------------------------------------------------------


# ----------------------------------------------------------------------------------------------------
# ### 3.2. Ward trên 9 sinh viên: $J_K$ là tổng các $\Delta$
#
# Khoảng cách Ward $\Delta(\mathcal{A},\mathcal{B})=\dfrac{n_An_B}{n_A+n_B}\lVert\boldsymbol{\mu}_A-\boldsymbol{\mu}_B\rVert^2$ đúng bằng **mức tăng của $J$** khi gộp. Do đó sau $n-K$ phép gộp đầu tiên, $J_K=\sum_{t\le n-K}\Delta_t$.
# ----------------------------------------------------------------------------------------------------

from scipy.cluster.hierarchy import linkage, dendrogram
L9 = agglomerative(X9, "ward")
Delta = L9[:, 2] ** 2 / 2                              # chiều cao = sqrt(2 Delta)  =>  Delta = h^2 / 2
tieu_de("Ma trận liên kết Ward của 9 sinh viên (cột: cụm 1, cụm 2, chiều cao, số mẫu)")
print(L9)
print("\nDelta_t         :", np.round(Delta, 4))
print("J sau mỗi phép gộp (tổng tích lũy):", np.round(np.cumsum(Delta), 4))
print("J_K tính trực tiếp từ nhãn cắt cây (K = 9..1):",
      [round(float(tong_binh_phuong(X9, cut_tree(L9, K))[0]), 3) for K in range(9, 0, -1)])
for cd in ("single", "complete", "average", "ward"):
    ok = np.allclose(np.sort(agglomerative(X9, cd)[:, 2]), np.sort(linkage(X9, cd)[:, 2]))
    print(f"{cd:9s} chiều cao trùng scipy: {ok}")
c_ward3 = cut_tree(L9, 3)
print("\nCắt ở K=3, nhãn sinh viên 1..9:", c_ward3, "| J =", round(tong_binh_phuong(X9, c_ward3)[0], 4))
print("Cắt ở K=2: J =", round(tong_binh_phuong(X9, cut_tree(L9, 2))[0], 3), " (tốt nhất K-means là 23.35: Ward tham lam nên kém hơn)")


# ----------------------------------------------------------------------------------------------------
# ### 3.3. Dendrogram và mức cắt
#
# Ma trận $\mathbf{L}$ của ta có đúng định dạng của scipy nên truyền thẳng vào `dendrogram`. Trục dọc là $\sqrt{2\Delta}$; đường ngang cắt ở $h=4$ cho $K=3$ cụm. Lưu ý: **chỉ độ cao có ý nghĩa**; thứ tự trái phải của các lá là tùy ý.
# ----------------------------------------------------------------------------------------------------

fig, ax = plt.subplots(1, 2, figsize=(10, 3.6), gridspec_kw={"width_ratios": [1.15, 1]})
dendrogram(L9, ax=ax[0], labels=[str(i) for i in range(1, 10)], color_threshold=4.0, above_threshold_color="#555")
ax[0].axhline(4.0, ls="--", c="k", lw=1)
ax[0].set_ylabel("Khoảng cách gộp $\\sqrt{2\\Delta}$"); ax[0].set_title("(a) Dendrogram Ward, cắt ở h = 4")
ax[1].bar(range(1, 9), Delta, color=["#9ecae1"] * 6 + [MAU[0]] * 2)
for t, v in enumerate(Delta):
    ax[1].text(t + 1, v + 1, f"{v:.2f}", ha="center", fontsize=8)
ax[1].set_xlabel("Phép gộp thứ t"); ax[1].set_ylabel("$\\Delta_t$ (mức tăng của J)")
ax[1].set_title("(b) Hai phép gộp cuối tăng vọt")
hien_hinh("hinh09_dendrogram")


# ----------------------------------------------------------------------------------------------------
# ### 3.4. Bốn cách đo khoảng cách giữa hai cụm
#
# **Single** nối chuỗi nên bắt được hình dạng tự do nhưng dễ bị nhiễu bắc cầu; **complete** tạo cụm gọn nhưng cắt cụm lớn; **average** là thỏa hiệp; **Ward** ưu tiên cụm tròn cùng cỡ. Ta thử trên hai nửa vòng trăng và trên ba khối cùng 25 điểm nhiễu. ARI (mục 7.3) ở hàng dưới chỉ tính trên các điểm thuộc ba khối.
# ----------------------------------------------------------------------------------------------------

Mo, y_mo = make_moons(200, noise=0.07, random_state=0)
rng1 = np.random.default_rng(1)
KHOI = np.vstack([rng1.normal([0, 0], 0.7, (150, 2)), rng1.normal([4, 0], 0.45, (80, 2)), rng1.normal([2, 3.8], 0.4, (40, 2))])
NHIEU = np.c_[rng1.uniform(-2, 6, 25), rng1.uniform(-2, 5.5, 25)]
B3 = np.vstack([KHOI, NHIEU]); y_B3 = np.r_[np.zeros(150), np.ones(80), 2 * np.ones(40), -np.ones(25)].astype(int)

fig, ax = plt.subplots(2, 4, figsize=(11, 5.4))
tong_ket = {}
for j, cd in enumerate(("single", "complete", "average", "ward")):
    for r, (D_, y_, K_) in enumerate([(Mo, y_mo, 2), (B3, y_B3, 3)]):
        nhan = cut_tree(agglomerative(D_, cd), K_)
        thuc = y_ >= 0
        a_ = ari(ngau_nhien_hoa(y_[thuc], nhan[thuc]))
        tong_ket[(r, cd)] = a_
        ax[r, j].scatter(*D_.T, c=[MAU[k] for k in nhan], s=7)
        ax[r, j].set_title(f"{cd}: ARI = {a_:.2f}", fontsize=9); ax[r, j].set_xticks([]); ax[r, j].set_yticks([])
ax[0, 0].set_ylabel("Hai nửa vòng trăng"); ax[1, 0].set_ylabel("3 khối + nhiễu")
hien_hinh("hinh10_cac_cach_do")
print("ARI hai nửa vòng trăng:", {cd: round(tong_ket[(0, cd)], 2) for cd in ("single", "complete", "average", "ward")})
print("ARI 3 khối + nhiễu    :", {cd: round(tong_ket[(1, cd)], 2) for cd in ("single", "complete", "average", "ward")})


# ----------------------------------------------------------------------------------------------------
# ## Mục 4. Gom cụm dựa trên mật độ: DBSCAN và mean-shift
#
# **Ý tưởng:** cụm là **vùng đông đặc** ngăn cách bởi vùng thưa. DBSCAN dùng hai tham số: bán kính $\varepsilon$ và $\text{minPts}$. Với mỗi mẫu $i$ gọi $m_i=\lvert\{j:\lVert\mathbf{x}_i-\mathbf{x}_j\rVert\le\varepsilon\}\rvert$ (kể cả chính nó), tức $\mathbf{m}=\mathbf{B}\mathbf{1}_n$ với **ma trận láng giềng** $\mathbf{B}$ ($b_{ij}=1$ nếu hai mẫu cách nhau không quá $\varepsilon$). Khi đó:
#
# - **điểm lõi:** $m_i\ge\text{minPts}$;
# - **điểm biên:** không lõi nhưng là láng giềng của một điểm lõi;
# - **điểm nhiễu:** còn lại (nhãn $-1$).
#
# Cụm là các điểm lõi nối nhau qua láng giềng, cộng các điểm biên của chúng.
#
# **Mean-shift** nhìn ước lượng mật độ nhân $\hat{p}_h$ như địa hình và cho mỗi điểm **leo lên đỉnh**: $\mathbf{Q}^{(t+1)}=\operatorname{diag}(\boldsymbol{\Phi}\mathbf{1}_n)^{-1}\boldsymbol{\Phi}\mathbf{X}$ với $\phi_{ij}=\exp(-\lVert\mathbf{q}_i-\mathbf{x}_j\rVert^2/2h^2)$. Công thức này **cùng dạng** với cập nhật tâm của K-means nhưng dùng trọng số **mềm**.
#
# ### 4.1. Cài đặt
# ----------------------------------------------------------------------------------------------------

def dbscan(X, eps, min_pts):
    """DBSCAN dạng ma trận. Trả về (nhãn cụm, với -1 là nhiễu; vector bool điểm lõi)."""
    n = len(X)
    B = np.maximum(sq_dist(X, X), 0) <= eps ** 2      # ma trận láng giềng n x n (kể cả chính nó)
    m = B.sum(axis=1)                                 # m_i = số láng giềng; m = B 1
    loi = m >= min_pts
    nhan = -np.ones(n, dtype=int)
    k = 0
    for i in np.where(loi)[0]:
        if nhan[i] != -1:
            continue                                  # điểm lõi này đã thuộc một cụm
        nhan[i] = k
        hang_doi = deque([i])
        while hang_doi:                               # lan truyền theo chiều rộng (BFS)
            p = hang_doi.popleft()
            for q in np.where(B[p])[0]:
                if nhan[q] == -1:
                    nhan[q] = k                       # lõi hoặc biên đều nhận nhãn cụm
                    if loi[q]:
                        hang_doi.append(q)            # nhưng chỉ điểm LÕI mới tiếp tục lan
        k += 1
    return nhan, loi

def kde(G, X, h):
    """Ước lượng mật độ nhân Gauss tại các điểm G (m x d) từ dữ liệu X (n x d)."""
    n, d = X.shape
    Phi = np.exp(-sq_dist(G, X) / (2 * h ** 2))       # m x n
    return Phi.sum(axis=1) / (n * (2 * np.pi * h ** 2) ** (d / 2))

def mean_shift(X, h, max_iter=500, tol=1e-4):
    """Mean-shift nhân Gauss. Trả về (nhãn, các đỉnh, số vòng)."""
    Q = X.copy()
    for t in range(max_iter):
        Phi = np.exp(-sq_dist(Q, X) / (2 * h ** 2))               # trọng số mềm n x n
        Q_moi = (Phi @ X) / Phi.sum(axis=1, keepdims=True)         # diag(Phi 1)^-1 Phi X
        dich = np.abs(Q_moi - Q).max()
        Q = Q_moi
        if dich < tol:
            break
    dinh, nhan = [], np.zeros(len(X), dtype=int)                  # gộp các đỉnh cách nhau dưới h/2
    for i, q in enumerate(Q):
        for k, d_ in enumerate(dinh):
            if np.linalg.norm(q - d_) < h / 2:
                nhan[i] = k; break
        else:
            dinh.append(q); nhan[i] = len(dinh) - 1
    return nhan, np.array(dinh), t + 1
print("Đã định nghĩa dbscan, kde, mean_shift")


# ----------------------------------------------------------------------------------------------------
# **Giải thích những dòng khó.**
#
# - `B = sq_dist(X, X) <= eps**2`: so sánh **bình phương** khoảng cách với $\varepsilon^2$ để khỏi lấy căn. Kết quả là ma trận boolean $n\times n$; `B.sum(axis=1)` đếm số `True` mỗi hàng, tức $\mathbf{m}=\mathbf{B}\mathbf{1}_n$.
# - **Chỉ điểm lõi mới lan** (`if loi[q]: hang_doi.append(q)`): điểm biên được gán nhãn nhưng không được đưa vào hàng đợi. Chính dòng này **chặn hiệu ứng chuỗi** của single linkage: một dãy điểm nhiễu thưa không thể bắc cầu giữa hai cụm.
# - `deque` + `popleft()` là hàng đợi cho tìm kiếm theo chiều rộng; mỗi điểm được xét một lần nên thời gian chủ yếu nằm ở việc dựng $\mathbf{B}$.
# - Trong `mean_shift`, `Phi @ X` cho **tổng có trọng số** các điểm dữ liệu cho mọi vị trí hiện tại cùng lúc; `Phi.sum(axis=1, keepdims=True)` là tổng trọng số, chia hàng theo hàng. Với nhân Gauss, bước này là một bước leo dốc theo $\nabla\ln\hat{p}_h$ với bước nhảy $h^2$ **tự điều chỉnh** nên không cần learning rate.
# ----------------------------------------------------------------------------------------------------


# ----------------------------------------------------------------------------------------------------
# ### 4.2. Ví dụ tính tay: 9 sinh viên, $\varepsilon=2$, $\text{minPts}=3$ (Hình 13)
#
# Điểm lõi phải là sinh viên $4,7,8,9$; điểm biên là $5,6$; nhiễu là $1,2,3$. Khi $\varepsilon\ge\sqrt5\approx2{,}236$ các cặp $(3,6)$ và $(5,7)$ trở thành láng giềng nên mọi điểm gộp thành một cụm.
# ----------------------------------------------------------------------------------------------------

D2_9 = np.maximum(sq_dist(X9, X9), 0)
B9 = (D2_9 <= 2.0 ** 2).astype(int)
print("Ma trận láng giềng B (eps = 2):\n", B9)
print("m = B 1 =", B9.sum(axis=1))
nhan9, loi9 = dbscan(X9, eps=2.0, min_pts=3)
print("Điểm lõi (sinh viên):", np.where(loi9)[0] + 1, "| nhãn cụm (-1 là nhiễu):", nhan9)

tieu_de("Độ nhạy với eps (minPts = 3)")
for eps in (1.0, 1.5, 2.0, 2.3):
    nh, lo = dbscan(X9, eps, 3)
    print(f"eps = {eps}: {nh.max() + 1} cụm, {(nh == -1).sum()} nhiễu, {lo.sum()} điểm lõi")

fig, ax = plt.subplots(1, 2, figsize=(9, 3.6), sharey=True)
for a, eps in zip(ax, (2.0, 2.3)):
    nh, lo = dbscan(X9, eps, 3)
    for i in range(9):
        for j in range(i + 1, 9):
            if D2_9[i, j] <= eps ** 2:
                a.plot(*X9[[i, j]].T, c="#999", lw=1, zorder=1)
    for i in np.where(lo)[0]:
        a.add_patch(plt.Circle(X9[i], eps, fill=False, ls="--", lw=.8, ec="#bbb"))
    for i, (u, v) in enumerate(X9):
        if nh[i] < 0:
            a.scatter(u, v, marker="x", c="#444", s=70, zorder=3)
        else:
            a.scatter(u, v, marker="o" if lo[i] else "D", c=MAU[nh[i] % 8], s=80, edgecolor="k", zorder=3)
        a.annotate(str(i + 1), (u, v), xytext=(6, 6), textcoords="offset points", fontsize=8)
    a.set_xlim(-1, 13); a.set_ylim(-2.5, 7.5); a.set_aspect("equal")
    a.set_title(f"eps = {eps}, minPts = 3 (tròn = lõi, thoi = biên, x = nhiễu)", fontsize=9)
hien_hinh("hinh13_dbscan_9sv")


# ----------------------------------------------------------------------------------------------------
# ### 4.3. Hai vòng đồng tâm cùng nhiễu: $\varepsilon$ quyết định tất cả (Hình 15)
#
# K-means không tách được (ô Voronoi lồi), single linkage bị nhiễu bắc cầu; DBSCAN thì tách đúng. Đồ thị **k-distance** (khoảng cách tới láng giềng thứ $\text{minPts}-1$, sắp tăng dần) giúp chọn $\varepsilon$ ở khuỷu tay vì điểm $i$ là lõi khi và chỉ khi $\kappa_i\le\varepsilon$.
# ----------------------------------------------------------------------------------------------------

fig, ax = plt.subplots(1, 4, figsize=(15, 3.6))
for a, eps in zip(ax[:3], (0.1, 0.2, 0.3)):
    nh, lo = dbscan(C2, eps, 5)
    for k in sorted(set(nh)):
        mk = nh == k
        a.scatter(*C2[mk].T, c="#444" if k < 0 else MAU[k % 8], marker="x" if k < 0 else "o", s=14 if k < 0 else 8)
    thuc = y_C >= 0
    a.set_title(f"eps = {eps}: {nh.max() + 1} cụm, {(nh == -1).sum()} nhiễu\nARI = {ari(ngau_nhien_hoa(y_C[thuc], np.unique(nh[thuc], return_inverse=True)[1])):.2f}", fontsize=9)
    a.set_xticks([]); a.set_yticks([]); a.set_aspect("equal")
D_c = np.sqrt(np.maximum(sq_dist(C2, C2), 0))
kd = np.sort(np.sort(D_c, axis=1)[:, 4])               # cột 0 là chính nó, cột 4 là láng giềng thứ 4 (minPts = 5)
ax[3].plot(kd, c=MAU[1]); ax[3].axhline(0.2, ls="--", c="k", lw=1); ax[3].set_ylim(0, 0.6)
ax[3].set_xlabel("điểm, sắp theo khoảng cách tăng"); ax[3].set_title("Đồ thị k-distance (k = 4)")
hien_hinh("hinh15_eps_vong_dong_tam")

from sklearn.cluster import KMeans
c_km = KMeans(2, n_init=10, random_state=0).fit_predict(C2)
thuc = y_C >= 0
print("ARI trên các điểm thuộc hai vòng: K-means =", round(ari(ngau_nhien_hoa(y_C[thuc], c_km[thuc])), 3),
      "| DBSCAN(eps=0.2) =", round(ari(ngau_nhien_hoa(y_C[thuc], np.unique(dbscan(C2, 0.2, 5)[0][thuc], return_inverse=True)[1])), 3))


# ----------------------------------------------------------------------------------------------------
# ### 4.4. Mean-shift: leo lên đỉnh mật độ
#
# Một bước leo của sinh viên 5 tại $\mathbf{q}=(7,2)$ với $h=1$ (ví dụ tính tay mục 4.3) cho vị trí mới $\approx(6{,}876;\ 2{,}175)$. Số đỉnh tìm được phụ thuộc $h$: $h$ nhỏ cho nhiều đỉnh, $h$ lớn gộp lại, nên $h$ đóng vai trò của $K$.
# ----------------------------------------------------------------------------------------------------

h = 1.0
phi = np.exp(-D2_9[4] / (2 * h ** 2))                    # trọng số Gauss từ sinh viên 5 tới 9 sinh viên
print("trọng số:", np.round(phi, 4), "| tổng =", round(phi.sum(), 4))
print("vị trí mới của sinh viên 5 sau 1 bước:", (phi @ X9) / phi.sum())

tieu_de("Số đỉnh theo độ rộng h")
for h_ in (0.7, 1.0, 1.5, 2.0):
    nh, dinh, so_vong = mean_shift(X9, h_)
    print(f"9 sinh viên, h = {h_}: {len(dinh)} đỉnh")
for h_ in (0.4, 0.6, 1.0, 1.6):
    nh, dinh, so_vong = mean_shift(P, h_)
    print(f"600 sinh viên, h = {h_}: {len(dinh)} đỉnh, kích thước cụm = {np.bincount(nh)}")

# Quỹ đạo leo dốc của 9 sinh viên (h = 1) trên đường đồng mức của mật độ ước lượng
Q = X9.copy(); duong = [Q.copy()]
for _ in range(60):
    Phi = np.exp(-sq_dist(Q, X9) / 2.0); Q = (Phi @ X9) / Phi.sum(1, keepdims=True); duong.append(Q.copy())
duong = np.array(duong)
gx, gy = np.meshgrid(np.linspace(-1, 12, 200), np.linspace(-2, 7, 160))
fig, ax = plt.subplots(1, 2, figsize=(9.5, 3.8))
ax[0].contourf(gx, gy, kde(np.c_[gx.ravel(), gy.ravel()], X9, 1.0).reshape(gx.shape), levels=8, cmap="Greys", alpha=.55)
for i in range(9):
    ax[0].plot(duong[:, i, 0], duong[:, i, 1], c=MAU[1], lw=1.2)
ax[0].scatter(*X9.T, c=MAU[0], s=45, edgecolor="k", zorder=3); ax[0].scatter(*duong[-1].T, marker="*", c="k", s=130, zorder=4)
ax[0].set_title("(a) 9 sinh viên, h = 1: ba đỉnh (sao)")
nh, dinh, _ = mean_shift(P, 0.6)
ax[1].scatter(*P.T, c=[MAU[k] for k in nh], s=7); ax[1].scatter(*dinh.T, marker="*", c="k", s=170, edgecolor="w", zorder=4)
ax[1].set_title("(b) 600 sinh viên, h = 0.6: ba đỉnh")
hien_hinh("hinh14_mean_shift")


# ----------------------------------------------------------------------------------------------------
# ## Mục 5. Mô hình hỗn hợp Gauss và thuật toán EM
#
# **Mô hình sinh:** chọn thành phần $k$ với xác suất $\pi_k$ rồi sinh $\mathbf{x}\sim\mathcal{N}(\boldsymbol{\mu}_k,\boldsymbol{\Sigma}_k)$, nên $p(\mathbf{x})=\sum_k\pi_k\,\mathcal{N}(\mathbf{x}\mid\boldsymbol{\mu}_k,\boldsymbol{\Sigma}_k)$. Biến ẩn $\mathbf{Z}$ không quan sát được nên ta dùng **ma trận trách nhiệm** $\boldsymbol{\Gamma}$ ($\gamma_{ik}=P(z_{ik}=1\mid\mathbf{x}_i)$, mỗi hàng cộng bằng $1$, cùng vai trò với $\mathbf{P}$ của Softmax).
#
# **EM** luân phiên hai bước (log-likelihood $\ell$ không giảm qua mỗi vòng):
#
# - **Bước E:** $s_{ik}=\ln\pi_k+\ln\mathcal{N}(\mathbf{x}_i\mid\boldsymbol{\mu}_k,\boldsymbol{\Sigma}_k)$, $\ \boldsymbol{\Gamma}=\operatorname{softmax}_{\text{theo hàng}}(\mathbf{S})$.
# - **Bước M:** $\boldsymbol{\pi}=\frac1n\boldsymbol{\Gamma}^T\mathbf{1}$, $\ \mathbf{M}=\mathbf{N}^{-1}\boldsymbol{\Gamma}^T\mathbf{X}$ với $\mathbf{N}=\operatorname{diag}(\boldsymbol{\Gamma}^T\mathbf{1})$, $\ \boldsymbol{\Sigma}_k=\frac1{N_k}\sum_i\gamma_{ik}(\mathbf{x}_i-\boldsymbol{\mu}_k)^T(\mathbf{x}_i-\boldsymbol{\mu}_k)$.
#
# Công thức $\mathbf{M}=\mathbf{N}^{-1}\boldsymbol{\Gamma}^T\mathbf{X}$ **chính là** của K-means với $\mathbf{Z}$ thay bằng $\boldsymbol{\Gamma}$.
#
# ### 5.1. Cài đặt
# ----------------------------------------------------------------------------------------------------

def log_gauss(X, mu, Sigma):
    """ln N(x_i | mu, Sigma) cho mọi hàng của X, dùng phân tích Cholesky Sigma = L L^T."""
    d = X.shape[1]
    L = np.linalg.cholesky(Sigma)
    z = np.linalg.solve(L, (X - mu).T)                    # z = L^{-1} (x - mu)^T, kích thước d x n
    return -0.5 * (d * np.log(2 * np.pi) + (z ** 2).sum(axis=0)) - np.log(np.diag(L)).sum()

def e_step(X, pi, M, Sigmas):
    """Bước E: trả về Gamma (n x K) và log-likelihood ell."""
    K = len(pi)
    S = np.column_stack([np.log(pi[k]) + log_gauss(X, M[k], Sigmas[k]) for k in range(K)])   # ma trận điểm số S
    m = S.max(axis=1, keepdims=True)
    lse = m[:, 0] + np.log(np.exp(S - m).sum(axis=1))     # log-sum-exp: ln p(x_i) = ln sum_k e^{s_ik}
    return np.exp(S - lse[:, None]), lse.sum()            # softmax theo hàng, và ell = sum_i ln p(x_i)

def m_step(X, Gamma, dang="full", reg=1e-6):
    """Bước M: công thức đóng có trọng số Gamma. dang: 'full', 'diag', 'spherical' hoặc 'tied'."""
    n, d = X.shape
    K = Gamma.shape[1]
    Nk = Gamma.sum(axis=0)                                # số mẫu hiệu dụng N_k (tổng cột của Gamma)
    pi = Nk / n
    M = (Gamma.T @ X) / Nk[:, None]                       # M = N^{-1} Gamma^T X
    S_day_du = []
    for k in range(K):
        Xc = X - M[k]
        S_day_du.append((Gamma[:, k, None] * Xc).T @ Xc / Nk[k])    # hiệp phương sai có trọng số gamma
    if dang == "full":
        Sig = S_day_du
    elif dang == "diag":
        Sig = [np.diag(np.diag(S)) for S in S_day_du]
    elif dang == "spherical":
        Sig = [np.eye(d) * np.trace(S) / d for S in S_day_du]
    else:                                                 # tied: trung bình có trọng số các hiệp phương sai
        S_chung = sum(Nk[k] * S_day_du[k] for k in range(K)) / n
        Sig = [S_chung] * K
    return pi, M, [S + reg * np.eye(d) for S in Sig]     # reg: điều chuẩn chống suy biến

def n_params(K, d, dang):
    cov = {"full": K * d * (d + 1) // 2, "tied": d * (d + 1) // 2, "diag": K * d, "spherical": K}[dang]
    return (K - 1) + K * d + cov

def em(X, K, dang="full", init_labels=None, params0=None, max_iter=300, tol=1e-8, seed=0, reg=1e-6):
    """EM. Khởi tạo bằng tham số params0 = (pi, M, Sigmas) hoặc bằng nhãn (ví dụ từ K-means)."""
    n, d = X.shape
    if params0 is not None:
        pi, M, Sig = params0
    else:
        if init_labels is None:
            init_labels = np.random.default_rng(seed).integers(K, size=n)
        pi, M, Sig = m_step(X, np.eye(K)[init_labels], dang, reg)   # Gamma ban đầu là gán cứng
    lich_su = []
    for t in range(max_iter):
        Gamma, ll = e_step(X, pi, M, Sig)
        lich_su.append(ll)
        if t > 0 and ll - lich_su[-2] < tol:
            break
        pi, M, Sig = m_step(X, Gamma, dang, reg)
    return dict(pi=pi, M=M, Sigma=Sig, Gamma=Gamma, ll=lich_su[-1], hist=lich_su, dang=dang)

def bic(ll, K, d, n, dang):
    return -2 * ll + n_params(K, d, dang) * np.log(n)

def em_tot_nhat(X, K, dang="full", n_init=5, reg=1e-6, seed=0):
    """Chạy EM n_init lần, mỗi lần khởi tạo bằng K-means (k-means++), giữ lần có log-likelihood lớn nhất."""
    rng = np.random.default_rng(seed)
    tot = None
    for _ in range(n_init):
        c0 = kmeans_once(X, K, init_kmeanspp(X, K, rng))[0]
        r = em(X, K, dang, init_labels=c0, max_iter=300, tol=1e-7, reg=reg)
        if tot is None or r["ll"] > tot["ll"]:
            tot = r
    return tot
print("Đã định nghĩa log_gauss, e_step, m_step, em, bic, em_tot_nhat")


# ----------------------------------------------------------------------------------------------------
# **Giải thích những dòng khó.**
#
# - **Cholesky** (`log_gauss`): với $\boldsymbol{\Sigma}=\mathbf{L}\mathbf{L}^T$ ($\mathbf{L}$ tam giác dưới), dạng toàn phương $(\mathbf{x}-\boldsymbol{\mu})\boldsymbol{\Sigma}^{-1}(\mathbf{x}-\boldsymbol{\mu})^T=\lVert\mathbf{L}^{-1}(\mathbf{x}-\boldsymbol{\mu})^T\rVert^2$, nên chỉ cần giải một hệ tam giác (`solve`) thay vì nghịch đảo $\boldsymbol{\Sigma}$, ổn định và nhanh hơn. Đồng thời $\ln\lvert\boldsymbol{\Sigma}\rvert=2\sum_j\ln L_{jj}$, nên $-\tfrac12\ln\lvert\boldsymbol{\Sigma}\rvert=-\sum_j\ln L_{jj}$ (dòng cuối của hàm). Nếu $\boldsymbol{\Sigma}$ không xác định dương, `cholesky` báo lỗi: đó là lý do ta thêm `reg`.
# - **Log-sum-exp** (`e_step`): $\gamma_{ik}=e^{s_{ik}}/\sum_je^{s_{ij}}$ nhưng $s_{ik}$ có thể rất âm (ví dụ $-800$), khi đó $e^{s}$ **tràn dưới về $0$** và chia cho $0$. Mẹo: trừ $m_i=\max_ks_{ik}$ trước khi lấy mũ, vì $\ln\sum_je^{s_{ij}}=m_i+\ln\sum_je^{s_{ij}-m_i}$ và các số hạng $e^{s-m}\le1$, trong đó có ít nhất một số hạng bằng $1$, nên tổng không bao giờ bằng $0$. Biến `lse` vừa là mẫu số của softmax vừa là $\ln p(\mathbf{x}_i)$; cộng chúng lại là $\ell$.
# - `(Gamma[:, k, None] * Xc).T @ Xc`: nhân từng hàng của $\mathbf{X}_c$ với $\gamma_{ik}$ (phát sóng cột), rồi `.T @ Xc` cho $\sum_i\gamma_{ik}(\mathbf{x}_i-\boldsymbol{\mu}_k)^T(\mathbf{x}_i-\boldsymbol{\mu}_k)$, một ma trận $d\times d$.
# - Bốn dạng hiệp phương sai chỉ là các cách "làm gọn" $\boldsymbol{\Sigma}_k^{\text{đầy đủ}}$: giữ đường chéo (`diag`), lấy trung bình các phần tử đường chéo (`spherical`), hoặc lấy trung bình có trọng số cho mọi thành phần (`tied`).
# ----------------------------------------------------------------------------------------------------


# ----------------------------------------------------------------------------------------------------
# ### 5.2. Ví dụ tính tay: 9 sinh viên, hiệp phương sai dạng cầu
#
# Khởi tạo như Lloyd ở mục 2.2: tâm là sinh viên 1, 5, 6, $\sigma_k^2=1$, $\pi_k=\tfrac13$. Sinh viên 3 có $r_{30}=r_{32}=5$ (hòa) nên nhận trách nhiệm $0{,}5/0{,}5$: gán mềm giữ lại sự bất định mà gán cứng bỏ đi.
# ----------------------------------------------------------------------------------------------------

pi0 = np.ones(3) / 3
M0 = X9[[0, 4, 5]].copy()
Sig0 = [np.eye(2)] * 3
Gamma, ll = e_step(X9, pi0, M0, Sig0)
print("Bước E, vòng 1: Gamma =\n", Gamma.round(3))
print("log-likelihood =", round(ll, 3))
pi1, M1, Sig1 = m_step(X9, Gamma, "spherical")
print("\nBước M, vòng 1: N_k =", Gamma.sum(0).round(3), "| pi =", pi1.round(3))
print("M =\n", M1.round(3))
print("sigma^2 =", [round(float(S[0, 0]), 3) for S in Sig1])

r1 = em(X9, 3, "spherical", params0=(pi0, M0, Sig0), max_iter=100)
tieu_de("EM đến hội tụ từ khởi tạo của Lloyd")
print("ell qua các vòng:", np.round(r1["hist"], 3), "(tăng đơn điệu)")
print("cụm cứng (sinh viên 1..9):", r1["Gamma"].argmax(1), "-> cực đại địa phương {1,2,3}, {5,7,8,9}, {4,6}")

c_km9 = kmeans(X9, 3, n_init=10)[0]
r2 = em(X9, 3, "spherical", init_labels=c_km9, max_iter=100)
print("\nKhởi tạo từ K-means: ell =", round(r2["ll"], 4), "(cao hơn", round(r1["ll"], 4), ")")
print("tâm cụm:\n", r2["M"].round(2), "\nphương sai:", [round(float(S[0, 0]), 3) for S in r2["Sigma"]])
# Khi CÓ nhãn: cùng hàm m_step nhưng thay Gamma bằng ma trận one-hot Y => ước lượng của QDA dạng cầu
pi_y, M_y, Sig_y = m_step(X9, np.eye(3)[y9], "spherical")
print("\nCó nhãn (QDA cầu): phương sai", [round(float(S[0, 0]), 3) for S in Sig_y], "| tâm:\n", M_y.round(2))


# ----------------------------------------------------------------------------------------------------
# ### 5.3. Gán mềm và các vòng EM trên 600 sinh viên (Hình 18, 20)
#
# Ta chạy EM đầy đủ $K=3$, khởi tạo bằng K-means, và vẽ **màu trộn theo $\boldsymbol{\Gamma}$**: điểm ở vùng chồng lấn có màu pha. Rồi chạy lại từ một khởi tạo xấu (ba tâm gần nhau, hiệp phương sai lớn) để thấy $\ell$ tăng đơn điệu.
# ----------------------------------------------------------------------------------------------------

def ve_elip(a, mu, S, mau="k", ks=(1, 2)):
    """Vẽ elip k-sigma của Gauss N(mu, S): trục theo vector riêng, độ dài theo căn giá trị riêng."""
    w, v = np.linalg.eigh(S)
    goc = np.degrees(np.arctan2(v[1, 1], v[0, 1]))
    for k in ks:
        a.add_patch(Ellipse(mu, 2 * k * np.sqrt(w[1]), 2 * k * np.sqrt(w[0]), angle=goc, fill=False, ec=mau, lw=1.4))

ck = kmeans(P, 3, n_init=10)[0]
rP = em(P, 3, "full", init_labels=ck, max_iter=500, tol=1e-7)
o = np.argsort(rP["M"][:, 0])                                   # sắp theo x1 cho dễ đọc
print("số vòng:", len(rP["hist"]), "| ell =", round(rP["ll"], 2), "(scikit-learn cho -2240.51)")
print("pi =", rP["pi"][o].round(3), "\nM =\n", rP["M"][o].round(2))
mg = rP["Gamma"].max(1)
print(f"Số sinh viên có max gamma < 0.9: {(mg < 0.9).sum()}, < 0.6: {(mg < 0.6).sum()}")

RGB = np.array([[224, 123, 0], [123, 63, 160], [10, 147, 150]]) / 255
fig, ax = plt.subplots(2, 3, figsize=(11.5, 7))
ax = ax.ravel()
ax[0].scatter(*P.T, c=[MAU[k] for k in ck], s=7); ax[0].set_title("(a) K-means: gán cứng Z")
ax[1].scatter(*P.T, c=np.clip(rP["Gamma"][:, o] @ RGB, 0, 1), s=7); ax[1].set_title("(b) Hỗn hợp Gauss: màu trộn theo Gamma")
sc = ax[2].scatter(*P.T, c=mg, s=7, cmap="viridis", vmin=0.4, vmax=1); ax[2].set_title("(c) Độ chắc chắn max gamma"); plt.colorbar(sc, ax=ax[2])

pa = (np.ones(3) / 3, np.array([[5.3, 3.2], [6.0, 2.5], [6.7, 2.9]]), [np.eye(2) * 1.5] * 3)   # khởi tạo xấu
lich_su, anh_chup = [], {}
for t in range(60):
    G_, ll_ = e_step(P, *pa); lich_su.append(ll_)
    if t in (0, 5, 15):
        anh_chup[t] = (pa[1].copy(), [s.copy() for s in pa[2]], G_.copy())
    pa = m_step(P, G_, "full", 1e-6)
for a, t in zip(ax[3:5], (0, 15)):
    M_, S_, G_ = anh_chup[t]
    a.scatter(*P.T, c=np.clip(G_ @ RGB, 0, 1), s=6)
    for k in range(3):
        ve_elip(a, M_[k], S_[k]); a.scatter(*M_[k], marker="X", c="k", s=60, edgecolor="w")
    a.set_title(f"Vòng {t + 1}: ell = {lich_su[t]:.0f}"); a.set_xlim(-1, 12); a.set_ylim(-1, 8)
ax[5].plot(range(1, 61), lich_su, "o-", ms=3, c=MAU[1]); ax[5].set_xlabel("vòng lặp"); ax[5].set_title("ell tăng đơn điệu")
hien_hinh("hinh18_20_gan_mem_em")
print("ell không giảm ở mọi vòng:", bool(np.all(np.diff(lich_su) > -1e-9)))


# ----------------------------------------------------------------------------------------------------
# ### 5.4. K-means là trường hợp giới hạn $\sigma^2\to0$ của EM cầu
#
# Khi $\boldsymbol{\Sigma}_k=\sigma^2\mathbf{I}$ và $\pi_k=\tfrac1K$ cố định, bước E trở thành $\boldsymbol{\Gamma}=\operatorname{softmax}(-\mathbf{R}/2\sigma^2)$: một softmax với **nhiệt độ** $2\sigma^2$. Khi $\sigma^2\to0$, softmax thành $\arg\min$: gán cứng của K-means. Bảng dưới tính cho sinh viên 4 (có $\mathbf{r}=(17,2,1)$ tới ba tâm đầu ở mục 2.2).
# ----------------------------------------------------------------------------------------------------

def softmax_hang(S):
    S = S - S.max(axis=1, keepdims=True)                 # trừ max để ổn định số (cùng mẹo log-sum-exp)
    E = np.exp(S)
    return E / E.sum(axis=1, keepdims=True)

r_sv4 = np.array([[17.0, 2.0, 1.0]])
print("sigma^2      gamma_40  gamma_41  gamma_42")
for s2 in (4, 1, 0.25, 0.01):
    print(f"{s2:6.2f}   ", softmax_hang(-r_sv4 / (2 * s2)).round(4)[0])


# ----------------------------------------------------------------------------------------------------
# ### 5.5. Chọn $K$ và dạng hiệp phương sai bằng BIC; hiện tượng suy biến (Hình 22, 23)
#
# $\text{BIC}=-2\ell+p\ln n$ (nhỏ hơn là tốt). Có một cái bẫy: $\ell$ **không bị chặn trên**. Một thành phần co về một điểm dữ liệu (hoặc nhiều điểm trùng một giá trị) làm $\ell\to+\infty$. Bộ $600$ sinh viên có $38$ điểm có $x_2$ **đúng bằng $0$** (do ta cắt giá trị âm), nên với điều chuẩn nhỏ $10^{-6}$ một thành phần dạng chéo sẽ co dọc $x_2=0$ và BIC thấp giả tạo. Điều chuẩn $0{,}05$ loại bỏ hiện tượng đó.
# ----------------------------------------------------------------------------------------------------

dangs = ("spherical", "diag", "tied", "full")
def luoi_bic(reg, Kmax=6):
    kq = {}
    for K in range(1, Kmax + 1):
        c0 = kmeans(P, K, n_init=5)[0]
        for dang in dangs:
            r = em(P, K, dang, init_labels=c0, max_iter=300, tol=1e-7, reg=reg)
            kq[(K, dang)] = bic(r["ll"], K, 2, len(P), dang)
    return kq

for reg in (1e-6, 0.05):
    kq = luoi_bic(reg)
    tot = min(kq, key=kq.get)
    tieu_de(f"BIC với reg = {reg}")
    print("  K " + "".join(f"{d:>11s}" for d in dangs))
    for K in range(1, 7):
        print(f"{K:3d} " + "".join(f"{kq[(K, d)]:11.1f}" for d in dangs))
    print("-> nhỏ nhất:", tot, round(kq[tot], 1))
    if reg == 1e-6:
        kq_xau = kq

# Soi thành phần suy biến của mô hình "chéo, K = 4" với reg = 1e-6
c4 = kmeans(P, 4, n_init=5)[0]
r4 = em(P, 4, "diag", init_labels=c4, max_iter=300, tol=1e-7, reg=1e-6)
print("\nN_k =", r4["Gamma"].sum(0).round(1), "| phương sai theo x2:", [float(f"{S[1, 1]:.1e}") for S in r4["Sigma"]])
print("Số sinh viên có x2 đúng bằng 0:", int((P[:, 1] == 0).sum()), "-> một thành phần co dọc x2 = 0 (suy biến)")


# ----------------------------------------------------------------------------------------------------
# ## Mục 6. Phân tích cơ chế học của các mô hình gom cụm
#
# Mục này trả lời: vì sao kết quả gom cụm đôi khi không đáng tin, và kiểm tra bằng cách nào.
#
# ### 6.1. Hàm mục tiêu không lồi (Hình 25a)
#
# Với $\mathbf{Z}$ cố định, $J$ lồi theo $\mathbf{M}$. Nhưng khi **khử $\mathbf{Z}$** (mỗi điểm chọn tâm gần nhất) ta được $g(\mathbf{M})=\sum_i\min_k\lVert\mathbf{x}_i-\boldsymbol{\mu}_k\rVert^2$ là cực tiểu của nhiều hàm lồi, **không lồi**. Chứng minh gọn: $g(\boldsymbol{\Pi}^T\mathbf{M})=g(\mathbf{M})$, nhưng nếu $g$ lồi thì giá trị ở **điểm giữa** của hai nghiệm tương đương phải $\le g(\mathbf{M})$. Ta kiểm tra bằng số.
# ----------------------------------------------------------------------------------------------------

def g_cua_M(X, M):
    """g(M) = J nhỏ nhất theo Z khi biết M: mỗi điểm chọn tâm gần nhất."""
    return sq_dist(X, M).min(axis=1).sum()

MA = np.array([[3, 4], [19 / 3, 3], [9, 1 / 3]])            # nghiệm tốt nhất của 9 sinh viên
MB = MA[[2, 1, 0]]                                           # cùng nghiệm, đổi tên cụm 0 và 2
MC = np.array([[2.5, 3.5], [16 / 3, 4], [8.5, 0.75]])        # một cực tiểu địa phương (J = 13.42)
ts = np.linspace(0, 1, 101)
g_hoan_vi = [g_cua_M(X9, (1 - t) * MA + t * MB) for t in ts]
g_cuc_tieu = [g_cua_M(X9, (1 - t) * MA + t * MC) for t in ts]
print("g(MA) = g(MB) =", round(g_cua_M(X9, MA), 3), "|", round(g_cua_M(X9, MB), 3))
print("Điểm giữa của MA và bản đổi tên MB: g =", round(g_cua_M(X9, (MA + MB) / 2), 3), "(>> 9.333 nên g KHÔNG lồi)")
print("Trên đoạn nối MA -> cực tiểu địa phương: g(0.75) =", round(g_cua_M(X9, 0.25 * MA + 0.75 * MC), 3),
      "> max(9.333, 13.417): có 'gờ' nằm trên cả hai đáy")
fig, ax = plt.subplots(figsize=(6, 3.4))
ax.plot(ts, g_hoan_vi, c=MAU[1], label="đến bản hoán vị của chính nó")
ax.plot(ts, g_cuc_tieu, c=MAU[2], label="đến cực tiểu địa phương")
ax.set_xlabel("t (nội suy tuyến tính giữa hai M)"); ax.set_ylabel("g(M)"); ax.legend(frameon=False)
hien_hinh("hinh25a_khong_loi")


# ----------------------------------------------------------------------------------------------------
# ### 6.2. Khởi tạo: 3 cách, 200 lần chạy, $K=6$ (Hình 25b)
#
# Nếu mỗi lần chạy thành công với xác suất $p$ thì cần $m\ge\ln(1-q)/\ln(1-p)$ lần chạy để đạt xác suất $q$. **Phân hoạch ngẫu nhiên** (gán nhãn rồi lấy trung bình) cho các tâm nằm sát nhau ở giữa dữ liệu nên rất tệ.
# ----------------------------------------------------------------------------------------------------

def init_forgy(X, K, rng):
    return X[rng.choice(len(X), K, replace=False)]            # chọn K điểm dữ liệu ngẫu nhiên

def init_phan_hoach(X, K, rng):
    nhan = rng.integers(K, size=len(X))                        # nhãn ngẫu nhiên rồi lấy trung bình từng nhóm
    return np.array([X[nhan == k].mean(axis=0) for k in range(K)])

K6 = 6
J_theo = {}
for ten, f in (("Forgy", init_forgy), ("random partition", init_phan_hoach), ("k-means++", init_kmeanspp)):
    J_theo[ten] = np.array([kmeans_once(P, K6, f(P, K6, np.random.default_rng(s)))[2][-1] for s in range(200)])
tot_nhat = min(v.min() for v in J_theo.values())
print(f"J tốt nhất tìm được: {tot_nhat:.1f}")
print("cách khởi tạo      J trung bình   % đạt tốt nhất")
for ten, v in J_theo.items():
    print(f"{ten:16s} {v.mean():12.1f} {100 * (v <= tot_nhat * 1.001).mean():12.1f}%")
for p_ in (0.19, 0.01):
    print(f"p = {p_}: cần m >= {int(np.ceil(np.log(0.01) / np.log(1 - p_)))} lần chạy lại để đạt 99%")

plt.figure(figsize=(6.4, 3.4))
bins = np.linspace(630, 705, 31)
plt.hist(J_theo["Forgy"], bins=bins, alpha=.6, color=MAU[0], label="Forgy")
plt.hist(J_theo["k-means++"], bins=bins, alpha=.6, color=MAU[1], label="k-means++")
plt.axvline(tot_nhat, ls="--", c="k"); plt.xlabel("J khi dừng (K = 6, 200 lần chạy)"); plt.ylabel("số lần"); plt.legend(frameon=False)
hien_hinh("hinh25b_cuc_tieu_dia_phuong")


# ----------------------------------------------------------------------------------------------------
# ### 6.3. Hoán vị nhãn cụm và ma trận ngẫu nhiên hóa (Hình 26)
#
# Hai lần chạy K-means từ hai khởi tạo ngẫu nhiên có thể cho **cùng một cách chia** nhưng khác tên cụm. Ma trận $\mathbf{Z}\mathbf{Z}^T$ ("hai mẫu có cùng cụm không") **không đổi** khi đổi tên, còn $\mathbf{C}=\mathbf{Z}_a^T\mathbf{Z}_b$ cho thấy hoán vị, và bài toán gán (Hungarian) ghép được: $\boldsymbol{\Pi}^*=\arg\max\operatorname{tr}(\boldsymbol{\Pi}^T\mathbf{C})$.
# ----------------------------------------------------------------------------------------------------

def chay_ngau_nhien(seed):
    M0 = P[np.random.default_rng(seed).choice(600, 3, replace=False)]
    return kmeans_once(P, 3, M0)[0]

ca, cb = chay_ngau_nhien(1), chay_ngau_nhien(4)
C_ab = one_hot(ca).T @ one_hot(cb)
print("C = Z_a^T Z_b (thô):\n", C_ab.astype(int))
hang, cot = linear_sum_assignment(-C_ab)
print("Hungarian ghép cột:", cot, "| độ khớp sau ghép =", C_ab[hang, cot].sum() / 600)
print("ARI (không phụ thuộc tên cụm) =", round(ari(C_ab), 3))
print("Z_a Z_a^T == Z_b Z_b^T (bất biến theo hoán vị):", np.array_equal(one_hot(ca) @ one_hot(ca).T, one_hot(cb) @ one_hot(cb).T))
# Ví dụ tay: cách chia ở mục 1.2 so với kết quả Lloyd ở mục 2.6 (cụm 1 và 2 đổi chỗ)
za = np.array([0, 0, 0, 1, 1, 1, 2, 2, 2]); zb = np.array([0, 0, 0, 2, 2, 2, 1, 1, 1])
print("\nC (9 sinh viên) =\n", (one_hot(za).T @ one_hot(zb)).astype(int), " = 3 x ma trận hoán vị")

fig, ax = plt.subplots(1, 2, figsize=(7.4, 3.2))
for a, Mx, tt in zip(ax, (C_ab, C_ab[:, cot]), ("(a) C thô", "(b) sau khi ghép cột")):
    a.imshow(Mx, cmap="Purples", vmin=0, vmax=250)
    for i in range(3):
        for j in range(3):
            a.text(j, i, int(Mx[i, j]), ha="center", va="center")
    a.set_title(tt); a.set_xlabel("cụm của lần chạy b"); a.set_ylabel("cụm của lần chạy a")
hien_hinh("hinh26_hoan_vi_nhan")


# ----------------------------------------------------------------------------------------------------
# ### 6.4. Chuẩn hóa, ngoại lai và lời nguyền chiều (Hình 27, 28)
#
# - **Đơn vị đo:** thêm một đặc trưng *không liên quan* nhưng cỡ $10^7$ thì khoảng cách bị nó chi phối. Chuẩn hóa $\tilde{\mathbf{X}}=(\mathbf{X}-\mathbf{1}_n\bar{\mathbf{x}})\operatorname{diag}(\mathbf{s})^{-1}$ giúp một phần, nhưng không thay được việc chọn đặc trưng.
# - **Ngoại lai:** dời một điểm của cụm $k$ đi $\boldsymbol{\delta}$ làm tâm dời $\boldsymbol{\delta}/n_k$ (không giới hạn), nên vài điểm xa tự thành một cụm và ép hai nhóm thật gộp lại. Bộ lọc median/MAD ($z=\lvert x-\text{med}\rvert/(1{,}4826\,\text{MAD})>5$) loại đúng chúng.
# - **Số chiều:** với tọa độ chuẩn độc lập, $\lVert\mathbf{x}-\mathbf{y}\rVert^2$ có kỳ vọng $2d$ và phương sai $8d$, nên độ lệch chuẩn **tương đối** bằng $\sqrt{2/d}\to0$: mọi cặp điểm gần như cách nhau bằng nhau.
# ----------------------------------------------------------------------------------------------------

def ARI(y, c):
    """ARI của cách chia c so với nhãn y; bỏ các mẫu có nhãn thật -1 (nhiễu thật)."""
    thuc = y >= 0
    return ari(ngau_nhien_hoa(y[thuc], np.unique(c[thuc], return_inverse=True)[1]))

# (a) đặc trưng không liên quan có đơn vị cực lớn
x3 = np.random.default_rng(0).lognormal(np.log(2e7), 0.5, size=600)
P3 = np.c_[P, x3]
c_tho = kmeans(P3, 3, 10)[0]
c_chuan = kmeans((P3 - P3.mean(axis=0)) / P3.std(axis=0), 3, 10)[0]
c_hai = kmeans(P, 3, 10)[0]
tieu_de("(a) Đơn vị đo")
print(f"ARI: chưa chuẩn hóa = {ARI(y_P, c_tho):.3f} | đã chuẩn hóa = {ARI(y_P, c_chuan):.3f} | chỉ dùng x1, x2 = {ARI(y_P, c_hai):.3f}")

# (b) sáu ngoại lai ở khoảng (30, 25)
ngoai_lai = np.array([[30, 25], [31, 24], [29, 26], [30, 26], [31, 25], [32, 24]], dtype=float)
Po = np.vstack([P, ngoai_lai]); y_o = np.r_[y_P, -np.ones(6, dtype=int)]
c_o = kmeans(Po, 3, 10)[0]
med = np.median(Po, axis=0); mad = 1.4826 * np.median(np.abs(Po - med), axis=0)
z = (np.abs(Po - med) / mad).max(axis=1)                        # điểm z bền vững lớn nhất theo các đặc trưng
giu = z <= 5
M_loc = kmeans(Po[giu], 3, 10)[1]
c_loc = sq_dist(Po, M_loc).argmin(axis=1)
tieu_de("(b) Ngoại lai")
print("K-means K=3 với ngoại lai: kích thước cụm", np.bincount(c_o), "| ARI =", round(ARI(y_o, c_o), 3))
print("Bộ lọc median/MAD loại", int((~giu).sum()), "điểm, trong đó điểm thật:", int((~giu[:600]).sum()),
      "| sau lọc ARI =", round(ARI(y_o, c_loc), 3))

# (c) lời nguyền chiều
tieu_de("(c) Độ lệch chuẩn tương đối của ||x - y||^2 so với sqrt(2/d)")
for d in (2, 10, 100, 1000):
    A_, B_ = np.random.default_rng(1).normal(size=(1000, d)), np.random.default_rng(2).normal(size=(1000, d))
    D2 = ((A_ - B_) ** 2).sum(axis=1)
    print(f"d = {d:4d}: mô phỏng {D2.std() / D2.mean():.4f} | lý thuyết {np.sqrt(2 / d):.4f}")

def tao_nhieu(m, seed, n_moi_cum=100, tach=4.0):
    r = np.random.default_rng(seed)
    tam = np.array([[0, 0], [tach, 0], [tach / 2, tach * 0.866]])
    Xm = np.vstack([r.normal(c, 1.0, (n_moi_cum, 2)) for c in tam]); y = np.repeat([0, 1, 2], n_moi_cum)
    return (np.c_[Xm, r.normal(size=(3 * n_moi_cum, m))] if m > 0 else Xm), y

ms = [0, 10, 50, 100, 300, 1000]; ari_m = []
for m in ms:
    kq = [ARI(tao_nhieu(m, s)[1], kmeans(tao_nhieu(m, s)[0], 3, 3)[0]) for s in range(3)]
    ari_m.append(np.mean(kq))
print("\nSố đặc trưng nhiễu m:", ms)
print("ARI của K-means     :", np.round(ari_m, 3))

fig, ax = plt.subplots(1, 3, figsize=(13, 3.6))
ax[0].scatter(*P.T, c=[MAU[k] for k in c_chuan], s=6); ax[0].set_title("(a) Sau chuẩn hóa vẫn nhiễu (có x3)")
ax[1].scatter(*Po.T, c=[MAU[k] for k in c_o], s=6); ax[1].set_title("(b) 6 ngoại lai tự thành một cụm")
ax[2].semilogx(np.maximum(ms, 1), ari_m, "o-", c=MAU[2]); ax[2].set_xlabel("m (đặc trưng nhiễu)"); ax[2].set_ylabel("ARI"); ax[2].set_title("(c) K-means sụp đổ khi m lớn")
hien_hinh("hinh27_28_chuan_hoa_ngoai_lai_chieu")


# ----------------------------------------------------------------------------------------------------
# ### 6.5. Cụm có thật không? Bootstrap và thống kê khoảng cách (Hình 29)
#
# **Bootstrap:** lấy mẫu có hoàn lại, phân cụm, rồi **gán lại toàn bộ điểm gốc** theo tâm gần nhất; so với cách chia tham chiếu bằng ARI (không phụ thuộc hoán vị) và Jaccard từng cụm $\omega_k$ (khi $>0{,}75$ coi là ổn định). Ma trận đồng thuộc cụm $\mathbf{H}=\frac1B\sum_b\mathbf{Z}^{*b}\mathbf{Z}^{*bT}$ cũng không cần ghép nhãn. **Gap:** so $\ln J_K$ với dữ liệu tham chiếu đều trong hộp bao: $\text{Gap}(K)=\overline{\ln J_K^{*}}-\ln J_K$.
#
# **Giải thích mã.** `rng.integers(n, size=n)` rút $n$ chỉ số **có hoàn lại**, tức mẫu bootstrap $\mathbf{X}^{*b}=\mathbf{S}_b\mathbf{X}$ (`Xd[idx]`). Sau khi huấn luyện trên mẫu đó ta gán nhãn cho **cả $n$ điểm gốc** (`sq_dist(Xd, Mb).argmin(1)`), nên cách chia nào cũng so sánh được với cách chia tham chiếu.
# ----------------------------------------------------------------------------------------------------

def on_dinh(Xd, K, B=20, seed=0):
    """Trả về (ARI trung bình, Jaccard trung bình từng cụm, ma trận đồng thuộc cụm H)."""
    rng = np.random.default_rng(seed); n = len(Xd)
    c_ref = kmeans(Xd, K, 5)[0]
    ari_b, jac, H = [], np.zeros((B, K)), np.zeros((n, n))
    for b in range(B):
        idx = rng.integers(n, size=n)                                # mẫu bootstrap có hoàn lại
        Mb = kmeans(Xd[idx], K, 3, seed=b)[1]
        nhan = sq_dist(Xd, Mb).argmin(axis=1)                        # gán lại toàn bộ n điểm gốc
        ari_b.append(ari(ngau_nhien_hoa(c_ref, nhan)))
        Zb = one_hot(nhan, K); H += Zb @ Zb.T                        # Z Z^T: bất biến theo đổi tên cụm
        for k in range(K):
            A_ = c_ref == k
            jac[b, k] = max((A_ & (nhan == l)).sum() / (A_ | (nhan == l)).sum() for l in range(K))
    return np.mean(ari_b), jac.mean(axis=0), H / B

r0 = np.random.default_rng(0)
tach_bach = np.vstack([r0.normal(c, 0.6, (200, 2)) for c in ([0, 0], [5, 0], [2.5, 4.3])])
mot_khoi = r0.normal(0, 1, (600, 2))
tieu_de("Độ ổn định ρ_K (ARI trung bình qua bootstrap)")
print(" K  3 khối tách bạch   600 sinh viên   một khối Gauss")
ket = {}
for K in range(2, 7):
    v = [on_dinh(D_, K)[0] for D_ in (tach_bach, P, mot_khoi)]
    ket[K] = v
    print(f"{K:2d} {v[0]:16.3f} {v[1]:15.3f} {v[2]:16.3f}")
_, jac_P, H_P = on_dinh(P, 3)
print("Jaccard từng cụm (K=3), 600 sinh viên:", jac_P.round(3), "| một khối Gauss:", on_dinh(mot_khoi, 3)[1].round(3))

def gap(Xd, K, B=10, seed=0):
    rng = np.random.default_rng(seed); lo, hi = Xd.min(axis=0), Xd.max(axis=0)
    ln_j = np.log(kmeans(Xd, K, 3)[2][-1])
    ref = [np.log(kmeans(rng.uniform(lo, hi, Xd.shape), K, 3)[2][-1]) for _ in range(B)]
    return np.mean(ref) - ln_j, np.std(ref) * np.sqrt(1 + 1 / B)
G = [gap(P, K) for K in range(1, 7)]
print("\nGap(K), K = 1..6:", [round(float(g_[0]), 3) for g_ in G])
print("K chọn theo Gap(K) >= Gap(K+1) - s_{K+1}:", next(K for K in range(1, 6) if G[K - 1][0] >= G[K][0] - G[K][1]))

o_ = np.lexsort((P[:, 0], kmeans(P, 3, 5)[0]))                      # sắp điểm theo cụm để thấy các khối
fig, ax = plt.subplots(1, 2, figsize=(9.5, 3.7))
im = ax[0].imshow(H_P[np.ix_(o_, o_)], cmap="viridis", vmin=0, vmax=1); ax[0].set_title("(a) Ma trận đồng thuộc cụm H (K = 3)")
ax[0].set_xticks([]); ax[0].set_yticks([]); plt.colorbar(im, ax=ax[0], fraction=.046)
for j, (ten, col) in enumerate((("3 khối tách bạch", MAU[2]), ("600 sinh viên", MAU[1]), ("một khối Gauss", MAU[0]))):
    ax[1].plot(range(2, 7), [ket[K][j] for K in range(2, 7)], "o-", c=col, label=ten)
ax[1].set_xlabel("K"); ax[1].set_ylabel("độ ổn định ρ_K"); ax[1].legend(frameon=False, fontsize=8); ax[1].set_title("(b) Ổn định theo K")
hien_hinh("hinh29_bootstrap")


# ----------------------------------------------------------------------------------------------------
# ## Mục 7. Đánh giá, trực quan hóa và chọn siêu tham số khi không có nhãn
#
# ### 7.1. Trực quan hóa: PCA, tâm cụm, silhouette, dendrogram (Hình 31)
#
# Khi $d>2$ ta chiếu bằng **PCA**: phân tích $\boldsymbol{\Omega}=\frac1n\tilde{\mathbf{X}}^T\tilde{\mathbf{X}}=\mathbf{V}\boldsymbol{\Lambda}\mathbf{V}^T$ (`np.linalg.eigh` trả giá trị riêng **tăng dần** nên ta đảo thứ tự), rồi lấy $\mathbf{T}=\tilde{\mathbf{X}}\mathbf{V}_2$. Tâm cụm chiếu bằng cùng phép: $\mathbf{M}\mathbf{V}_2$. Lưu ý PCA giữ **phương sai** chứ không giữ **độ tách cụm**, nên hình chiếu chỉ là một góc nhìn.
# ----------------------------------------------------------------------------------------------------

def pca_2_chieu(X):
    Xc = X - X.mean(axis=0)
    Omega = Xc.T @ Xc / len(X)                          # ma trận hiệp phương sai d x d
    lam, V = np.linalg.eigh(Omega)                      # giá trị riêng tăng dần
    lam, V = lam[::-1], V[:, ::-1]                      # đảo để giảm dần
    return Xc @ V[:, :2], lam / lam.sum(), V

T_I, phuong_sai, V_I = pca_2_chieu(X_I)
print("tỉ lệ phương sai của 4 thành phần:", phuong_sai.round(3), "| hai thành phần đầu:", round(phuong_sai[:2].sum(), 3))
cI, MI, _ = kmeans(X_I, 3, 10)
s_I = silhouette(X_I, cI)
print("kích thước cụm:", np.bincount(cI), "| silhouette trung bình:", round(s_I.mean(), 3))
print("tâm cụm (z-score; dài đài, rộng đài, dài cánh, rộng cánh):\n", MI.round(2))

fig, ax = plt.subplots(2, 2, figsize=(9.5, 7.2))
ky_hieu = ["o", "s", "^"]
for k in range(3):
    for loai in range(3):
        m = (cI == k) & (y_I == loai)
        ax[0, 0].scatter(*T_I[m].T, c=MAU[k], marker=ky_hieu[loai], s=26, edgecolor="k", lw=.3)
cen2 = MI @ V_I[:, :2]                                    # tâm cụm chiếu bằng cùng phép biến đổi
ax[0, 0].scatter(cen2[:, 0], cen2[:, 1], marker="X", c="k", s=120, edgecolor="w")
ax[0, 0].set_title("(a) PCA: màu = cụm, hình = loài thật"); ax[0, 0].set_xlabel("thành phần chính 1"); ax[0, 0].set_ylabel("thành phần chính 2")
im = ax[0, 1].imshow(MI, cmap="RdBu_r", vmin=-1.6, vmax=1.6, aspect="auto")
for i in range(3):
    for j in range(4):
        ax[0, 1].text(j, i, f"{MI[i, j]:.2f}", ha="center", va="center", fontsize=9)
ax[0, 1].set_xticks(range(4)); ax[0, 1].set_xticklabels(["dài đài", "rộng đài", "dài cánh", "rộng cánh"], fontsize=8)
ax[0, 1].set_yticks(range(3)); ax[0, 1].set_title("(b) Tâm cụm (z-score)")
vi_tri = 0
for k in range(3):
    sk = np.sort(s_I[cI == k])
    ax[1, 0].fill_betweenx(np.arange(vi_tri, vi_tri + len(sk)), 0, sk, color=MAU[k]); vi_tri += len(sk) + 5
ax[1, 0].axvline(s_I.mean(), ls="--", c="k"); ax[1, 0].set_yticks([]); ax[1, 0].set_xlabel("s_i"); ax[1, 0].set_title("(c) Silhouette")
L_I = agglomerative(X_I, "ward")
dendrogram(L_I, truncate_mode="lastp", p=18, no_labels=True, ax=ax[1, 1], color_threshold=L_I[-3, 2] + 0.01, above_threshold_color="#555")
ax[1, 1].axhline(L_I[-3, 2] + 0.01, ls="--", c="k", lw=1); ax[1, 1].set_title("(d) Dendrogram Ward, cắt ở K = 3")
hien_hinh("hinh31_iris_truc_quan")


# ----------------------------------------------------------------------------------------------------
# ### 7.2. Đánh giá nội bộ: Calinski–Harabasz, Davies–Bouldin, BIC, log-likelihood giữ lại (Hình 32, 33)
#
# $$\text{CH}(K)=\frac{B_K/(K-1)}{W_K/(n-K)}\ (\text{lớn tốt}),\qquad
# \text{DB}=\frac1K\sum_k\max_{l\ne k}\frac{\delta_k+\delta_l}{e_{kl}}\ (\text{nhỏ tốt})$$
#
# với $W_K=J_K$, $B_K=J_1-J_K$, $\delta_k$ là khoảng cách trung bình từ điểm tới tâm cụm $k$ và $e_{kl}=\lVert\boldsymbol{\mu}_k-\boldsymbol{\mu}_l\rVert$. **Log-likelihood trên tập giữ lại** $\bar{\ell}_{\text{giữ}}$ huấn luyện trên một phần dữ liệu rồi đo trên phần còn lại; khác với $\ell$ huấn luyện, nó ngừng tăng khi quá khớp.
# ----------------------------------------------------------------------------------------------------

def calinski_harabasz(X, c):
    K, n = c.max() + 1, len(X)
    W = tong_binh_phuong(X, c)[0]                                # tổng bình phương TRONG cụm
    B_ = ((X - X.mean(axis=0)) ** 2).sum() - W                   # tổng bình phương GIỮA các cụm = J_1 - J_K
    return (B_ / (K - 1)) / (W / (n - K))

def davies_bouldin(X, c):
    K = c.max() + 1
    M = np.array([X[c == k].mean(axis=0) for k in range(K)])
    delta = np.array([np.linalg.norm(X[c == k] - M[k], axis=1).mean() for k in range(K)])   # độ phân tán
    E = np.linalg.norm(M[:, None] - M[None], axis=2); np.fill_diagonal(E, np.inf)              # khoảng cách giữa các tâm
    return np.mean([np.max((delta[k] + delta) / E[k]) for k in range(K)])

from sklearn.metrics import calinski_harabasz_score, davies_bouldin_score
c3 = kmeans(P, 3, 10)[0]
print("CH :", round(calinski_harabasz(P, c3), 1), "vs sklearn", round(calinski_harabasz_score(P, c3), 1))
print("DB :", round(davies_bouldin(P, c3), 3), "vs sklearn", round(davies_bouldin_score(P, c3), 3))

def ll_giu_lai(Xd, K, so_fold=5, seed=0):
    """Log-likelihood trung bình mỗi mẫu trên phần giữ lại (hỗn hợp Gauss đầy đủ, reg = 0.05)."""
    idx = np.random.default_rng(seed).permutation(len(Xd)); folds = np.array_split(idx, so_fold)
    tr, te = [], []
    for f in range(so_fold):
        i_te = folds[f]; i_tr = np.concatenate([folds[g] for g in range(so_fold) if g != f])
        r = em(Xd[i_tr], K, "full", init_labels=kmeans(Xd[i_tr], K, 2)[0], max_iter=200, tol=1e-6, reg=0.05)
        tr.append(r["ll"] / len(i_tr)); te.append(e_step(Xd[i_te], r["pi"], r["M"], r["Sigma"])[1] / len(i_te))
    return np.mean(tr), np.mean(te)

Ks7 = list(range(1, 8)); bang = []
for K in Ks7:
    c, M, h = kmeans(P, K, 5)
    sil = silhouette(P, c).mean() if K > 1 else np.nan
    ch = calinski_harabasz(P, c) if K > 1 else np.nan
    db = davies_bouldin(P, c) if K > 1 else np.nan
    r = em(P, K, "tied", init_labels=c, max_iter=300, tol=1e-7, reg=0.05)
    bang.append((K, h[-1], sil, ch, db, bic(r["ll"], K, 2, 600, "tied"), *ll_giu_lai(P, K)))
tieu_de("Các chỉ số nội bộ trên 600 sinh viên")
print(" K  inertia    sil     CH     DB  BIC(chung)  ll_train  ll_giữ_lại")
for b in bang:
    print(f"{b[0]:2d} {b[1]:8.1f} {b[2]:6.3f} {b[3]:7.1f} {b[4]:6.3f} {b[5]:10.1f} {b[6]:9.3f} {b[7]:10.3f}")
print("-> silhouette, DB chọn K=2; CH, BIC, ll giữ lại, elbow chọn K=3: các chỉ số KHÔNG đồng thuận")

# Chỉ số nội bộ thiên về cụm tròn: hai vòng đồng tâm
c_sai = kmeans(C_VONG, 2, 10)[0]
print("\nHai vòng đồng tâm: silhouette cách chia SAI (K-means) =", round(silhouette(C_VONG, c_sai).mean(), 3),
      "| cách chia ĐÚNG (2 vòng) =", round(silhouette(C_VONG, y_vong).mean(), 3))

fig, ax = plt.subplots(2, 3, figsize=(11, 5.6)); ax = ax.ravel()
B_ = np.array(bang, dtype=float)
for a, col, tt in zip(ax, (1, 2, 3, 4, 5), ("Inertia", "Silhouette (lớn tốt)", "Calinski-Harabasz (lớn tốt)", "Davies-Bouldin (nhỏ tốt)", "BIC hỗn hợp Gauss chung")):
    a.plot(B_[:, 0], B_[:, col], "o-", c=MAU[(col - 1) % 8]); a.set_title(tt, fontsize=9.5); a.set_xlabel("K")
ax[5].plot(B_[:, 0], B_[:, 6], "o--", c="#999", label="huấn luyện"); ax[5].plot(B_[:, 0], B_[:, 7], "o-", c=MAU[7], label="giữ lại")
ax[5].legend(frameon=False, fontsize=8); ax[5].set_title("Log-likelihood mỗi mẫu", fontsize=9.5); ax[5].set_xlabel("K")
hien_hinh("hinh32_chi_so_noi_bo")


# ----------------------------------------------------------------------------------------------------
# ### 7.3. Đánh giá ngoại: purity, ARI, NMI khi $K$ tăng (Hình 34)
#
# Purity tăng đơn điệu và bằng $1$ khi $K=n$ (mỗi điểm một cụm); NMI không về $0$ ngay cả với cách chia vô nghĩa đó; chỉ **ARI** đạt đỉnh ở $K=3$ rồi về $0$, nhờ trừ đi phần trùng ngẫu nhiên.
# ----------------------------------------------------------------------------------------------------

print("    K   purity    ARI    NMI")
Kl = [2, 3, 6, 20, 100, 600]; pur, ar_, nm_ = [], [], []
for K in Kl:
    c = np.arange(600) if K == 600 else kmeans(P, K, 2)[0]
    C_ = ngau_nhien_hoa(y_P, c)
    pur.append(purity(C_)); ar_.append(ari(C_)); nm_.append(nmi(C_))
    print(f"{K:5d}  {pur[-1]:6.3f} {ar_[-1]:6.3f} {nm_[-1]:6.3f}")
plt.figure(figsize=(6, 3.4))
plt.semilogx(Kl, pur, "o-", c=MAU[0], label="purity"); plt.semilogx(Kl, nm_, "s-", c=MAU[2], label="NMI"); plt.semilogx(Kl, ar_, "D-", c=MAU[1], label="ARI")
plt.xlabel("K của K-means"); plt.legend(frameon=False)
hien_hinh("hinh34_purity_nmi_ari")


# ----------------------------------------------------------------------------------------------------
# ### 7.4. So sánh bốn họ phương pháp trên ba bộ dữ liệu, và với Softmax có nhãn (Hình 35)
#
# K-means, Ward, DBSCAN và hỗn hợp Gauss (đều là bản **tự cài đặt**) trên 600 sinh viên (ba nhóm chồng lấn), hai vòng đồng tâm cùng nhiễu (không lồi) và Iris (cụm kéo dài, tương quan). **Không phương pháp nào thắng cả ba.** Cuối cùng so với Softmax Regression (hồi quy logistic đa lớp) được xem nhãn, bằng kiểm định chéo $5$ fold.
# ----------------------------------------------------------------------------------------------------

BO_DU_LIEU = [("600 sinh viên", P, y_P, 3, dict(eps=0.38, min_pts=4), P),
              ("Hai vòng + nhiễu", C2, y_C, 2, dict(eps=0.2, min_pts=5), C2),
              ("Iris", X_I, y_I, 3, dict(eps=0.95, min_pts=8), T_I)]
KET_QUA = {}
tieu_de("ARI / NMI / purity (tính trên điểm không phải nhiễu thật)")
for ten, X_, y_, K_, dbp, _ in BO_DU_LIEU:
    c0 = kmeans(X_, K_, 10)[0]
    cac = {"K-means": c0,
           "Ward": cut_tree(agglomerative(X_, "ward"), K_),
           "DBSCAN": dbscan(X_, **dbp)[0],
           "Hỗn hợp Gauss": em_tot_nhat(X_, K_, "full", n_init=5)["Gamma"].argmax(1)}
    KET_QUA[ten] = cac
    thuc = y_ >= 0
    for pp, nhan in cac.items():
        C_ = ngau_nhien_hoa(y_[thuc], np.unique(nhan[thuc], return_inverse=True)[1])
        so_cum = len(set(nhan)) - (1 if -1 in nhan else 0)
        print(f"{ten:17s} {pp:14s} cụm={so_cum} nhiễu={(nhan == -1).sum():3d}  ARI={ari(C_):6.3f}  NMI={nmi(C_):.3f}  purity={purity(C_):.3f}")

fig, ax = plt.subplots(3, 4, figsize=(12, 8.2))
for r, (ten, X_, y_, K_, dbp, vis) in enumerate(BO_DU_LIEU):
    for c_, (pp, nhan) in enumerate(KET_QUA[ten].items()):
        for k in sorted(set(nhan)):
            m = nhan == k
            ax[r, c_].scatter(*vis[m].T, c="#444" if k < 0 else MAU[k % 8], marker="x" if k < 0 else "o", s=12 if k < 0 else 6)
        ax[r, c_].set_title(f"{pp}: ARI = {ARI(y_, nhan):.2f}", fontsize=9); ax[r, c_].set_xticks([]); ax[r, c_].set_yticks([])
    ax[r, 0].set_ylabel(ten)
hien_hinh("hinh35_so_sanh_bon_phuong_phap")

from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import cross_val_score
tieu_de("Có nhãn (Softmax) so với không nhãn (gom cụm, độ chính xác sau ghép)")
for ten, X_, y_, K_ in (("600 sinh viên", P, y_P, 3), ("Iris", X_I, y_I, 3)):
    acc = cross_val_score(LogisticRegression(max_iter=2000), X_, y_, cv=5).mean()
    c_km_, c_gm_ = KET_QUA[ten]["K-means"], KET_QUA[ten]["Hỗn hợp Gauss"]
    print(f"{ten:14s} Softmax = {acc:.3f} | K-means ghép = {do_khop_sau_ghep(ngau_nhien_hoa(y_, c_km_)):.3f} | hỗn hợp Gauss ghép = {do_khop_sau_ghep(ngau_nhien_hoa(y_, c_gm_)):.3f}")


# ----------------------------------------------------------------------------------------------------
# ### 7.5. Gán cụm cho mẫu mới và gom cụm làm bước tiền xử lý (Hình 36)
#
# Mô hình có giám sát có quy tắc dự đoán sẵn; với gom cụm quy tắc phụ thuộc phương pháp: K-means gán theo **tâm gần nhất**, hỗn hợp Gauss cho $\gamma^\star$ (bước E), DBSCAN gán theo **điểm lõi gần nhất** trong bán kính $\varepsilon$ (nếu không thì là nhiễu), còn phân cấp **không có sẵn** quy tắc. Mẫu mới phải qua đúng phép tiền xử lý của tập huấn luyện.
#
# Gom cụm cũng làm **đặc trưng** cho bộ phân loại: khoảng cách tới các tâm $\mathbf{F}=\sqrt{\mathbf{R}}$ là hàm phi tuyến của $\mathbf{x}$ nên giúp mô hình tuyến tính như Softmax tách được hai vòng đồng tâm.
# ----------------------------------------------------------------------------------------------------

from sklearn.model_selection import train_test_split
P_tr, P_te, y_tr, y_te = train_test_split(P, y_P, test_size=0.3, random_state=0)

c_tr, M_tr, _ = kmeans(P_tr, 3, 10)
nhan_moi_km = sq_dist(P_te, M_tr).argmin(axis=1)                 # K-means: tâm gần nhất
gm_tr = em_tot_nhat(P_tr, 3, "full", n_init=5, reg=0.05)      # tập nhỏ hơn nên dễ suy biến: điều chuẩn reg = 0.05 (mục 5.6)
Gamma_te, _ = e_step(P_te, gm_tr["pi"], gm_tr["M"], gm_tr["Sigma"])   # hỗn hợp Gauss: bước E cho mẫu mới
tieu_de("Gán cụm cho mẫu mới (huấn luyện 70%, kiểm tra 30%)")
print("K-means: ARI huấn luyện =", round(ARI(y_tr, c_tr), 3), "| ARI mẫu mới =", round(ARI(y_te, nhan_moi_km), 3))
print("Hỗn hợp Gauss: ARI huấn luyện =", round(ARI(y_tr, gm_tr["Gamma"].argmax(1)), 3), "| ARI mẫu mới =", round(ARI(y_te, Gamma_te.argmax(1)), 3))
print("Sinh viên mới (5.0, 3.5): gamma =", e_step(np.array([[5.0, 3.5]]), gm_tr["pi"], gm_tr["M"], gm_tr["Sigma"])[0].round(3))

# Phát hiện mẫu lạ: khoảng cách tới tâm gần nhất lớn hơn tau (phân vị 99% trên tập huấn luyện)
kc = lambda A: np.sqrt(np.maximum(sq_dist(A, M_tr).min(axis=1), 0))
tau = np.quantile(kc(P_tr), 0.99)
la = np.array([[15, 10], [-5, 8], [12, -4], [20, 20]], dtype=float)
print(f"tau = {tau:.2f}: mẫu lạ bị đánh dấu {np.sum(kc(la) > tau)}/4; mẫu thường bị đánh dấu nhầm {np.mean(kc(P_te) > tau):.3f}")

# DBSCAN không có predict: gán theo điểm lõi gần nhất nếu cách <= eps, ngược lại là nhiễu (-1)
def dbscan_du_doan(X_tr, nhan_tr, loi_tr, eps, X_moi):
    lo, nl = X_tr[loi_tr], nhan_tr[loi_tr]
    d = np.sqrt(np.maximum(sq_dist(X_moi, lo), 0))
    nhan = nl[d.argmin(axis=1)]
    nhan[d.min(axis=1) > eps] = -1
    return nhan

C_tr, C_te, yc_tr, yc_te = train_test_split(C2, y_C, test_size=0.3, random_state=0)
for eps in (0.2, 0.22):
    nh_tr, lo_tr = dbscan(C_tr, eps, 5)
    nh_moi = dbscan_du_doan(C_tr, nh_tr, lo_tr, eps, C_te)
    print(f"DBSCAN eps = {eps}: tập huấn luyện có {nh_tr.max() + 1} cụm (ARI {ARI(yc_tr, nh_tr):.2f}); mẫu mới ARI = {ARI(yc_te, nh_moi):.2f}")
print("-> eps phụ thuộc cỡ mẫu: lấy mẫu con làm dữ liệu thưa nên eps = 0.2 làm vỡ cụm")

# Tiền xử lý: khoảng cách tới tâm cụm làm đặc trưng cho Softmax (hai vòng đồng tâm, không nhiễu)
Xa, Xb, ya, yb = train_test_split(C_VONG, y_vong, test_size=0.3, random_state=0, stratify=y_vong)
tieu_de("Đặc trưng từ K-means cho Softmax Regression")
print("Softmax trên (x1, x2) thô: độ chính xác =", round(LogisticRegression().fit(Xa, ya).score(Xb, yb), 3))
for K in (2, 10):
    Mf = kmeans(Xa, K, 5)[1]
    F = lambda A: np.sqrt(np.maximum(sq_dist(A, Mf), 0))               # F = sqrt(R), n x K
    Zh = lambda A: np.eye(K)[sq_dist(A, Mf).argmin(1)]                  # Z one-hot
    print(f"K = {K:2d}: đặc trưng khoảng cách F = {LogisticRegression(max_iter=2000).fit(F(Xa), ya).score(F(Xb), yb):.3f}"
          f" | one-hot Z = {LogisticRegression(max_iter=2000).fit(Zh(Xa), ya).score(Zh(Xb), yb):.3f}")

# Cụm rồi gắn nhãn (cluster-then-label) trên chữ số viết tay: chỉ cần K nhãn của K ảnh đại diện
D_ = load_digits(); Xd, yd = D_.data / 16.0, D_.target
Xa, Xb, ya, yb = train_test_split(Xd, yd, test_size=0.4, random_state=0)
tieu_de("Cụm-rồi-gắn-nhãn trên chữ số viết tay (10 lớp)")
print("số nhãn dùng   cụm-rồi-gắn-nhãn   chọn ngẫu nhiên")
Kd = [10, 30, 50, 100]; a1, a2 = [], []
for K in Kd:
    cd, Md, _ = kmeans(Xa, K, 3)
    dai_dien = sq_dist(Md, Xa).argmin(axis=1)                          # ảnh gần tâm nhất của mỗi cụm
    pred = ya[dai_dien][sq_dist(Xb, Md).argmin(axis=1)]                # mỗi ảnh mới nhận nhãn của đại diện cụm
    a1.append(np.mean(pred == yb))
    a2.append(np.mean([LogisticRegression(max_iter=2000).fit(Xa[i], ya[i]).score(Xb, yb)
                       for i in (np.random.default_rng(s).choice(len(Xa), K, replace=False) for s in range(5))]))
    print(f"{K:12d} {a1[-1]:17.3f} {a2[-1]:17.3f}")
print("toàn bộ", len(Xa), "nhãn (Softmax):", round(LogisticRegression(max_iter=2000).fit(Xa, ya).score(Xb, yb), 3))

plt.figure(figsize=(6, 3.4))
plt.plot(Kd, a1, "o-", c=MAU[2], label="cụm rồi gắn nhãn"); plt.plot(Kd, a2, "s--", c=MAU[0], label="chọn ngẫu nhiên K ảnh có nhãn")
plt.xlabel("số ảnh được gắn nhãn"); plt.ylabel("độ chính xác"); plt.legend(frameon=False)
hien_hinh("hinh36_cum_roi_gan_nhan")


# ----------------------------------------------------------------------------------------------------
# ### 7.6. Đối chiếu với scikit-learn
#
# Các bản tự cài đặt phải cho **cùng kết quả** với thư viện (K-means, Ward, DBSCAN đúng từng nhãn; hỗn hợp Gauss trùng khi đặt cùng ngưỡng dừng `tol=1e-8`: ngưỡng mặc định của scikit-learn là `1e-3` nên dừng sớm hơn, ở vùng $\ell$ rất phẳng, và có thể cho cách chia hơi khác). ARI giữa hai kết quả bằng $1$ nghĩa là hai cách chia **giống hệt nhau** (kể cả khi tên cụm hoán vị). Ánh xạ ký hiệu: `KMeans.cluster_centers_` là $\mathbf{M}$, `inertia_` là $J$; `GaussianMixture.weights_`, `means_`, `covariances_` là $\boldsymbol{\pi}$, $\mathbf{M}$, $\boldsymbol{\Sigma}_k$, còn `predict_proba` là $\boldsymbol{\Gamma}$ và `score_samples` là $\ln p(\mathbf{x})$; `DBSCAN.core_sample_indices_` là tập điểm lõi, nhãn $-1$ là nhiễu.
# ----------------------------------------------------------------------------------------------------

from sklearn.cluster import AgglomerativeClustering, DBSCAN as SkDBSCAN
from sklearn.mixture import GaussianMixture
from sklearn.metrics import adjusted_rand_score
def so_voi_ban_tu_cai(ten, X_, y_, K_, dbp):
    own = KET_QUA[ten]
    sk = {"K-means": KMeans(K_, n_init=10, random_state=0).fit_predict(X_),
          "Ward": AgglomerativeClustering(K_, linkage="ward").fit_predict(X_),
          "DBSCAN": SkDBSCAN(eps=dbp["eps"], min_samples=dbp["min_pts"]).fit_predict(X_),
          "Hỗn hợp Gauss": GaussianMixture(K_, covariance_type="full", n_init=5, random_state=0, tol=1e-8, max_iter=500).fit_predict(X_)}
    return {pp: adjusted_rand_score(own[pp], sk[pp]) for pp in sk}

tieu_de("ARI giữa bản tự cài đặt và scikit-learn (1.0 = giống hệt)")
for ten, X_, y_, K_, dbp, _ in BO_DU_LIEU:
    print(f"{ten:17s}", {pp: round(v, 3) for pp, v in so_voi_ban_tu_cai(ten, X_, y_, K_, dbp).items()})

print("\nLưu ý: trên hai vòng đồng tâm, K-means và hỗn hợp Gauss đều không tách được hai vòng (ARI ~ 0) và còn có vô số nghiệm tương đương\n"
      "(cắt đôi hai vòng theo bất kỳ đường kính nào), nên hai lần chạy khác nhau cho hai cách cắt khác nhau: ARI giữa chúng thấp.")

g = GaussianMixture(3, covariance_type="full", n_init=5, random_state=0, tol=1e-8, max_iter=500).fit(P)
print("\nGaussianMixture trên 600 sinh viên: ll =", round(g.score(P) * 600, 2), "| BIC =", round(g.bic(P), 1),
      "| tự cài đặt: ll =", round(rP["ll"], 2), "| BIC =", round(bic(rP["ll"], 3, 2, 600, "full"), 1))


# ----------------------------------------------------------------------------------------------------
# ## Tổng kết
#
# | Họ phương pháp | Cụm là gì | Điểm mạnh | Cần cẩn thận |
# | --- | --- | --- | --- |
# | K-means (mục 2) | điểm gần cùng một tâm, ô Voronoi lồi | nhanh, tuyến tính theo $n$ | cực tiểu địa phương, cụm tròn, nhạy ngoại lai và đơn vị |
# | Phân cấp (mục 3) | nhánh của cây gộp dần | không cần khởi tạo, cho cả họ cách chia | $O(n^2)$ bộ nhớ, tham lam |
# | DBSCAN (mục 4) | vùng đông đặc | hình dạng tùy ý, phát hiện nhiễu | nhạy $\varepsilon$, một ngưỡng mật độ chung |
# | Hỗn hợp Gauss (mục 5) | một thành phần Gauss | gán mềm, cụm elip, BIC | cực đại địa phương, suy biến |
#
# **Bài học chung.** Hàm mục tiêu của gom cụm không lồi nên cần khởi tạo tốt và chạy lại nhiều lần (6.1); tên cụm là tùy ý nên so sánh phải dùng đại lượng bất biến theo hoán vị như ARI hay $\mathbf{Z}\mathbf{Z}^T$ (6.3); khoảng cách Euclid đòi hỏi chuẩn hóa, xử lý ngoại lai và cẩn thận với số chiều lớn (6.4); và vì không có nhãn nên cần **nhiều tiêu chí** cùng với độ ổn định (6.5, 7.2) chứ không tin vào một chỉ số duy nhất. Không phương pháp nào thắng ở mọi bộ dữ liệu (7.4).
#
# **Gợi ý thực hành.** Đổi dữ liệu (thử `make_blobs`, `make_moons`), đổi $K$, $\varepsilon$, $h$; thử `covariance_type="diag"` hoặc `"spherical"` ở hỗn hợp Gauss; thêm ngoại lai và quan sát chỉ số nào bị lừa; thay k-means++ bằng khởi tạo ngẫu nhiên và đếm tỉ lệ đạt nghiệm tốt nhất.
# ----------------------------------------------------------------------------------------------------
