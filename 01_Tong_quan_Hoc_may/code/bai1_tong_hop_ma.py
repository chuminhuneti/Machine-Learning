"""
Bài 1. Giới thiệu về học máy - Tổng hợp các đoạn mã minh họa.

Cách chạy:
    pip install numpy pandas scikit-learn
    python bai1_tong_hop_ma.py            # chạy tất cả các phần
    python bai1_tong_hop_ma.py 4 6        # chỉ chạy phần 4 và phần 6

Các phần:
    2  Dữ liệu: ma trận X, vector y, ŷ = Xw, chuẩn hóa, one-hot
    4  Khung huấn luyện: hàm mất mát, hạ gradient, tốc độ học, vòng lặp, momentum
    5  Đánh giá: ma trận nhầm lẫn, precision/recall/F1, độ chính xác đánh lừa
    6  Thực hành scikit-learn: dữ liệu giả lập, chia 60/20/20, pipeline, kiểm định chéo
"""
import sys
import numpy as np


def tieu_de(s):
    print("\n" + "=" * 70 + f"\n{s}\n" + "=" * 70)


# ---------------------------------------------------------------------------
# Dữ liệu dùng chung: Bảng 1.4 (giá nhà, số liệu giả định)
# ---------------------------------------------------------------------------
DIEN_TICH = np.array([45, 60, 80, 120], dtype=float)      # m²
PHONG_NGU = np.array([1, 2, 3, 4], dtype=float)
KHOANG_CACH = np.array([8, 5, 3, 2], dtype=float)         # km
GIA = np.array([1.9, 3.2, 5.1, 9.0])                      # tỷ đồng


# ---------------------------------------------------------------------------
# Phần 2. Dữ liệu và cách biểu diễn
# ---------------------------------------------------------------------------
def phan2():
    tieu_de("PHẦN 2. Dữ liệu: ma trận X, vector y, ŷ = Xw, chuẩn hóa, one-hot")
    # Ma trận đặc trưng X có thêm cột 1 (hệ số chặn): kích thước n x (d+1)
    X = np.column_stack([np.ones(4), DIEN_TICH, PHONG_NGU, KHOANG_CACH])
    y = GIA.reshape(-1, 1)
    print("X (4x4) =\n", X, "\ny =\n", y)

    # Một vector w tùy ý để minh họa ŷ = Xw (kiểm tra kích thước (4x4)(4x1) = 4x1)
    w = np.array([[0.5], [0.07], [0.3], [-0.1]])
    y_hat = X @ w
    print("X.shape =", X.shape, "| w.shape =", w.shape, "| ŷ.shape =", y_hat.shape)
    print("ŷ = Xw =\n", y_hat.round(3))

    # Chuẩn hóa cột diện tích (Bảng 2.5)
    mu, sigma = DIEN_TICH.mean(), DIEN_TICH.std()        # độ lệch chuẩn tổng thể
    z = (DIEN_TICH - mu) / sigma
    mm = (DIEN_TICH - DIEN_TICH.min()) / (DIEN_TICH.max() - DIEN_TICH.min())
    print(f"\nμ = {mu:.2f}, σ = {sigma:.2f}")
    print("z-score :", z.round(2))
    print("min-max :", mm.round(2))

    # Mã hóa one-hot cho đặc trưng 'quận' (Bảng 2.6)
    quan = np.array(["A", "B", "C"])
    one_hot = (quan[:, None] == np.array(["A", "B", "C"])[None, :]).astype(int)
    print("\nOne-hot (cột: là A, là B, là C):\n", one_hot)


# ---------------------------------------------------------------------------
# Phần 4. Khung huấn luyện
# ---------------------------------------------------------------------------
X1 = np.array([0.45, 0.6, 0.8, 1.2])        # diện tích (trăm m²)
Y1 = np.array([1.9, 3.2, 5.1, 9.0])         # giá (tỷ đồng)


def mat_mat(w):
    """Hàm mất mát MSE của mô hình ŷ = w·x."""
    return np.mean((w * X1 - Y1) ** 2)


def gradient(w):
    """Đạo hàm L'(w) = (2/n) Σ x(wx − y) = 1,32125 w − 8,8275."""
    return 2 * np.mean(X1 * (w * X1 - Y1))


def phan4():
    tieu_de("PHẦN 4. Hàm mất mát, hạ gradient, tốc độ học, vòng lặp huấn luyện")

    # 4.3 Bảng 4.2: mất mát với w = 5
    du_doan = 5 * X1
    print("Bảng 4.2 (w = 5): ŷ =", du_doan, "| sai số² =", ((du_doan - Y1) ** 2).round(4))
    print(f"L(5) = {mat_mat(5):.3f},  L(6) = {mat_mat(6):.3f},  L(6,681) = {mat_mat(6.681):.3f}")
    print(f"L'(w) = {gradient(1) - gradient(0):.5f}·w + {gradient(0):.4f}"
          "  (hệ số 1,32125 và hằng số -8,8275)")
    print(f"Đáy parabol: w* = {8.8275 / 1.32125:.3f}")

    # 4.4 Bảng 4.3: ba tốc độ học (quá nhỏ, phù hợp, quá lớn)
    print("\nBảng 4.3: w qua các lần lặp (w0 = 0)")
    print("t     η=0,05    η=0,5     η=1,6")
    quy_dao = {}
    for eta in (0.05, 0.5, 1.6):
        w, ds = 0.0, [0.0]
        for _ in range(5):
            w -= eta * gradient(w)
            ds.append(w)
        quy_dao[eta] = ds
    for t in range(6):
        print(f"{t}  " + "  ".join(f"{quy_dao[e][t]:9.3f}" for e in (0.05, 0.5, 1.6)))
    print("L(w) t=5: " + "  ".join(f"{mat_mat(quy_dao[e][5]):9.3f}" for e in (0.05, 0.5, 1.6)))
    for eta in (0.5, 1.6):
        print(f"η = {eta}: hệ số co |1 − 1,32125η| = {abs(1 - 1.32125 * eta):.3f}"
              f" -> {'hội tụ' if abs(1 - 1.32125 * eta) < 1 else 'phân kỳ'}")

    # 4.6 Vòng lặp huấn luyện đầy đủ (mô hình - mất mát - tối ưu - điều kiện dừng)
    print("\nVòng lặp huấn luyện, η = 0,5:")
    w, eta, tol = 0.0, 0.5, 1e-6
    for epoch in range(1, 101):
        y_hat = w * X1                          # mô hình
        loss = np.mean((y_hat - Y1) ** 2)       # hàm mất mát
        grad = 2 * np.mean(X1 * (y_hat - Y1))   # gradient
        if epoch in (1, 2, 3, 5, 10):
            print(f"  epoch {epoch:2d}: L = {loss:7.3f}, g = {grad:7.3f}, "
                  f"w sau cập nhật = {w - eta * grad:.3f}")
        if abs(grad) < tol:                     # điều kiện dừng
            break
        w -= eta * grad                         # cập nhật tham số
    print(f"  dừng ở epoch {epoch}: w = {w:.3f}, L = {loss:.3f}")   # 16 6.681 0.726

    # 4.4 So sánh hạ gradient thường và momentum trên L = ½(w1² + 25 w2²)
    print("\nHạ gradient thường và momentum trên L = ½(w1² + 25·w2²), xuất phát (−8; 1,2):")

    def L2(w):
        return 0.5 * (w[0] ** 2 + 25 * w[1] ** 2)

    def g2(w):
        return np.array([w[0], 25 * w[1]])

    w_gd = np.array([-8.0, 1.2])
    w_mo = w_gd.copy()
    v = np.zeros(2)
    eta_gd, eta_mo, beta = 0.07, 0.03, 0.8
    for t in range(1, 41):
        w_gd = w_gd - eta_gd * g2(w_gd)
        v = beta * v + g2(w_mo)                 # v ← βv + ∇L
        w_mo = w_mo - eta_mo * v                # w ← w − ηv
        if t in (5, 10, 20, 40):
            print(f"  sau {t:2d} lần lặp: L(GD) = {L2(w_gd):9.4f} | L(momentum) = {L2(w_mo):9.4f}")


# ---------------------------------------------------------------------------
# Phần 5. Đánh giá mô hình
# ---------------------------------------------------------------------------
def thang_do_phan_loai(tp, fn, fp, tn):
    n = tp + fn + fp + tn
    acc = (tp + tn) / n
    pre = tp / (tp + fp) if tp + fp else 0.0
    rec = tp / (tp + fn) if tp + fn else 0.0
    f1 = 2 * pre * rec / (pre + rec) if pre + rec else 0.0
    return acc, pre, rec, f1


def phan5():
    tieu_de("PHẦN 5. Ma trận nhầm lẫn và các thang đo")
    # Bảng 5.4: 200 sinh viên, lớp dương là "rớt"
    acc, pre, rec, f1 = thang_do_phan_loai(tp=40, fn=20, fp=10, tn=130)
    print(f"Ví dụ 200 SV: độ chính xác = {acc:.2f}, precision = {pre:.2f}, "
          f"recall = {rec:.2f}, F1 = {f1:.2f}")
    # Bài tập câu 15
    print("Câu 15 (TP=15, FP=5, FN=10, TN=170): "
          + ", ".join(f"{v:.3f}" for v in thang_do_phan_loai(15, 10, 5, 170)))
    # Độ chính xác có thể đánh lừa: 10 gian lận / 1000 giao dịch, luôn đoán "bình thường"
    acc, pre, rec, f1 = thang_do_phan_loai(tp=0, fn=10, fp=0, tn=990)
    print(f"Mô hình 'luôn bình thường': độ chính xác = {acc:.2%} nhưng recall = {rec:.2f}")

    # Thang đo hồi quy trên dữ liệu nhỏ
    y_that = np.array([1.9, 3.2, 5.1, 9.0])
    y_dd = 5 * X1
    mae = np.mean(np.abs(y_that - y_dd))
    rmse = np.sqrt(np.mean((y_that - y_dd) ** 2))
    r2 = 1 - np.sum((y_that - y_dd) ** 2) / np.sum((y_that - y_that.mean()) ** 2)
    print(f"\nHồi quy (w = 5): MAE = {mae:.3f}, RMSE = {rmse:.3f}, R² = {r2:.3f}")


# ---------------------------------------------------------------------------
# Phần 6. Thực hành với scikit-learn
# ---------------------------------------------------------------------------
def phan6():
    tieu_de("PHẦN 6. Mô hình đầu tiên cho dữ liệu giá nhà bằng scikit-learn")
    import pandas as pd
    from sklearn.model_selection import train_test_split, cross_val_score
    from sklearn.dummy import DummyRegressor
    from sklearn.impute import SimpleImputer
    from sklearn.preprocessing import StandardScaler, PolynomialFeatures
    from sklearn.linear_model import LinearRegression
    from sklearn.pipeline import make_pipeline
    from sklearn.metrics import mean_absolute_error, mean_squared_error

    # --- Bước 1 và 2: tạo và khám phá dữ liệu ---
    rng = np.random.default_rng(42)              # cố định hạt giống để tái lập
    n = 300
    dien_tich = rng.uniform(30, 150, n)
    phong_ngu = np.clip(np.round(dien_tich / 35 + rng.normal(0, 0.5, n)), 1, 5)
    khoang_cach = rng.uniform(1, 15, n)
    gia = (0.06 * dien_tich + 0.30 * phong_ngu - 0.12 * khoang_cach + 1.0
           + rng.normal(0, 0.6, n))
    df = pd.DataFrame({"dien_tich": dien_tich.round(1),
                       "phong_ngu": phong_ngu.astype(int),
                       "khoang_cach": khoang_cach.round(1),
                       "gia": gia.round(2)})
    df.loc[rng.choice(n, 10, replace=False), "khoang_cach"] = np.nan   # tạo giá trị thiếu
    print(df.head())
    print(df.shape)
    print(df.isna().sum())
    print(df.describe().round(2))

    # --- Bước 3: chia dữ liệu 60/20/20 ---
    X = df[["dien_tich", "phong_ngu", "khoang_cach"]]
    y = df["gia"]
    X_tv, X_test, y_tv, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
    X_train, X_val, y_train, y_val = train_test_split(X_tv, y_tv, test_size=0.25, random_state=42)
    print("\nSố mẫu huấn luyện / xác thực / kiểm tra:", len(X_train), len(X_val), len(X_test))

    # --- Bước 4 và 5: mô hình cơ sở, pipeline tuyến tính, huấn luyện ---
    base = DummyRegressor(strategy="mean").fit(X_train, y_train)
    print("MAE co so:", round(mean_absolute_error(y_val, base.predict(X_val)), 3))

    model = make_pipeline(SimpleImputer(strategy="median"),   # điền thiếu bằng trung vị
                          StandardScaler(),                   # chuẩn hóa z-score
                          LinearRegression())
    model.fit(X_train, y_train)                               # chỉ fit trên tập huấn luyện
    pred = model.predict(X_val)
    mae = mean_absolute_error(y_val, pred)
    rmse = np.sqrt(mean_squared_error(y_val, pred))
    print("MAE:", round(mae, 3), "RMSE:", round(rmse, 3),
          "R2:", round(model.score(X_val, y_val), 3))

    # --- Bước 6: kiểm định chéo và thử độ phức tạp ---
    cv = cross_val_score(model, X_tv, y_tv, cv=5, scoring="neg_mean_absolute_error")
    print("MAE 5-fold:", (-cv).round(3), "TB:", round(-cv.mean(), 3))

    print("\nBậc  MAE_huấn_luyện  MAE_xác_thực   (40 mẫu huấn luyện)")
    for bac in [1, 2, 3, 5]:
        m = make_pipeline(SimpleImputer(strategy="median"), StandardScaler(),
                          PolynomialFeatures(bac), LinearRegression())
        m.fit(X_train[:40], y_train[:40])
        e_tr = mean_absolute_error(y_train[:40], m.predict(X_train[:40]))
        e_va = mean_absolute_error(y_val, m.predict(X_val))
        print(f"{bac:3d}  {e_tr:14.3f}  {e_va:12.3f}")

    # --- Đánh giá cuối cùng: chạm tập kiểm tra đúng một lần ---
    print("\nTest MAE:", round(mean_absolute_error(y_test, model.predict(X_test)), 3))
    nha_moi = pd.DataFrame([[70, 2, 6]], columns=X.columns)
    print("Gia du doan:", round(model.predict(nha_moi)[0], 2), "ty dong")
    lr = model.named_steps["linearregression"]
    print(lr.intercept_.round(3), lr.coef_.round(3))


PHAN = {"2": phan2, "4": phan4, "5": phan5, "6": phan6}

if __name__ == "__main__":
    chon = sys.argv[1:] or list(PHAN)
    for k in chon:
        if k not in PHAN:
            print(f"Không có phần {k}. Các phần hợp lệ: {', '.join(PHAN)}")
            continue
        PHAN[k]()
