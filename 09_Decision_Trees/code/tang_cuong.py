import numpy as np
from sklearn.tree import DecisionTreeClassifier, DecisionTreeRegressor

def softmax(S):
    S = S - S.max(axis=1, keepdims=True)
    E = np.exp(S)
    return E / E.sum(axis=1, keepdims=True)

# ======================================================================
# AdaBoost hai lớp: trọng số mẫu, cây gốc, mất mát mũ
# ======================================================================
class AdaBoost:
    def __init__(self, so_vong=50, do_sau=1):
        self.so_vong, self.do_sau = so_vong, do_sau

    def fit(self, X, y):
        X, y = np.asarray(X, float), np.where(np.asarray(y) == 1, 1, -1)       # nhãn về {-1, +1}
        n = len(y); w = np.full(n, 1.0 / n)
        self.cay, self.alpha, self.Z, self.w_lich_su = [], [], [], [w.copy()]
        for _ in range(self.so_vong):
            t = DecisionTreeClassifier(max_depth=self.do_sau, random_state=0).fit(X, y, sample_weight=w)
            d = t.predict(X)
            eps = w[d != y].sum()                                               # sai số có trọng số
            if eps >= 0.5: break                                                # cây gốc không hơn đoán mò
            a = 0.5 * np.log((1 - max(eps, 1e-12)) / max(eps, 1e-12))
            w = w * np.exp(-a * y * d); Z = w.sum(); w = w / Z                  # tăng trọng số mẫu sai, giảm mẫu đúng
            self.cay.append(t); self.alpha.append(a); self.Z.append(Z); self.w_lich_su.append(w.copy())
        return self

    def diem(self, X):                                                          # F(x) = tổng alpha_m * h_m(x)
        X = np.asarray(X, float)
        return sum(a * t.predict(X) for a, t in zip(self.alpha, self.cay))

    def predict(self, X):
        return (self.diem(X) > 0).astype(int)

# ======================================================================
# Cây tăng cường gradient: phân loại nhiều lớp (softmax, phần dư giả E = Y - P) và hồi quy (bình phương sai số)
# ======================================================================
class TangCuongGradient:
    def __init__(self, loai="phan_loai", so_cay=100, toc_do=0.1, do_sau=3, subsample=1.0, seed=0):
        self.loai, self.so_cay, self.toc_do, self.do_sau, self.subsample, self.seed = loai, so_cay, toc_do, do_sau, subsample, seed

    def fit(self, X, y, X_val=None, y_val=None, dung_som=None):
        X = np.asarray(X, float); n = len(X); rng = np.random.default_rng(self.seed)
        if self.loai == "phan_loai":
            y = np.asarray(y, int); self.K = int(y.max()) + 1; Y = np.eye(self.K)[y]
            self.F0 = np.log(Y.mean(axis=0)); F = np.tile(self.F0, (n, 1))      # F_0 = log tỉ lệ lớp
        else:
            y = np.asarray(y, float); self.F0 = y.mean(); F = np.full(n, self.F0)
        self.vong, self.mat_mat_val = [], []
        for m in range(self.so_cay):
            idx = np.sort(rng.choice(n, int(self.subsample * n), replace=False)) if self.subsample < 1 else np.arange(n)
            if self.loai == "phan_loai":
                E = Y - softmax(F)                                              # phần dư giả: âm gradient của cross-entropy theo điểm số
                moi = []
                for k in range(self.K):                                         # mỗi lớp một cây hồi quy khớp cột k của E
                    t = DecisionTreeRegressor(max_depth=self.do_sau, random_state=0).fit(X[idx], E[idx, k])
                    la = t.apply(X); gamma = {}
                    for l in np.unique(la[idx]):                                # giá trị lá: một bước Newton (Friedman)
                        e = E[idx][la[idx] == l, k]
                        gamma[l] = (self.K - 1) / self.K * e.sum() / max((np.abs(e) * (1 - np.abs(e))).sum(), 1e-12)
                    F[:, k] += self.toc_do * np.array([gamma[l] for l in la]); moi.append((t, gamma))
                self.vong.append(moi)
            else:
                E = y - F                                                       # phần dư thật = âm gradient của (1/2)(y - F)^2
                t = DecisionTreeRegressor(max_depth=self.do_sau, random_state=0).fit(X[idx], E[idx])
                F += self.toc_do * t.predict(X); self.vong.append(t)
            if X_val is not None:
                self.mat_mat_val.append(self._mat_mat(y_val, self.diem(X_val, m + 1)))
                if dung_som and m >= dung_som and min(self.mat_mat_val[-dung_som:]) >= min(self.mat_mat_val[:-dung_som]) - 1e-9:
                    break
        return self

    def _mat_mat(self, y, F):
        if self.loai == "phan_loai":
            return -np.log(softmax(F)[np.arange(len(y)), np.asarray(y, int)] + 1e-12).mean()
        return np.mean((np.asarray(y, float) - F) ** 2)

    def diem(self, X, so_vong=None):                                            # F_M(x) = F_0 + toc_do * tổng các cây
        X = np.asarray(X, float); so_vong = len(self.vong) if so_vong is None else so_vong
        if self.loai == "phan_loai":
            F = np.tile(self.F0, (len(X), 1))
            for moi in self.vong[:so_vong]:
                for k, (t, gamma) in enumerate(moi): F[:, k] += self.toc_do * np.array([gamma[l] for l in t.apply(X)])
            return F
        return self.F0 + self.toc_do * sum(t.predict(X) for t in self.vong[:so_vong])

    def predict_proba(self, X, so_vong=None):
        return softmax(self.diem(X, so_vong))

    def predict(self, X, so_vong=None):
        return self.predict_proba(X, so_vong).argmax(axis=1) if self.loai == "phan_loai" else self.diem(X, so_vong)
