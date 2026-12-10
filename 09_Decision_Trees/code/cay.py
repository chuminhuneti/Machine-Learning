import numpy as np
from itertools import combinations

# ---- Các độ bất thuần: nhận thống kê S (m, p) và cỡ nút n (m,), trả về m giá trị
def gini(S, n):
    P = S / n[:, None]
    return 1 - (P ** 2).sum(axis=1)

def entropy(S, n):
    P = S / n[:, None]
    L = np.where(P > 0, P * np.log(np.where(P > 0, P, 1.0)), 0.0)
    return -L.sum(axis=1)

def sai_so(S, n):
    return 1 - (S / n[:, None]).max(axis=1)

def phuong_sai(S, n):                       # S[:, 0] = tổng y, S[:, 1] = tổng y^2
    return S[:, 1] / n - (S[:, 0] / n) ** 2

class CayQuyetDinh:
    def __init__(self, bai_toan="phan_loai", tieu_chi=gini, max_depth=None,
                 min_samples_split=2, min_samples_leaf=1, min_gain=0.0):
        self.bai_toan, self.tieu_chi = bai_toan, tieu_chi
        self.max_depth, self.min_split = max_depth, min_samples_split
        self.min_leaf, self.min_gain = min_samples_leaf, min_gain

    def fit(self, X, y, loai=None):
        self.X = np.asarray(X, dtype=object)
        self.loai = loai or ["so"] * self.X.shape[1]
        if self.bai_toan == "phan_loai":
            self.K = int(max(y)) + 1
            self.T = np.eye(self.K)[np.asarray(y, int)]          # thống kê từng mẫu: one-hot
        else:
            y = np.asarray(y, float)
            self.T = np.c_[y, y ** 2]                            # thống kê từng mẫu: [y, y^2]
        self.goc = self._moc(np.arange(len(self.T)), 0)
        return self

    def _I(self, S, n):
        return self.tieu_chi(np.atleast_2d(S), np.atleast_1d(n))

    def _la(self, S, n):
        return {"la": S / n if self.bai_toan == "phan_loai" else S[0] / n, "n": n}

    def _moc(self, idx, sau):
        n, S = len(idx), self.T[idx].sum(axis=0)
        if (n < self.min_split or (self.max_depth is not None and sau >= self.max_depth)
                or self._I(S, n)[0] < 1e-12):                    # điều kiện dừng
            return self._la(S, n)
        tot = self._tim_tach(idx, self._I(S, n)[0])
        if tot is None or tot["loi"] < self.min_gain:            # không có tách hợp lệ / độ lợi quá nhỏ
            return self._la(S, n)
        v = self.X[idx, tot["j"]]
        trai = (v.astype(float) <= tot["tham_so"]) if self.loai[tot["j"]] == "so" else np.isin(v, list(tot["tham_so"]))
        return {**{k: tot[k] for k in ("j", "tham_so", "loi")}, "loai": self.loai[tot["j"]], "n": n,
                "trai": self._moc(idx[trai], sau + 1), "phai": self._moc(idx[~trai], sau + 1)}

    def _tim_tach(self, idx, I_cha):
        tot = None
        for j in range(self.X.shape[1]):
            r = self._quet_so(idx, j) if self.loai[j] == "so" else self._quet_roi_rac(idx, j)
            if r is not None and (tot is None or r[0] < tot["I_sau"] - 1e-12):
                tot = {"I_sau": r[0], "j": j, "tham_so": r[1], "loi": I_cha - r[0]}
        return tot

    def _quet_so(self, idx, j):                                  # sắp xếp một lần, quét cộng dồn
        x = self.X[idx, j].astype(float); o = np.argsort(x, kind="stable"); xs = x[o]
        cum = np.cumsum(self.T[idx][o], axis=0); n = len(idx); nl = np.arange(1, n)
        ok = (xs[:-1] < xs[1:]) & (nl >= self.min_leaf) & (n - nl >= self.min_leaf)
        if not ok.any(): return None
        SL, nl = cum[:-1][ok], nl[ok]; SR, nr = cum[-1] - SL, n - nl
        I_sau = (nl * self.tieu_chi(SL, nl) + nr * self.tieu_chi(SR, nr)) / n
        k = I_sau.argmin()
        return I_sau[k], (xs[:-1][ok][k] + xs[1:][ok][k]) / 2

    def _quet_roi_rac(self, idx, j):                             # duyệt 2^(q-1) - 1 tập con
        v = self.X[idx, j]; muc = sorted(set(v)); n = len(idx); best = None
        for r in range(len(muc) - 1):
            for them in combinations(muc[1:], r):
                A = {muc[0], *them}; trai = np.isin(v, list(A)); nl = trai.sum()
                if nl < self.min_leaf or n - nl < self.min_leaf: continue
                SL = self.T[idx][trai].sum(axis=0); SR = self.T[idx].sum(axis=0) - SL
                I_sau = (nl * self._I(SL, nl)[0] + (n - nl) * self._I(SR, n - nl)[0]) / n
                if best is None or I_sau < best[0] - 1e-12: best = (I_sau, A)
        return best

    def _dich(self, x):
        nut = self.goc
        while "la" not in nut:
            j = nut["j"]
            thoa = float(x[j]) <= nut["tham_so"] if nut["loai"] == "so" else x[j] in nut["tham_so"]
            nut = nut["trai"] if thoa else nut["phai"]
        return nut["la"]

    def predict_proba(self, X):
        return np.array([self._dich(x) for x in np.asarray(X, dtype=object)])

    def predict(self, X):
        P = self.predict_proba(X)
        return P.argmax(axis=1) if self.bai_toan == "phan_loai" else P

    def in_cay(self, ten, nut=None, sau=0):
        nut = nut or self.goc
        if "la" in nut:
            print("  " * sau + f"-> lá (n={nut['n']}): {np.round(nut['la'], 3)}"); return
        q = f"{ten[nut['j']]} <= {nut['tham_so']:.2f}" if nut["loai"] == "so" else f"{ten[nut['j']]} thuộc {sorted(nut['tham_so'])}"
        print("  " * sau + f"{q} ?  (n={nut['n']}, độ lợi={nut['loi']:.4f})")
        self.in_cay(ten, nut["trai"], sau + 1); self.in_cay(ten, nut["phai"], sau + 1)
