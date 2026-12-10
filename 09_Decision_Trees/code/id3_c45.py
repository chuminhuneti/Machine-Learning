import numpy as np
from scipy.stats import beta

def entropy_bit(d):
    """Entropy (bit) của vector đếm lớp d (có thể là số thực)."""
    d = np.asarray(d, float); p = d[d > 0] / d.sum()
    return float(-(p * np.log2(p)).sum())

# ======================================================================
# ID3: chỉ đặc trưng rời rạc, độ lợi thông tin, tách đa nhánh, mọc đến khi thuần
# ======================================================================
class ID3:
    def fit(self, X, y, ten):
        self.ten, self.K = ten, int(max(y)) + 1
        X, y = np.asarray(X, dtype=object), np.asarray(y, int)
        self.goc = self._xay(X, y, list(range(X.shape[1])))
        return self

    def _xay(self, X, y, con_lai):
        dem = np.bincount(y, minlength=self.K).astype(float)
        if (dem > 0).sum() == 1 or not con_lai:                  # thuần, hoặc hết đặc trưng
            return {"la": dem / dem.sum(), "n": len(y)}
        H = entropy_bit(dem)
        loi = {}
        for j in con_lai:                                        # độ lợi thông tin của từng đặc trưng
            sau = 0.0
            for v in set(X[:, j]):
                m = X[:, j] == v
                sau += m.sum() / len(y) * entropy_bit(np.bincount(y[m], minlength=self.K))
            loi[j] = H - sau
        j = max(con_lai, key=lambda k: (loi[k], -k))             # hòa thì lấy đặc trưng đứng trước
        nhanh = {}
        for v in sorted(set(X[:, j])):
            m = X[:, j] == v
            nhanh[v] = self._xay(X[m], y[m], [k for k in con_lai if k != j])
        return {"j": j, "nhanh": nhanh, "dem": dem, "n": len(y), "loi": loi[j]}

    def du_doan_mot(self, x):
        nut = self.goc
        while "la" not in nut:
            nut = nut["nhanh"].get(x[nut["j"]])
            if nut is None: return None
        return nut["la"]

    def predict(self, X):
        return np.array([self.du_doan_mot(x).argmax() for x in np.asarray(X, dtype=object)])

    def in_cay(self, nut=None, sau=0):
        nut = nut or self.goc
        if "la" in nut:
            print("  " * sau + f"-> lá (n={nut['n']}): {np.round(nut['la'], 2)}"); return
        for v, con in nut["nhanh"].items():
            print("  " * sau + f"{self.ten[nut['j']]} = {v}  (độ lợi {nut['loi']:.4f})")
            self.in_cay(con, sau + 1)

# ======================================================================
# C4.5: tỉ số độ lợi, ngưỡng cho đặc trưng liên tục, giá trị thiếu, cắt tỉa bi quan, luật
# Giá trị thiếu được biểu diễn bằng None. Mỗi mẫu có một trọng số (mẫu bị chia nhỏ khi gặp giá trị thiếu).
# ======================================================================
def can_tren(E, N, CF=0.25):
    """Cận trên (độ tin cậy CF) của tỉ lệ lỗi khi quan sát E lỗi trên N mẫu: nghiệm của P(X <= E) = CF."""
    return 1.0 if E >= N else float(beta.ppf(1 - CF, E + 1, N - E))

class C45:
    def __init__(self, loai, CF=0.25, min_objs=2):
        self.loai, self.CF, self.min_objs = loai, CF, min_objs   # loai[j] in {"so", "roi_rac"}

    def fit(self, X, y, ten, prune=True):
        self.ten, self.K = ten, int(max(y)) + 1
        self.X, self.y = np.asarray(X, dtype=object), np.asarray(y, int)
        self.goc = self._xay(np.arange(len(y)), np.ones(len(y)))
        if prune: self.goc = self._tia(self.goc)
        return self

    def _dem(self, idx, w):
        return np.bincount(self.y[idx], weights=w, minlength=self.K)

    def _danh_gia(self, idx, w, j):
        """Trả về (độ lợi, split_info, tham_so, các nhóm) của đặc trưng j; None nếu không hợp lệ."""
        W = w.sum(); v = self.X[idx, j]; biet = np.array([a is not None for a in v])
        if biet.sum() == 0: return None
        Wb = w[biet].sum(); F = Wb / W
        Hb = entropy_bit(self._dem(idx[biet], w[biet]))
        if self.loai[j] == "roi_rac":
            gia_tri = sorted(set(v[biet])); ung = [None]
        else:
            x = v[biet].astype(float); gia_tri = sorted(set(x)); ung = list(gia_tri[:-1])      # ngưỡng = giá trị dữ liệu liền dưới trung điểm
            if not ung: return None
        tot = None
        for t in ung:
            if self.loai[j] == "roi_rac": nhom = [biet & np.array([a == g for a in v]) for g in gia_tri]
            else:
                tr = biet & np.array([a is not None and float(a) <= t for a in v]); nhom = [tr, biet & ~tr]
            ws = [w[m].sum() for m in nhom]
            if sum(1 for a in ws if a >= self.min_objs) < 2: continue
            sau = sum(a / Wb * entropy_bit(self._dem(idx[m], w[m])) for a, m in zip(ws, nhom))
            loi = F * (Hb - sau)
            if tot is None or loi > tot[0] + 1e-12: tot = (loi, t, nhom, ws)
        if tot is None: return None
        loi, t, nhom, ws = tot
        p = np.array(ws + ([W - Wb] if W - Wb > 1e-12 else [])) / W
        split_info = float(-(p[p > 0] * np.log2(p[p > 0])).sum())
        return loi, split_info, t, nhom, ws, gia_tri

    def _xay(self, idx, w):
        dem = self._dem(idx, w); W = w.sum()
        if (dem > 1e-12).sum() == 1: return {"la": dem / W, "n": W, "dem": dem}
        ds = {j: self._danh_gia(idx, w, j) for j in range(self.X.shape[1])}
        ds = {j: r for j, r in ds.items() if r is not None and r[0] > 1e-12}
        if not ds: return {"la": dem / W, "n": W, "dem": dem}
        tb = np.mean([r[0] for r in ds.values()])
        ung = [j for j, r in ds.items() if r[0] >= tb - 1e-12]                 # chỉ xét đặc trưng có độ lợi >= trung bình
        j = max(ung, key=lambda k: (ds[k][0] / ds[k][1], -k))
        loi, si, t, nhom, ws, gia_tri = ds[j]
        v = self.X[idx, j]; thieu = np.array([a is None for a in v]); Wb = sum(ws)
        nhanh = {}
        for i, (m, wb) in enumerate(zip(nhom, ws)):
            w_moi = w.copy(); w_moi[thieu] = w[thieu] * wb / Wb              # mẫu thiếu giá trị đi vào mọi nhánh
            chon = m | thieu
            khoa = gia_tri[i] if self.loai[j] == "roi_rac" else ("<=" if i == 0 else ">")
            nhanh[khoa] = (wb / Wb, self._xay(idx[chon], w_moi[chon]))
        return {"j": j, "t": t, "nhanh": nhanh, "dem": dem, "n": W, "loi": loi, "ti_so": loi / si}

    def _loi_la(self, nut):
        E = nut["dem"].sum() - nut["dem"].max()                 # số lỗi nếu thành lá (dự đoán lớp đa số)
        return nut["n"] * can_tren(E, nut["n"], self.CF)

    def _tia(self, nut):                                                        # cắt tỉa bi quan, từ dưới lên
        if "la" in nut: return nut
        for k, (p, con) in list(nut["nhanh"].items()): nut["nhanh"][k] = (p, self._tia(con))
        def uoc(n): return self._loi_la(n) if "la" in n else sum(uoc(c) for _, c in n["nhanh"].values())
        loi_la, loi_cay = self._loi_la(nut), sum(uoc(c) for _, c in nut["nhanh"].values())
        if loi_la <= loi_cay + 1e-9:
            return {"la": nut["dem"] / nut["n"], "n": nut["n"], "dem": nut["dem"]}
        return nut

    def phan_phoi(self, x, nut=None):
        nut = nut or self.goc
        if "la" in nut: return nut["la"]
        v = x[nut["j"]]
        if v is None: return sum(p * self.phan_phoi(x, c) for p, c in nut["nhanh"].values())
        if self.loai[nut["j"]] == "so": khoa = "<=" if float(v) <= nut["t"] else ">"
        else:
            khoa = v
            if khoa not in nut["nhanh"]: return nut["dem"] / nut["n"]
        return self.phan_phoi(x, nut["nhanh"][khoa][1])

    def predict(self, X):
        return np.array([self.phan_phoi(x).argmax() for x in np.asarray(X, dtype=object)])

    def in_cay(self, nut=None, sau=0):
        nut = nut or self.goc
        if "la" in nut:
            print("  " * sau + f"-> lá (n={nut['n']:.2f}): {np.round(nut['la'], 2)}"); return
        for k, (p, con) in nut["nhanh"].items():
            dk = f"{self.ten[nut['j']]} {k} {nut['t']:g}" if self.loai[nut["j"]] == "so" else f"{self.ten[nut['j']]} = {k}"
            print("  " * sau + f"{dk}  (tỉ số độ lợi {nut['ti_so']:.4f})")
            self.in_cay(con, sau + 1)

    # ---- chuyển cây thành luật, rút gọn từng luật bằng ước lượng bi quan, rồi xếp thành danh sách có thứ tự
    def _thoa_hang(self, x, cond):
        j, k, t = cond; v = x[j]
        if v is None: return False
        if self.loai[j] == "so": return float(v) <= t if k == "<=" else float(v) > t
        return v == k

    def _loi_luat(self, dk, c):
        phu = [i for i in range(len(self.y)) if all(self._thoa_hang(self.X[i], d) for d in dk)]
        N = len(phu); E = sum(self.y[i] != c for i in phu)
        return can_tren(E, N, self.CF) if N else 1.0           # tỉ lệ lỗi bi quan của luật

    def _rut_gon(self, dk, c):
        dk, loi, doi = list(dk), self._loi_luat(dk, c), True
        while doi and dk:
            doi = False
            for d in dk:
                moi = [e for e in dk if e is not d]
                if self._loi_luat(moi, c) <= loi + 1e-12:         # bỏ điều kiện nếu lỗi bi quan không tăng
                    dk, loi, doi = moi, self._loi_luat(moi, c), True; break
        return dk, c

    def luat(self):
        ds = []
        def di(nut, dk):
            if "la" in nut: ds.append((list(dk), int(nut["la"].argmax()))); return
            for k, (_, con) in nut["nhanh"].items(): di(con, dk + [(nut["j"], k, nut["t"])])
        di(self.goc, [])
        return ds                                                  # luật nguyên bản: mỗi lá một luật, loại trừ nhau

    def danh_sach_luat(self):
        thay, thay_khoa = [], set()
        for dk, c in (self._rut_gon(dk, c) for dk, c in self.luat()):
            khoa = (tuple(map(repr, dk)), c)
            if khoa not in thay_khoa: thay_khoa.add(khoa); thay.append((self._loi_luat(dk, c), dk, c))
        thay.sort(key=lambda r: r[0])                              # luật ít lỗi bi quan nhất đứng trước
        phu = {i for i in range(len(self.y)) for _, dk, _ in thay if all(self._thoa_hang(self.X[i], d) for d in dk)}
        con = self.y[[i for i in range(len(self.y)) if i not in phu]]
        mac_dinh = int(np.bincount(con if len(con) else self.y, minlength=self.K).argmax())
        return thay, mac_dinh

    def predict_luat(self, X):
        thay, md = self.danh_sach_luat(); kq = []
        for x in np.asarray(X, dtype=object):
            kq.append(next((c for _, dk, c in thay if all(self._thoa_hang(x, d) for d in dk)), md))
        return np.array(kq)

    def _mo_ta(self, dk):
        return " VÀ ".join(f"{self.ten[j]} {k} {t:g}" if self.loai[j] == "so" else f"{self.ten[j]} = {k}" for j, k, t in dk) or "(luôn đúng)"

    def in_luat(self, ten_lop):
        thay, md = self.danh_sach_luat()
        for loi, dk, c in thay: print(f"NẾU {self._mo_ta(dk)} THÌ {ten_lop[c]}   (lỗi bi quan {loi:.2f})")
        print(f"NGƯỢC LẠI: {ten_lop[md]}")
