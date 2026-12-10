import numpy as np
from sklearn.tree import DecisionTreeClassifier

class RungNgauNhien:
    """Bagging (max_features=None) hoặc rừng ngẫu nhiên (max_features < d), cho phân loại.
    Lớp tổ hợp tự viết; mỗi cây dùng DecisionTreeClassifier với max_features (chọn ngẫu nhiên đặc trưng ở MỖI nút)."""

    def __init__(self, so_cay=200, max_features="sqrt", seed=0, **tham_so_cay):
        self.so_cay, self.max_features, self.seed, self.tham_so_cay = so_cay, max_features, seed, tham_so_cay

    def fit(self, X, y):
        X, y = np.asarray(X, float), np.asarray(y, int)
        n, self.K = len(y), int(y.max()) + 1
        rng = np.random.default_rng(self.seed)
        self.cay, self.trong_tui = [], np.zeros((self.so_cay, n), bool)       # trong_tui[b, i] = True nếu mẫu i thuộc mẫu bootstrap thứ b
        for b in range(self.so_cay):
            chi_so = rng.integers(0, n, n)                                      # bootstrap: n mẫu có hoàn lại
            self.trong_tui[b, chi_so] = True
            t = DecisionTreeClassifier(max_features=self.max_features, random_state=int(rng.integers(1 << 30)), **self.tham_so_cay)
            self.cay.append(t.fit(X[chi_so], y[chi_so]))
        self._X, self._y = X, y
        return self

    def _xac_suat_cay(self, t, X):                                              # ma trận P_b (n x K), đủ K cột kể cả khi cây không thấy một lớp
        P = np.zeros((len(X), self.K)); P[:, t.classes_] = t.predict_proba(X); return P

    def predict_proba(self, X):                                                 # P_bar = (1/B) * tổng các P_b
        X = np.asarray(X, float)
        return sum(self._xac_suat_cay(t, X) for t in self.cay) / self.so_cay

    def predict(self, X):
        return self.predict_proba(X).argmax(axis=1)

    def oob_proba(self):
        """Mỗi mẫu chỉ được dự đoán bởi các cây KHÔNG thấy nó trong mẫu bootstrap."""
        tong, dem = np.zeros((len(self._y), self.K)), np.zeros(len(self._y))
        for b, t in enumerate(self.cay):
            ngoai = ~self.trong_tui[b]
            if ngoai.any():
                tong[ngoai] += self._xac_suat_cay(t, self._X[ngoai]); dem[ngoai] += 1
        return tong / np.maximum(dem, 1)[:, None], dem

    def oob_accuracy(self):
        P, dem = self.oob_proba(); co = dem > 0
        return (P[co].argmax(axis=1) == self._y[co]).mean()

    def do_quan_trong_mdi(self):                                                # giảm bất thuần trung bình (đã chuẩn hóa từng cây)
        return np.mean([t.feature_importances_ for t in self.cay], axis=0)

    def do_quan_trong_hoan_vi(self, lan_lap=3, seed=0):
        """Hoán vị trên mẫu ngoài túi của từng cây: giảm độ chính xác khi xáo trộn đặc trưng j."""
        rng = np.random.default_rng(seed); d = self._X.shape[1]; giam = np.zeros(d)
        for b, t in enumerate(self.cay):
            ngoai = np.where(~self.trong_tui[b])[0]
            if len(ngoai) == 0: continue
            Xo, yo = self._X[ngoai], self._y[ngoai]; goc = (t.predict(Xo) == yo).mean()
            for j in range(d):
                for _ in range(lan_lap):
                    Xh = Xo.copy(); Xh[:, j] = rng.permutation(Xh[:, j])
                    giam[j] += (goc - (t.predict(Xh) == yo).mean()) / lan_lap
        return giam / self.so_cay
