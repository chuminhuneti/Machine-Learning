# **09. Decision Tree Models – Các mô hình cây quyết định**

## 1. Giới thiệu

Cây quyết định (Decision Tree) là nhóm mô hình học máy sử dụng cấu trúc cây để biểu diễn các quy tắc phân chia dữ liệu. Mô hình có thể được sử dụng cho cả bài toán phân loại và hồi quy.

Từ nền tảng cây quyết định, nhiều thuật toán học tổ hợp (Ensemble Learning) được phát triển nhằm cải thiện độ chính xác và khả năng tổng quát hóa của mô hình, tiêu biểu như Random Forest và Gradient Boosting.

## 2. Nội dung

- Cấu trúc và nguyên lý hoạt động của cây quyết định.
- Phân chia dữ liệu và lựa chọn đặc trưng.
- Entropy và Information Gain.
- Gini Index.
- Cây quyết định phân loại (Classification Tree).
- Cây quyết định hồi quy (Regression Tree).
- Điều kiện dừng và độ sâu của cây.
- Pruning và kiểm soát Overfitting.
- Ensemble Learning.
- Random Forest.
- Gradient Boosting.
- XGBoost.

## 3. Học liệu

| Thư mục | Nội dung |
|---|---|
| `notebooks/` | Notebook thực hành các mô hình cây quyết định |
| `code/` | Mã nguồn Python |
| `documents/` | Tài liệu bài giảng [Đọc tài liệu PDF](documents/Decision_Tree.pdf)|
| `html/` | Bài giảng trực tuyến |
| `slides/` | Slide trình chiếu |

## 4. Công cụ sử dụng

- Python
- NumPy, Pandas, Matplotlib
- Scikit-learn
- XGBoost

## 5. Mục tiêu học tập

Sau khi hoàn thành bài học, người học có thể giải thích cách xây dựng cây quyết định, hiểu các tiêu chí phân chia dữ liệu, kiểm soát độ phức tạp của cây và áp dụng các phương pháp học tổ hợp như Random Forest, Gradient Boosting và XGBoost.



# XX. Cây quyết định (Decision Tree)

## 1. Giới thiệu

Các bài trước đi từ Perceptron, Logistic Regression, Softmax Regression đến mạng nơ-ron: mô hình là một hàm trơn có tham số $\mathbf{W}$, được huấn luyện bằng cách giảm dần hàm mất mát theo gradient. Bài này chuyển sang một cách nghĩ khác: **hỏi lần lượt từng câu đúng/sai về một đặc trưng và chia dữ liệu theo câu trả lời**. Cách làm này giống cách con người ra quyết định, không cần tính tích vô hướng, không cần gradient và không cần chuẩn hóa đặc trưng.

Bài học đi từ một cây đơn (cấu trúc, cách huấn luyện tham lam, ba thuật toán ID3, C4.5, CART, cơ chế học và quá khớp) đến các mô hình tổ hợp xây trên cây: **rừng ngẫu nhiên** (giảm phương sai bằng trung bình) và **boosting** (giảm thiên lệch bằng cách sửa lỗi tuần tự). Trên dữ liệu bảng, các mô hình này thường ngang hoặc hơn mạng nơ-ron. Các ví dụ xuyên suốt gồm bài toán đậu hay rớt của sinh viên, ba vòng tròn đồng tâm, hai trăng và các bộ dữ liệu Iris, Breast Cancer, Wine.

Ký hiệu thống nhất với các bài trước: đại lượng vô hướng viết chữ thường in nghiêng, vector viết **chữ thường in đậm** (ví dụ $\mathbf{x}$, $\mathbf{p}_t$), ma trận viết **chữ hoa in đậm** (ví dụ $\mathbf{X}$, $\mathbf{Y}$, $\mathbf{P}$, $\mathbf{Z}$).

## 2. Mục tiêu học tập

Sau khi học xong bài này, người học có thể:

- Giải thích vì sao cây là mô hình hằng từng khúc với biên quyết định song song các trục, và so sánh với Softmax Regression, mạng nơ-ron và k-NN.
- Mô tả cấu trúc cây (nút gốc, nút trong, nút lá, độ sâu), đọc cây thành các luật "nếu ... thì ..." và viết dự đoán dưới dạng ma trận $\widehat{\mathbf{P}}=\mathbf{Z}\mathbf{C}$.
- Tính entropy, chỉ số Gini, sai số phân loại, phương sai và độ lợi; chọn phép tách tham lam và tìm ngưỡng tốt nhất của đặc trưng số.
- Phân biệt ID3, C4.5 và CART; hiểu cắt tỉa bi quan và cắt tỉa chi phí và độ phức tạp.
- Giải thích quá khớp, thiên lệch và phương sai, tính bất ổn của cây và các giới hạn như không ngoại suy.
- Giải thích bagging, bootstrap, mẫu ngoài túi (OOB), rừng ngẫu nhiên và độ quan trọng đặc trưng (MDI, hoán vị).
- Giải thích AdaBoost, gradient boosting (phần dư giả là âm gradient, $\mathbf{E}=\mathbf{Y}-\mathbf{P}$) và trực giác về XGBoost, LightGBM.
- Đánh giá mô hình bằng ma trận nhầm lẫn, precision, recall, $F_1$, AUC, $R^2$; chọn siêu tham số bằng kiểm định chéo, OOB và dừng sớm; chẩn đoán bằng đường cong học.
- Cài đặt cây, rừng ngẫu nhiên và boosting từ đầu bằng Python và đối chiếu với scikit-learn.
- Nhận biết các mở rộng: dữ liệu thiếu, mất cân bằng lớp, giải thích mô hình (PD, ICE, Shapley).

## 3. Nội dung

| Mục | Chủ đề | Ý chính |
| --- | --- | --- |
| 1 | Từ các mô hình trước đến cây quyết định | Hạn chế của mô hình tuyến tính và mạng nơ-ron trên dữ liệu bảng; ý tưởng "chia để trị"; cây là mô hình hằng từng khúc; cây như "láng giềng thích nghi" so với k-NN; bài toán XOR và giới hạn của thuật toán tham lam |
| 2 | Mô hình cây quyết định | Nút gốc, nút trong, nút lá, độ sâu, luật IF-THEN; câu hỏi tách cho đặc trưng số và rời rạc; dự đoán ở lá và dạng ma trận $\widehat{\mathbf{P}}=\mathbf{Z}\mathbf{C}$; biên song song trục; độ phủ, độ tin cậy, độ quan trọng đặc trưng |
| 3 | Huấn luyện cây: độ bất thuần và tách nút tham lam | Entropy, Gini, sai số phân loại, phương sai; độ lợi và tính không âm (bất đẳng thức Jensen); khung đệ quy và điều kiện dừng; tìm ngưỡng bằng sắp xếp và quét cộng dồn; cây hồi quy; ví dụ tính tay và mã hóa cây từ đầu |
| 4 | Ba thuật toán kinh điển: ID3, C4.5 và CART | Độ lợi thông tin và điểm yếu của ID3; tỉ số độ lợi, đặc trưng liên tục, giá trị thiếu, cắt tỉa bi quan của C4.5; tách nhị phân, cắt tỉa chi phí và độ phức tạp, tách thay thế của CART; vị trí của scikit-learn |
| 5 | Phân tích cơ chế học của cây | Tác động của nhãn sai và ngoại lai; không có gradient, tham lam không bảo đảm tối ưu toàn cục; quá khớp, thiên lệch và phương sai; cắt tỉa như điều chuẩn hóa; bất ổn, không ngoại suy, không bất biến phép xoay |
| 6 | Tổ hợp bằng trung bình: bagging và rừng ngẫu nhiên | Phương sai của trung bình $\rho\sigma^{2}+\frac{1-\rho}{B}\sigma^{2}$; bootstrap và OOB; chọn ngẫu nhiên $m$ đặc trưng ở mỗi nút; trung bình ma trận xác suất; độ quan trọng MDI và hoán vị |
| 7 | Tổ hợp bằng sửa lỗi: boosting và cây tăng cường gradient | AdaBoost và mất mát mũ; gradient boosting với phần dư giả; boosting nhiều lớp với $\mathbf{E}=\mathbf{Y}-\mathbf{P}$; tốc độ học, số cây, độ sâu cây yếu, dừng sớm; XGBoost và LightGBM |
| 8 | Đánh giá, trực quan hóa và chọn siêu tham số | Vùng quyết định và cấu trúc cây; ma trận nhầm lẫn, precision, recall, $F_1$, AUC, $R^2$; kiểm định chéo, OOB, quy tắc một sai số chuẩn; đường cong học; so sánh với Logistic, Softmax, k-NN |
| 9 | Tổng kết và mở rộng | Ưu điểm và hạn chế của mô hình cây; so sánh toàn chuỗi mô hình; dữ liệu thiếu (MCAR, MAR, MNAR), mất cân bằng lớp, PD, ICE, Shapley; bài tập thực hành |

## 4. Học liệu

| Thư mục | Nội dung |
|---|---|
| `notebooks/` | Notebook thực hành: [Xem trên GitHub](notebooks/Cay_quyet_dinh_Colab.ipynb) · [Mở bằng Google Colab](https://colab.research.google.com/github/chuminhuneti/Machine-Learning/blob/main/XX_Cay_quyet_dinh/notebooks/Cay_quyet_dinh_Colab.ipynb) · [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/chuminhuneti/Machine-Learning/blob/main/XX_Cay_quyet_dinh/notebooks/Cay_quyet_dinh_Colab.ipynb) |
| `code/` | Mã nguồn Python: [Cây quyết định từ đầu](code/cay.py) · [ID3 và C4.5 từ đầu](code/id3_c45.py) · [Thí nghiệm phân tích cơ chế học](code/phan_tich_cay.py) · [Rừng ngẫu nhiên](code/rung_ngau_nhien.py) · [AdaBoost và gradient boosting](code/tang_cuong.py) · [So sánh với scikit-learn](code/so_sanh_sklearn.py) |
| `documents/` | Tài liệu học tập: [Tài liệu bài giảng (Decision_tree.docx)](documents/Decision_tree.docx) · [Ngân hàng câu hỏi trắc nghiệm](documents/Cau_hoi_trac_nghiem_Decision_tree.docx) |

## 5. Công cụ thực hành

Sinh viên có thể sử dụng các công cụ sau:

- **Google Colab**: chạy notebook trực tiếp trên trình duyệt, không cần cài đặt.
- **Python 3**: ngôn ngữ lập trình chính của bài.
- **NumPy**: tính toán trên vector và ma trận, cài đặt cây và các mô hình tổ hợp từ đầu.
- **SciPy**: các hàm thống kê (ví dụ `scipy.stats.beta` trong cắt tỉa bi quan của C4.5).
- **scikit-learn**: `DecisionTreeClassifier`, `DecisionTreeRegressor`, `RandomForestClassifier`, `GradientBoostingClassifier`, kiểm định chéo và các chỉ số đánh giá.

## 6. Hướng dẫn học tập

1. Đọc tài liệu lý thuyết theo thứ tự các mục 1 đến 9 để nắm khái niệm, công thức và thuật toán.
2. Đọc phần "Tóm tắt" và làm "Câu hỏi kiểm tra nhanh" ở cuối mỗi mục; dùng ngân hàng câu hỏi trắc nghiệm để tự kiểm tra.
3. Mở Notebook bằng Google Colab và chọn Runtime → Run all, hoặc chạy lần lượt từ trên xuống. Các ô dùng `%%writefile` (`cay.py`, `id3_c45.py`, `rung_ngau_nhien.py`, `tang_cuong.py`, ...) cần được chạy trước các ô gọi chúng.
4. Thay đổi dữ liệu, độ sâu tối đa, số cây, tốc độ học và các siêu tham số khác để quan sát ảnh hưởng đến quá trình huấn luyện và độ chính xác.
5. Đối chiếu cài đặt tự viết (`cay.py`, `id3_c45.py`, `rung_ngau_nhien.py`, `tang_cuong.py`) với scikit-learn trong `so_sanh_sklearn.py`.
6. Làm các bài tập thực hành ở mục 9.4.

**Lưu ý:** Khi thực hành trên Google Colab, sinh viên nên chọn File → Save a copy in Drive để tạo bản Notebook riêng, thuận tiện cho việc chỉnh sửa và lưu trữ kết quả học tập. Notebook gốc trên GitHub được giữ nguyên.
