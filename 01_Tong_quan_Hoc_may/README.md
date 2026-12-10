# 01. Tổng quan về Học máy

## 1. Giới thiệu
Tài liệu, bản minh họa tương tác và mã nguồn cho Bài 1 của giáo trình Học máy. Bài này xây dựng khung khái niệm chung; từ Bài 2 đến Bài 11, mỗi bài áp dụng khung đó cho một họ mô hình cụ thể.

## 2. Mục tiêu học tập

Sau khi học xong bài này, người học có thể:

Phân biệt lập trình truyền thống với học máy; phát biểu định nghĩa học máy qua ba yếu tố nhiệm vụ, kinh nghiệm và thước đo (T, E, P).
Mô tả dữ liệu bằng mẫu, đặc trưng và nhãn; biểu diễn dữ liệu bằng vector hàng và ma trận; thực hiện tiền xử lý cơ bản và chia dữ liệu mà không gây rò rỉ.
Phân loại một bài toán (hồi quy, phân loại, gom cụm, giảm chiều) và xác định họ mô hình tương ứng trong các Bài 2 đến Bài 11.
Giải thích khung ba thành phần (mô hình, hàm mất mát, thuật toán tối ưu) và vai trò của tốc độ học trong hạ gradient.
Chẩn đoán chưa khớp và quá khớp; chọn thang đo phù hợp và đánh giá mô hình trên dữ liệu chưa thấy.
Thực hiện một quy trình học máy hoàn chỉnh bằng Python và scikit-learn.
## 3. Nội dung

| Mục | Chủ đề | Ý chính |
| --- | --- | --- |
| 1 | Từ lập trình truyền thống đến học máy | Máy học luật từ dữ liệu; định nghĩa (T, E, P) của Mitchell; AI ⊃ học máy ⊃ học sâu; hai ví dụ xuyên suốt: dự đoán giá nhà và đậu hay rớt |
| 2 | Dữ liệu và cách biểu diễn | Mẫu, đặc trưng, nhãn; ma trận $\mathbf{X}$, vector $\mathbf{w}$, $\mathbf{y}$; chuẩn hóa, one-hot; chia huấn luyện/xác thực/kiểm tra; rò rỉ dữ liệu |
| 3 | Các dạng bài toán và phân loại mô hình | Có giám sát, không giám sát, bán/tự giám sát, tăng cường; tham số và phi tham số; tuyến tính và phi tuyến; bản đồ mô hình Bài 2–11 |
| 4 | Khung huấn luyện | Mô hình, hàm mất mát, thuật toán tối ưu; hạ gradient và tốc độ học; SGD, momentum, Adam; vòng lặp huấn luyện |
| 5 | Khái quát hóa, điều chỉnh, đánh giá | Chưa khớp và quá khớp; thiên lệch và phương sai; kiểm định chéo; điều chuẩn; MAE, RMSE, $R^2$, precision, recall, F1 |
| 6 | Quy trình học máy và thực hành Python | Quy trình 7 bước; mô hình cơ sở; thiên lệch dữ liệu, đạo đức, tái lập; thực hành với scikit-learn |


## 4. Học liệu

| Thư mục | Nội dung |
|---|---|
| `notebooks/` | Notebook thực hành: [Xem trên GitHub](notebooks/Bai1_Gioi_thieu_ve_Hoc_may.ipynb) · [Mở bằng Google Colab](https://colab.research.google.com/github/chuminhuneti/Machine-Learning/blob/main/01_Tong_quan_Hoc_may/notebooks/Bai1_Gioi_thieu_ve_Hoc_may.ipynb) · [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/chuminhuneti/Machine-Learning/blob/main/01_Tong_quan_Hoc_may/notebooks/Bai1_Gioi_thieu_ve_Hoc_may.ipynb) |
| `code/` | Mã nguồn Python: [Xem và tải mã nguồn](code/bai1_gioi_thieu_hoc_may.py) |
| `documents/` | Tài liệu học tập: [Đọc tài liệu PDF](documents/Bai1_Gioi_thieu_ve_Hoc_may.pdf) |
| `html/` | Bài giảng trực tuyến: [Xem minh họa Linear Regression – Từng bước](https://chuminhuneti.github.io/Machine-Learning/01_Tong_quan_Hoc_may/html/bai1_hoc_may_minh_hoa.html) |
| `slides/` | Bài giảng trình chiếu: [Xem slide PDF](slides/Bài 1. Giới thiệu về Học máy.pdf) |


## 5. Công cụ thực hành

Sinh viên có thể sử dụng các công cụ sau:

- Python.
- Jupyter Notebook hoặc Google Colab.
- NumPy, Pandas.
- Matplotlib.
- Scikit-learn.

## 6. Hướng dẫn học tập

1. Đọc tài liệu lý thuyết để nắm được mô hình, hàm mất mát và thuật toán tối ưu.
2. Xem các ví dụ minh họa và bài giảng trình chiếu.
3. Mở Notebook bằng Google Colab để chạy và thực hành.
4. Thay đổi dữ liệu, tham số và thuật toán để quan sát ảnh hưởng đến quá trình huấn luyện.
5. Sử dụng mã nguồn Python để tự xây dựng và thử nghiệm mô hình.

**Lưu ý:** Khi thực hành trên Google Colab, sinh viên nên chọn File → Save a copy in Drive để tạo bản Notebook riêng, thuận tiện cho việc chỉnh sửa và lưu trữ kết quả học tập. Notebook gốc trên GitHub được giữ nguyên.
