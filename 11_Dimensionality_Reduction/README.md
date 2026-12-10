# **11. Dimensionality Reduction – Rút gọn số chiều**


## 1. Giới thiệu

Trong thực tế, dữ liệu thường có hàng chục đến hàng nghìn đặc trưng, dẫn đến hiện tượng "lời nguyền số chiều" (curse of dimensionality), làm tăng chi phí tính toán, gây nhiễu và dễ dẫn đến quá khớp (overfitting). Bài học này trình bày hai hướng tiếp cận cốt lõi để xử lý dữ liệu nhiều chiều: **trích xuất đặc trưng** (chiếu dữ liệu sang không gian mới ít chiều hơn thông qua PCA, LDA và các phương pháp phi tuyến) và **chọn đặc trưng** (giữ lại tập con các đặc trưng gốc quan trọng nhất). Qua đó, người học nắm được cách nén dữ liệu hiệu quả, trực quan hóa dữ liệu đa chiều và xây dựng quy trình tiền xử lý chuẩn xác, tránh rò rỉ dữ liệu.

## 2. Mục tiêu học tập

Sau khi học xong bài này, người học có thể:

- Giải thích được tác động của lời nguyền số chiều và phân biệt rõ hai hướng tiếp cận: giảm chiều (dimensionality reduction) và chọn đặc trưng (feature selection).
- Trình bày được cơ sở toán học (hiệp phương sai, trị riêng, vector riêng, SVD) và quy trình thực hiện thuật toán Phân tích thành phần chính (PCA).
- Lựa chọn được số thành phần chính phù hợp (dựa trên tỷ lệ phương sai giải thích, biểu đồ Scree), hiểu rõ tác động của chuẩn hóa dữ liệu và ứng dụng PCA trong nén, khử nhiễu, phát hiện bất thường.
- Phân biệt được giảm chiều không giám sát (PCA) với giảm chiều có giám sát thông qua Phân tích biệt thức tuyến tính (LDA) và tiêu chuẩn Fisher.
- Nhận diện được hạn chế của phép chiếu tuyến tính và nguyên lý hoạt động của các phương pháp giảm chiều phi tuyến (Kernel PCA, t-SNE, UMAP, Autoencoder).
- Áp dụng được ba nhóm phương pháp chọn đặc trưng (Filter, Wrapper, Embedded) và thiết kế quy trình (`Pipeline`) đánh giá, trực quan hóa tránh rò rỉ dữ liệu.

## 3. Nội dung

| Mục | Chủ đề | Ý chính |
| --- | --- | --- |
| 1 | Từ dữ liệu nhiều chiều đến giảm chiều | Lời nguyền số chiều (curse of dimensionality); không gian thưa thớt; phân biệt trích xuất đặc trưng (feature extraction) và chọn đặc trưng (feature selection) |
| 2 | Phân tích thành phần chính (PCA) | Tìm hướng chiếu tối đa hóa phương sai; ma trận hiệp phương sai, trị riêng và vector riêng; liên hệ giữa PCA và phân rã giá trị kỳ dị (SVD) |
| 3 | PCA trong thực hành | Vai trò của chuẩn hóa dữ liệu trước PCA; chọn số thành phần $k$ qua phương sai tích lũy và biểu đồ khuỷu tay; ứng dụng nén ảnh, khử nhiễu và phát hiện bất thường |
| 4 | Giảm chiều có giám sát: phân tích biệt thức tuyến tính (LDA) | Tối đa hóa tỷ số phân tán giữa các lớp và trong nội bộ lớp (tiêu chuẩn Fisher); giới hạn số chiều tối đa $C - 1$; so sánh trực quan PCA và LDA |
| 5 | Giảm chiều phi tuyến và các phương pháp khác | Giả thuyết đa tạp (manifold hypothesis); Kernel PCA; trực quan hóa cục bộ với t-SNE và UMAP; giới thiệu Autoencoder cho giảm chiều phi tuyến |
| 6 | Chọn đặc trưng | Phương pháp lọc (Filter: phương sai, tương quan, Mutual Information, $\chi^2$); phương pháp bao bọc (Wrapper: RFE, chọn tiến/lùi); phương pháp nhúng (Embedded: Lasso $L_1$, độ quan trọng từ cây quyết định) |
| 7 | Phân tích, đánh giá, trực quan hóa và quy trình | Đánh giá chất lượng biểu diễn qua hiệu năng mô hình downstream và lỗi tái tạo; trực quan hóa không gian 2D/3D; tích hợp vào `Pipeline` với kiểm định chéo để chống rò rỉ dữ liệu |
| 8 | Tổng kết và mở rộng | Bảng so sánh tổng hợp các kỹ thuật giảm chiều và chọn đặc trưng; hướng dẫn lựa chọn phương pháp theo bài toán thực tế; mở rộng sang giảm chiều dữ liệu thưa và dữ liệu lớn |

## 4. Học liệu

| Thư mục | Nội dung |
|---|---|
| `notebooks/` | Notebook thực hành: [Xem trên GitHub](notebooks/Linear_Regression.ipynb) · [Mở bằng Google Colab](https://colab.research.google.com/github/chuminhuneti/Machine-Learning/blob/main/11_Dimensionality_Reduction/notebooks/dimred_demo_nhe_khong_ket_qua.ipynb) · [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/chuminhuneti/Machine-Learning/blob/main/11_Dimensionality_Reduction/notebooks/dimred_demo_nhe_khong_ket_qua.ipynb) |
| `code/` | Mã nguồn Python: [Xem và tải mã nguồn](code/giam_chieu_chon_dac_trung.py) |
| `documents/` | Tài liệu học tập: [Đọc tài liệu PDF](documents/Reduction.pdf) |
| `html/` | Bài giảng trực tuyến: [Xem minh họa PCA](https://chuminhuneti.github.io/Machine-Learning/11_Dimensionality_Reduction/html/pca_truc_quan.html) . [Xem minh họa giảm chiều phi tuyến](https://chuminhuneti.github.io/Machine-Learning/11_Dimensionality_Reduction/html/giam_chieu_phi_tuyen_tung_buoc.html) . [Xem minh họa NMF, ICA và chiếu ngẫu nhiên](https://chuminhuneti.github.io/Machine-Learning/11_Dimensionality_Reduction/html/nmf_ica_jl_tung_buoc.html)

|
| `slides/` | Bài giảng trình chiếu: [Xem slide PDF](slides/Giam_chieu_du_lieu_Slides.pdf) |

## 5. Công cụ thực hành

Sinh viên có thể sử dụng các công cụ sau:

- **Môi trường lập trình:** Google Colab, Jupyter Notebook, Visual Studio Code (Python 3.10+).
- **Thư viện tính toán & học máy:** `NumPy`, `Pandas`, `Scikit-learn` (`PCA`, `LinearDiscriminantAnalysis`, `KernelPCA`, `TSNE`, `SelectKBest`, `RFE`, `Pipeline`), `umap-learn`.
- **Thư viện trực quan hóa:** `Matplotlib`, `Seaborn`.

## 6. Hướng dẫn học tập

1. Đọc tài liệu lý thuyết để nắm vững cơ sở đại số tuyến tính của PCA, LDA, trực giác của các phương pháp phi tuyến và nguyên lý chọn đặc trưng.
2. Xem các ví dụ minh họa trực quan và bài giảng trình chiếu để hiểu sự khác biệt khi chiếu dữ liệu trên cùng một tập mẫu.
3. Mở Notebook bằng Google Colab để chạy thử nghiệm và quan sát biểu đồ phương sai tích lũy cũng như không gian chiếu 2D/3D.
4. Thay đổi số chiều giữ lại $k$, tham số chuẩn hóa dữ liệu, hoặc chuyển đổi giữa các phương pháp Filter/Wrapper/Embedded để đánh giá tác động lên độ chính xác của mô hình phân loại.
5. Sử dụng mã nguồn Python để tự cài đặt PCA bằng phân rã trị riêng/SVD từ đầu và đối chiếu kết quả với `scikit-learn`.

**Lưu ý:** Khi thực hành trên Google Colab, sinh viên nên chọn **File → Save a copy in Drive** để tạo bản Notebook riêng, thuận tiện cho việc chỉnh sửa và lưu trữ kết quả học tập. Notebook gốc trên GitHub được giữ nguyên.
