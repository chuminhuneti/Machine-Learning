# **10. Clustering Models – Các mô hình gom cụm**

## 1. Giới thiệu

Khác với học có giám sát vốn dựa vào nhãn định sẵn để huấn luyện mô hình, **học không giám sát** (unsupervised learning) hướng tới việc khám phá cấu trúc ẩn bên trong dữ liệu chưa gán nhãn. Bài học này tập trung vào **gom cụm (clustering)** — kỹ thuật phân chia tập dữ liệu thành các nhóm (cụm) sao cho các điểm trong cùng một cụm có độ tương đồng cao và khác biệt rõ rệt với các cụm còn lại. Nội dung bao gồm từ các thuật toán kinh điển dựa trên tâm cụm (K-means), phân cấp (Hierarchical Clustering), mật độ (DBSCAN) đến mô hình xác suất hỗn hợp Gauss (GMM với thuật toán EM), kèm theo phương pháp phân tích cơ chế học và đánh giá chất lượng cụm khi không có nhãn thực tế.

## 2. Mục tiêu học tập

Sau khi học xong bài này, người học có thể:

- Phân biệt được bài toán học có giám sát (phân loại) và học không giám sát (gom cụm), cùng các khái niệm khoảng cách và độ tương đồng giữa các điểm dữ liệu.
- Trình bày được nguyên lý hoạt động, hàm mục tiêu và các bước cập nhật của thuật toán **K-means**, đồng thời biết cách chọn số cụm $k$ (Elbow, Silhouette) và khởi tạo tâm cụm (K-means++).
- Hiểu và triển khai được **gom cụm phân cấp (Hierarchical Clustering)** theo hướng tích tụ (Agglomerative), đọc hiểu biểu đồ cây (Dendrogram) và phân biệt các tiêu chí liên kết (Single, Complete, Average, Ward).
- Nắm vững nguyên lý **gom cụm dựa trên mật độ (DBSCAN)**, nhận diện điểm lõi, điểm biên, điểm nhiễu và ưu thế của DBSCAN khi xử lý cụm có hình dạng bất kỳ.
- Trình bày được mô hình **Hỗn hợp Gauss (GMM)** như một phương pháp gom cụm mềm (soft clustering) và cơ chế ước lượng tham số qua **thuật toán EM (Expectation-Maximization)**.
- So sánh được cơ chế học, giả định hình học của cụm và giới hạn của từng thuật toán để lựa chọn phương pháp phù hợp với đặc trưng dữ liệu.
- Sử dụng được các chỉ số đánh giá nội tại (Silhouette Score, Davies-Bouldin, Calinski-Harabasz) và kỹ thuật trực quan hóa để chọn siêu tham số khi không có nhãn.

## 3. Nội dung

| Mục | Chủ đề | Ý chính |
| --- | --- | --- |
| 1 | Từ học có giám sát đến gom cụm | Khác biệt giữa phân loại và gom cụm; khái niệm độ tương đồng và các độ đo khoảng cách (Euclidean, Manhattan, Cosine); bài toán phân nhóm dữ liệu không nhãn |
| 2 | K-means | Tối thiểu hóa tổng bình phương khoảng cách nội cụm (WCSS/Inertia); quy trình gán cụm và cập nhật tâm cụm; khởi tạo K-means++; hạn chế với cụm phi cầu và nhiễu |
| 3 | Gom cụm phân cấp | Chiến lược tích tụ (Agglomerative) và phân chia (Divisive); các phép đo liên kết (Single, Complete, Average, Ward); đọc và cắt biểu đồ cây Dendrogram |
| 4 | Gom cụm dựa trên mật độ: DBSCAN | Khái niệm bán kính lân cận $\varepsilon$ và số điểm tối thiểu `min_samples`; phân loại điểm lõi (core), điểm biên (border) và nhiễu (noise); phát hiện cụm hình dạng bất kỳ |
| 5 | Mô hình hỗn hợp Gauss và thuật toán EM | Phân biệt gom cụm cứng (hard) và gom cụm mềm (soft); biểu diễn dữ liệu bằng tổ hợp phân phối chuẩn nhiều chiều; hai bước E-step và M-step trong thuật toán EM |
| 6 | Phân tích cơ chế học của các mô hình gom cụm | Đối chiếu giả định hình dạng cụm (cầu, phân cấp, mật độ liên thông, elip xác suất); độ nhạy với nhiễu, chiều dữ liệu và độ phức tạp tính toán |
| 7 | Đánh giá, trực quan hóa và chọn siêu tham số khi không có nhãn | Phương pháp khuỷu tay (Elbow); chỉ số Silhouette, Davies-Bouldin, Calinski-Harabasz; kết hợp giảm chiều (PCA/t-SNE/UMAP) để trực quan hóa và kiểm chứng cụm |

## 4. Học liệu

| Thư mục | Nội dung |
|---|---|
| `notebooks/`| Notebook thực hành: [Xem trên GitHub](notebooks/Linear_Regression.ipynb) · [Mở bằng Google Colab](https://colab.research.google.com/github/chuminhuneti/Machine-Learning/blob/main/10_Clustering/notebooks/gom_cum_minh_hoa.ipynb) · [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/chuminhuneti/Machine-Learning/blob/main/10_Clustering/notebooks/gom_cum_minh_hoa.ipynb) |
| `code/` | Mã nguồn Python: [Xem và tải mã nguồn](code/gom_cum_minh_hoa.py) |
| `documents/` | Tài liệu học tập: [Đọc tài liệu PDF](documents/Gom_cum_du_lieu.pdf) |
| `html/` | Bài giảng trực tuyến: [Xem minh họa K-means, DBSCAN & GMM – Từng bước](https://chuminhuneti.github.io/Machine-Learning/10_Clustering/html/gom_cum_minh_hoa.html) |
| `slides/` | Bài giảng trình chiếu: [Xem slide PDF](slides/Gom_cum_du_lieu_Slides.pdf) |

## 5. Công cụ thực hành

Sinh viên có thể sử dụng các công cụ sau:

- **Môi trường lập trình:** Google Colab, Jupyter Notebook, Visual Studio Code (Python 3.10+).
- **Thư viện tính toán & học máy:** `NumPy`, `Pandas`, `SciPy` (`scipy.cluster.hierarchy`), `Scikit-learn` (`KMeans`, `AgglomerativeClustering`, `DBSCAN`, `GaussianMixture`, `silhouette_score`, `davies_bouldin_score`).
- **Thư viện trực quan hóa:** `Matplotlib`, `Seaborn`.

## 6. Hướng dẫn học tập

1. Đọc tài liệu lý thuyết để nắm rõ hàm mục tiêu, giả định phân phối và cơ chế hội tụ của từng thuật toán gom cụm.
2. Xem các ví dụ minh họa trực quan và bài giảng trình chiếu để so sánh cách phân chia ranh giới cụm trên cùng một bộ dữ liệu mẫu (dữ liệu dạng cầu, hình trăng khuyết, vòng tròn đồng tâm, dữ liệu có nhiễu).
3. Mở Notebook bằng Google Colab để chạy thử nghiệm K-means, gom cụm phân cấp, DBSCAN và GMM.
4. Thay đổi các siêu tham số như số cụm $k$, tiêu chí liên kết, cặp $(\varepsilon, \text{min\_samples})$ của DBSCAN hoặc loại ma trận hiệp phương sai trong GMM để quan sát sự thay đổi của các chỉ số đánh giá.
5. Sử dụng mã nguồn Python để tự cài đặt thuật toán K-means và EM cho GMM từ đầu, sau đó đối chiếu với thư viện `scikit-learn`.

**Lưu ý:** Khi thực hành trên Google Colab, sinh viên nên chọn **File → Save a copy in Drive** để tạo bản Notebook riêng, thuận tiện cho việc chỉnh sửa và lưu trữ kết quả học tập. Notebook gốc trên GitHub được giữ nguyên.
