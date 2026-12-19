Giải thích hệ thống meteo-ml cho người mới bắt đầu

Tài liệu này giúp bạn hiểu toàn bộ kiến trúc, quy trình đánh giá và cách sử dụng Dashboard của dự án meteo-ml — hệ thống dự báo nhiệt độ trung bình (temp) và xác suất mưa (rain) cho 4 thành phố Việt Nam (Hà Nội, Đà Nẵng, TP. Hồ Chí Minh, Đà Lạt).

1. Bức tranh tổng thể

meteo-ml trả lời hai câu hỏi thực tế:

Ngày mai (hoặc 24 giờ tới) nhiệt độ là bao nhiêu và có mưa không?
Mô hình nào đáng tin cậy nhất — và nó có thật sự tốt hơn cách đoán đơn giản không?

Luồng xử lý dữ liệu đi qua 5 bước khép kín:

text
Dữ liệu ERA5 (meteo.data)
   └─▶ Tạo đặc trưng nhân quả (meteo.features)
          └─▶ Gán nhãn tương lai +h (meteo.labels)
                 └─▶ Đánh giá Walk-Forward có embargo (meteo.validation)
                        └─▶ Chấm điểm & Phân tích lỗi (meteo.metrics, meteo.analysis, meteo.decision)
                               └─▶ Dashboard trực quan (app.py)
2. Dữ liệu & Nguyên tắc nhân quả (No Look-Ahead)
Nguồn dữ liệu (src/meteo/data.py): Sử dụng dữ liệu tái phân tích ERA5 (era5_seamless) từ Open-Meteo cho 4 thành phố ở hai khung thời gian:
1d: dữ liệu theo ngày (horizon = 1, tức dự báo +1 ngày).
1h: dữ liệu theo giờ (horizon = 24, tức dự báo +24 giờ).
QC nhân quả: Chỉ nội suy tiến tối đa max_ffill bước (1 ngày hoặc 3 giờ) cho các biến liên tục (nhiệt độ, độ ẩm, áp suất, gió) và không bao giờ forward-fill lượng mưa.
Không rò rỉ tương lai (No Look-Ahead): Tại thời điểm 
𝑡
t, mọi feature (lag, trung bình trượt, xu hướng áp suất, điểm sương, thành phần gió 
𝑢
/
𝑣
u/v, chu kỳ thời gian 
sin
⁡
/
cos
⁡
sin/cos) chỉ được phép tính từ dữ liệu 
≤
𝑡
≤t. Bộ test tự động (tests/test_features.py) sẽ cố tình làm nhiễu dữ liệu tương lai để chứng minh feature ở hiện tại không hề thay đổi.
3. Các mô hình tham gia so sánh

Mỗi bài toán (temp và rain) đều chạy đầy đủ 4 mô hình trong src/meteo/models.py:

persistence (Baseline): Dự báo ngày mai giống hệt hôm nay (nhiệt độ bằng nhiệt độ hiện tại; mưa dựa trên trạng thái mưa hiện tại).
climatology (Baseline): Trung bình khí hậu theo ngày trong năm (cửa sổ 
±
15
±15 ngày) chỉ tính trên tập train.
linear (ML tuyến tính):
Với temp: Ridge regression (chuẩn hóa đặc trưng bằng StandardScaler).
Với rain: LogisticRegression cho xác suất mưa.
lightgbm (Gradient Boosted Trees): Mô hình cây quyết định LightGBM được tinh chỉnh siêu tham số nhẹ để tránh overfitting trên chuỗi thời gian khí tượng.
4. Đánh giá trung thực: Walk-Forward & Design vs Holdout

Không giống dữ liệu bảng thông thường, dữ liệu thời tiết có tính tự tương quan rất mạnh. Vì vậy meteo-ml áp dụng 2 lớp bảo vệ:

Walk-Forward Validation (src/meteo/validation.py):
Tập train mở rộng dần theo thời gian (tối thiểu train_min: 1095 ngày với 1d, 26280 giờ với 1h).
Giữa tập train và tập test (test_size: 90 ngày hoặc 2160 giờ) luôn có khoảng đệm gap >= horizon (embargo) để nhãn của ngày cuối tập train không gối lên ngày đầu tập test.
Design vs Holdout (config.yaml):
Design period (< 2025-01-01): Dùng để chọn đặc trưng, thử nghiệm mô hình và phân tích lỗi.
Holdout period (>= 2025-01-01): Bị khóa hoàn toàn khỏi quá trình chọn mô hình; chỉ được mở khi chạy đánh giá cuối cùng (--include-holdout hoặc bật checkbox Holdout trên Dashboard).
5. Các chỉ số & Biểu đồ chuyên sâu trên Dashboard (app.py)
5.1. Chỉ số đánh giá chính
Nhiệt độ (temp): MAE (°C), RMSE (°C), Bias (°C).
Mưa (rain):
Brier Score: Sai số bình phương trung bình của xác suất dự báo (càng gần 0 càng tốt).
PR-AUC & CSI (Critical Success Index): Đo khả năng phát hiện ngày mưa thực sự (hữu ích khi số ngày mưa ít hơn ngày nắng).
Skill Score (skill_vs_clim, skill_vs_pers): Mức cải thiện tương đối so với Climatology và Persistence. Giá trị 
>
0
>0 nghĩa là mô hình tốt hơn baseline.
5.2. Reliability Diagram & Phân rã Brier (cho bài toán Mưa)
Reliability Diagram (Calibration Curve): Chia xác suất dự báo thành 10 khoảng trên 
[
0
,
1
]
[0,1] (reliability_bins), so sánh xác suất mô hình nói với tần suất mưa thực tế xảy ra. Đường càng bám sát đường chéo 
𝑦
=
𝑥
y=x thì xác suất càng đáng tin cậy (ECE thấp).
Murphy Brier Decomposition: Phân rã Brier Score thành Reliability - Resolution + Uncertainty, giúp phân biệt lỗi do xác suất lệch chuẩn (Reliability) hay do mô hình chưa tách bạch được ngày mưa/ngày nắng (Resolution).
5.3. Cost-Loss Economic Value Curve
Trong thực tế, người dùng chịu chi phí phòng ngừa 
𝐶
C (ví dụ che chắn nông sản) và thiệt hại 
𝐿
L nếu mưa xảy ra mà không phòng ngừa.
Quyết định tối ưu theo Bayes là hành động khi xác suất mưa 
𝑝
≥
𝐶
/
𝐿
p≥C/L.
Richardson Economic Value (src/meteo/decision.py) đo giá trị kinh tế mà mô hình mang lại so với việc luôn dựa vào khí hậu (Climatology), trên dải tỷ lệ 
𝐶
/
𝐿
∈
(
0
,
1
)
C/L∈(0,1).
5.4. Phân tích lỗi theo Tháng & Mùa (src/meteo/analysis.py)
Khí hậu Việt Nam chia thành 3 vùng rõ rệt:
Miền Bắc (hanoi): Mùa mưa từ tháng 5–10.
Miền Trung (danang): Mùa mưa lệch pha thu-đông từ tháng 9–12.
Miền Nam & Tây Nguyên (hcmc, dalat): Mùa mưa từ tháng 5–11.
Biểu đồ theo tháng và mùa giúp phát hiện giai đoạn chuyển mùa hoặc cao điểm mưa bão mà mô hình hay sai nhất.
6. Cách chạy Dashboard & Kiểm tra chất lượng
bash
# 1. Cài đặt môi trường
python -m venv .venv
# Windows PowerShell: .venv\Scripts\Activate.ps1
pip install -e ".[dev]" streamlit matplotlib
# 2. Chạy Streamlit Dashboard
streamlit run app.py
# 3. Kiểm tra lint, format và unit test offline
ruff check .
ruff format --check .
pytest