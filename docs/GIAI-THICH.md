# Giải thích dự án `meteo-ml` (dành cho người mới)

Tài liệu này giải thích các khái niệm khí tượng và Machine Learning cốt lõi dùng trong repo (do Thành viên 5 tiếp tục mở rộng ở Chặng 2–4).

## 1. Vì sao không được dùng `train_test_split` ngẫu nhiên?
Dữ liệu thời tiết là **chuỗi thời gian (time series)**: ngày hôm nay phụ thuộc chặt vào ngày hôm qua. Nếu chia ngẫu nhiên, model sẽ nhìn thấy ngày mai để đoán hôm nay (**look-ahead bias**). Vì vậy dự án dùng **Walk-Forward Validation** với khoảng đệm (`gap >= horizon`) và giữ riêng tập **Holdout** (`>= 2025-01-01`).

## 2. Persistence và Climatology là gì?
- **Persistence**: "Ngày mai giống hôm nay". Dù đơn giản, trong dự báo 1 ngày tới nó rất khó bị đánh bại với nhiệt độ.
- **Climatology**: "Ngày này các năm trước thường thế nào". Nếu một model ML chỉ đạt độ chính xác cao nhờ biết mùa hè nóng và mùa đông lạnh, nó vẫn có thể **thua Climatology**.
- **Skill Score > 0**: Chỉ khi vượt qua được 2 mốc này thì model ML mới thực sự học được tín hiệu thời tiết hữu ích.

## 3. Các chỉ số đánh giá mưa (`rain`)
- **Brier Score**: Sai số bình phương trung bình của xác suất dự báo (càng nhỏ càng tốt).
- **CSI (Critical Success Index / Threat Score)**: $\frac{TP}{TP + FP + FN}$ — chuẩn ngành khí tượng khi mưa là sự kiện hiếm/lệch lớp (bỏ qua các ngày nắng đoán đúng tầm thường $TN$).
- **Cost-Loss Economic Value**: Đo xem dùng xác suất mưa của model có giúp tiết kiệm chi phí hơn việc nhìn lịch sử khí hậu hay không.
