# Phương pháp

## Mỗi dự báo trả lời câu hỏi gì

Vào cuối ngày `t` (thời điểm phát hành), dự báo một đại lượng của ngày `t + h`:

- `temp`: nhiệt độ 2 m trung bình ngày (hồi quy);
- `rain`: lượng mưa ngày có vượt `rain_threshold_mm` (1 mm) không, dưới dạng xác suất (phân loại).

"Sự thật" là dữ liệu tái phân tích ERA5 từ Open-Meteo, cố định nguồn `era5_seamless` để chuỗi không bị đổi nguồn.

## Không look-ahead

Feature tại thời điểm `t` chỉ dùng quan trắc tại `<= t`: lag, cửa sổ trượt về quá khứ, forward fill. Không bao giờ
dịch âm, cửa sổ đặt giữa, back-fill, nội suy hay thống kê trên toàn chuỗi. Mỗi nhóm feature có một test phá mọi dòng
sau `t`, dựng lại feature và kiểm tra các dòng `<= t` không đổi.

## Walk-forward validation

Một cửa sổ train mở rộng (hoặc trượt) theo sau là một fold test; mô hình được học lại ở mỗi fold. Khoảng đệm
`gap >= horizon` giữa train và test ngăn nhãn chồng lấn bị rò rỉ. Climatology, calibration và ngưỡng chỉ được fit bên
trong fold train (ngưỡng fit trên phần đuôi của nó).

## Design và Holdout

| Giai đoạn | Dùng để |
|---|---|
| Design (`< holdout_start`) | mọi lựa chọn: feature, mô hình, ngưỡng, cấu hình |
| Holdout (`>= holdout_start`) | chấm **một lần**, với cấu hình đã đóng băng, sau khi cả 5 người đồng ý |

Mỗi thử nghiệm ghi lại số cấu hình đã thử trên Design, kể cả kết quả âm.

## Các mốc mọi mô hình phải thắng

| Mốc | Dự báo | Vì sao |
|---|---|---|
| Persistence | giá trị quan trắc `h` ngày trước | thắng nó chứng tỏ mô hình học được động lực |
| Climatology | trung bình theo mùa của ngày đó trong năm | thắng nó chứng tỏ có kỹ năng ngoài yếu tố mùa |

Chỉ số: MAE, RMSE, bias và skill score `1 - MSE / MSE_mốc` cho nhiệt độ; Brier score, Brier skill, PR-AUC, CSI và
giá trị kinh tế cost-loss cho mưa.

## Nguồn dự báo và lead time

Dự báo cho ngày mục tiêu `D` ở lead `N` (1–5 ngày) được phát hành cuối ngày `D - N` và chỉ được dùng những gì đã biết
lúc đó. Dự báo NWP lưu trữ được đọc theo từng lead từ Previous Runs API của Open-Meteo (lần chạy `N` ngày trước);
foundation model zero-shot nhận context kết thúc ở `D - N`. Mỗi nguồn có một test tamper theo ngày phát hành.

| Nhóm | Nguồn | Ai chạy |
|---|---|---|
| NWP vật lý | ECMWF IFS, NOAA GFS, DWD ICON, JMA GSM, UK Met Office, Canada GEM | cơ quan khí tượng các nước, đọc qua Open-Meteo |
| Mô hình AI thời tiết | ECMWF AIFS, GraphCast (GFS) | ECMWF và NOAA, đọc qua Open-Meteo |
| Foundation model chuỗi thời gian | Chronos-Bolt | chạy tại đây trên CPU, zero-shot |

## Bộ trộn nhiều mô hình

Bộ trộn (`meteo.blend`) biến các nguồn thành một dự báo xác suất,
học lại mỗi 30 ngày trên cửa sổ cuộn 180 ngày:

- **Nhiệt độ: EMOS** (Gneiting và cộng sự, 2005). Một phân phối Gaussian có giá trị giữa là tổ hợp tuyến tính của
  các nguồn, Persistence và Climatology, và phương sai tăng khi các mô hình bất đồng. Tham số làm nhỏ nhất CRPS.
- **Hiệu chỉnh độ rộng.** Khi học trên chính các ngày train, EMOS đánh giá thấp sai số trên ngày mới: khoảng 80% chỉ
  chứa khoảng 70% số ngày. Trước mỗi lần học lại, độ rộng được giãn theo căn bậc hai trung bình bình phương sai số
  chuẩn hóa của các dự báo ngoài mẫu trước đó, chỉ dùng những ngày đã quan trắc tại ngày phát hành. Sau hiệu chỉnh,
  khoảng 80% chứa 77–83% số ngày.
- **Mưa: hồi quy logistic** trên lượng mưa các mô hình, tỷ lệ mô hình báo mưa, Persistence và tần suất mưa theo mùa.

Tham chiếu chính là `nwp_mean`, trung bình đều các mô hình NWP và AI. Skill so với nó được tính trên đúng các ngày
nguồn đang chấm có dự báo, và bảng xếp hạng xếp theo skill đó. Persistence và Climatology vẫn có trong mọi bảng.

| Chỉ số | Ý nghĩa |
|---|---|
| CRPS | sai số của cả phân phối dự báo, đơn vị °C (bằng sai số tuyệt đối với dự báo một giá trị) |
| `crps_skill` | `1 - CRPS / CRPS(nwp_mean)` trên cùng ngày |
| `cover80` | tỷ lệ ngày nằm trong khoảng 80%, khoảng 0,80 khi đã hiệu chỉnh tốt |
| Brier, `bss` | sai số xác suất mưa, và skill so với `nwp_mean` |

## Kiểm chứng ERA5 bằng trạm khí tượng GHCN-Daily

Vì ERA5 là dữ liệu tái phân tích dạng ô lưới (~9–25 km), `meteo.stations` kiểm tra độ lệch nhiệt độ
trung bình ngày của ERA5 so với quan trắc trạm NOAA GHCN-Daily (`TAVG`) trên giai đoạn Design
(`2016-01-01` đến `2024-12-31`):

| Thành phố | Trạm | Giai đoạn | n | MAE (°C) | RMSE (°C) | Bias (ERA5 − Trạm, °C) | Tương quan ($r$) | Mùa khô MAE / Bias | Mùa mưa MAE / Bias |
|---|---|---|---:|---:|---:|---:|---:|---|---|
| Hà Nội | Nội Bài (`VMM00048820`) | 2016-01-01–2024-12-31 | 3.274 | 1,167 | 1,380 | −0,831 | 0,977 | 1,153 / −0,702 | 1,181 / −0,958 |
| Đà Nẵng | Đà Nẵng (`VMM00048855`) | 2016-01-01–2024-12-31 | 3.275 | 0,919 | 1,095 | −0,643 | 0,964 | 0,885 / −0,582 | 0,989 / −0,767 |
| TP.HCM | Tân Sơn Hòa (`VM000048900`) | 2016-01-01–2024-12-31 | 3.274 | 1,163 | 1,332 | −1,126 | 0,871 | 0,976 / −0,933 | 1,296 / −1,263 |

ERA5 bám sát biến thiên ngày ($r = 0{,}87\text{--}0{,}98$) và có độ lệch mát hệ thống −0,64 đến −1,13 °C so
với trạm đô thị/sân bay (phù hợp đặc trưng trung bình ô lưới). Khi chấm lại dự báo nhiệt độ Hà Nội
`h = 1` trên cùng 1.084 ngày Design (`< 2025-01-01`) và xếp hạng theo `crps_skill` so với `nwp_mean`,
`blend` vẫn vượt `nwp_mean` (`crps_skill = +0,028`, CRPS 0,911 so với 0,937 °C) và cả hai baseline
(`persistence` −0,813 / 1,698 °C, `climatology` −1,460 / 2,304 °C), nhưng lùi từ hạng 1
(`crps_skill = +0,513` theo ERA5) xuống hạng 3 sau `graphcast` (hạng 1, `+0,155`) và `icon` (hạng 2,
`+0,052`) vì `blend` và `ecmwf_ifs` (hạng 7, −0,229) được hiệu chỉnh theo nền ERA5 mát hơn.

Xem [Thêm nguồn dự báo](../how-to/add-forecast-source.md) để đưa một mô hình lên bảng xếp hạng.
