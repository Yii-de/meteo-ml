# Giải thích dự án `meteo-ml` (dành cho người mới)

Tài liệu này giải thích bằng lời thường các khái niệm khí tượng và Machine Learning dùng trong repo. Bạn không cần
biết trước về dự báo thời tiết; mỗi mục có ví dụ và chỉ ra module tương ứng. Thuật ngữ tiếng Anh được giữ nguyên
trong ngoặc vì code và tài liệu khác dùng đúng tên đó.

## 0. Dự án trả lời câu hỏi gì?

> **Ở Việt Nam, nguồn dự báo thời tiết nào đáng tin nhất, và trộn các nguồn lại thì tốt hơn được bao nhiêu?**

Với 4 thành phố (Hà Nội, Đà Nẵng, TP.HCM, Đà Lạt), mỗi ngày dự án dự báo cho 1 đến 5 ngày tới:

- **nhiệt độ trung bình ngày** (°C), dưới dạng một phân phối (giá trị giữa và khoảng tin cậy);
- **xác suất có mưa** (lượng mưa ngày > 1 mm).

Dự án có hai nhánh chạy song song:

| Nhánh | Ý tưởng | Module |
|---|---|---|
| ML trên ERA5 | tự học từ lịch sử thời tiết đã quan trắc (LightGBM, Ridge/Logistic) | `features`, `models`, `validation`, `pipeline` |
| Benchmark + bộ trộn | chấm điểm các mô hình dự báo có sẵn trên thế giới, rồi trộn chúng | `nwp_archive`, `foundation`, `blend` |

Nhánh thứ hai là hướng chính hiện nay (roadmap #39), vì một mô hình ML nhỏ học từ lịch sử một điểm khó thắng được
các mô hình vật lý toàn cầu chạy trên siêu máy tính. Trộn và hiệu chỉnh chúng cho từng địa phương thì làm được, và
có ích thật.

## 1. Vì sao không được chia train/test ngẫu nhiên?

Dữ liệu thời tiết là **chuỗi thời gian (time series)**: hôm nay phụ thuộc chặt vào hôm qua. Nếu xáo trộn rồi chia
ngẫu nhiên, mô hình sẽ được học từ ngày mai để đoán hôm nay. Kết quả trông rất tốt nhưng không dùng được ngoài đời.
Lỗi này gọi là **look-ahead bias** (nhìn trộm tương lai).

Vì vậy dự án dùng **walk-forward validation**: huấn luyện trên quá khứ, thử trên đoạn ngay sau đó, rồi trượt tới
và lặp lại. Giữa đoạn train và đoạn test có một **khoảng đệm (embargo) `gap >= horizon`** để nhãn của hai đoạn không
chồng lên nhau.

## 2. Lead time và "ngày phát hành"

Một dự báo cho **ngày mục tiêu D**, làm trước **N ngày** (lead N), được phát hành vào cuối ngày **D − N**. Nó chỉ
được dùng thông tin có tới lúc đó.

Ví dụ: dự báo cho thứ Sáu với lead 3 được phát hành tối thứ Ba. Nó không được biết nhiệt độ thực tế của thứ Tư.

Mọi feature và mọi nguồn dự báo đều có một **test "tamper"** (phá tương lai): sửa toàn bộ dữ liệu từ một ngày trở
về sau thành giá trị vô lý, chạy lại, rồi kiểm tra các dự báo phát hành trước ngày đó **không đổi**. Nếu đổi tức là
có rò rỉ tương lai. Xem `test_features_do_not_use_future_data` và `test_forecasts_do_not_use_data_after_the_issue_day`.

## 3. Design và Holdout: chỉ được "thi thật" một lần

| Giai đoạn | Dùng để |
|---|---|
| **Design** | mọi lựa chọn: feature, mô hình, ngưỡng, cửa sổ train, phương pháp trộn |
| **Holdout** | chấm **một lần duy nhất**, với cấu hình đã đóng băng, sau khi cả 5 người đồng ý |

Giống như ôn bằng đề cương (Design) rồi mới đi thi (Holdout): nếu xem đề thi rồi sửa bài làm, điểm thi không còn ý
nghĩa. Mỗi thử nghiệm ghi lại **đã thử bao nhiêu cấu hình**, kể cả cấu hình thất bại.

- Nhánh ERA5: Holdout bắt đầu từ `holdout_start = 2025-01-01` (#12).
- Nhánh bộ trộn: dự báo lưu trữ của nhiều mô hình chỉ có từ 2024, nên nhóm đang quyết định cho bộ trộn một Holdout
  riêng từ 2026-01-01, chỉ áp dụng **sau khi** Holdout ERA5 đã chạy xong (#29).

## 4. Persistence và Climatology: hai mốc tối thiểu

- **Persistence**: "ngày mai giống hôm nay". Đơn giản nhưng khó thắng ở lead 1 ngày với nhiệt độ.
- **Climatology**: "ngày này các năm trước thường thế nào" (đường mùa trơn, chỉ học từ dữ liệu trước ngày phát hành).
  Mô hình chỉ biết "mùa hè nóng, mùa đông lạnh" sẽ không thắng được Climatology.
- **Skill score > 0** nghĩa là thắng mốc đó. Mọi kết quả đều phải báo cáo so với **cả hai** mốc.

## 5. NWP, mô hình AI và foundation model

| Loại | Ví dụ | Cách hoạt động |
|---|---|---|
| **NWP vật lý** (Numerical Weather Prediction) | ECMWF IFS (châu Âu), GFS (Mỹ), ICON (Đức), JMA (Nhật), UKMO (Anh), GEM (Canada) | giải các phương trình vật lý của khí quyển trên lưới toàn cầu bằng siêu máy tính |
| **Mô hình AI thời tiết** | ECMWF AIFS, GraphCast | mạng nơ-ron học từ hàng chục năm dữ liệu tái phân tích; chạy nhanh hơn NWP rất nhiều |
| **Foundation model chuỗi thời gian** | Chronos-Bolt, TimesFM 2.5 | mô hình học trên hàng nghìn chuỗi số bất kỳ, dự báo "zero-shot" chỉ từ lịch sử của một điểm |

Dự án **không chạy** NWP hay mô hình AI. Nó đọc các dự báo đã được lưu lại theo từng lead từ Open-Meteo
(`meteo.nwp_archive`), nên không cần GPU. Chronos-Bolt và TimesFM 2.5 thì chạy ngay trên CPU (`meteo.foundation`).

Kết quả đến nay: các foundation model chỉ nhìn chuỗi lịch sử của một điểm nên kém các mô hình NWP ở hầu hết nơi
(thí nghiệm [#52](https://github.com/Yii-de/meteo-ml/issues/52)). Chúng chỉ có ích cho nhiệt độ ở TP.HCM, nơi nhiệt độ
ít biến động; TimesFM 2.5 nhỉnh hơn Chronos-Bolt một chút ở nhiệt độ, nhưng không hơn ở mưa.

## 6. "Sự thật" để chấm điểm: ERA5

**ERA5** là dữ liệu **tái phân tích (reanalysis)** của Copernicus/ECMWF: kết hợp mọi quan trắc có được với một mô
hình vật lý để dựng lại thời tiết quá khứ trên lưới đều (~9–25 km), không bị thiếu ngày. Dự án cố định nguồn
`era5_seamless` để chuỗi không bị đổi nguồn giữa chừng.

Giới hạn: ERA5 đã được làm mượt nên có thể lệch so với trạm đo tại một điểm. Issue #30 kiểm tra ERA5 với các trạm
NOAA GHCN (Nội Bài, Tân Sơn Hòa, Đà Nẵng).

## 7. `nwp_mean`: tham chiếu chính của bộ trộn

`nwp_mean` là **trung bình đều các mô hình NWP/AI** có dự báo hôm đó. Đây là thứ bất kỳ ai cũng có miễn phí (các app
thời tiết đều làm gần như vậy). Vì thế câu hỏi đúng cho bộ trộn không phải "có thắng Persistence không" (thắng rất dễ)
mà là **"có tốt hơn `nwp_mean` không"**.

So sánh chỉ công bằng khi **trên cùng các ngày**: một mô hình chỉ có 135 ngày dữ liệu có thể trông rất tốt chỉ vì
135 ngày đó dễ đoán. Vì vậy skill so với `nwp_mean` luôn được tính trên đúng các ngày mà nguồn đó có dự báo.

## 8. Bộ trộn (blend) hoạt động thế nào?

**Bước 1: sửa sai lệch (bias correction).** Mỗi mô hình lệch có hệ thống ở từng nơi. Ví dụ ở Hà Nội, GFS thường báo
nóng hơn ERA5 khoảng 1 °C. Chỉ trừ đi độ lệch trung bình gần đây đã cải thiện đáng kể. Ngành khí tượng gọi kỹ thuật
này là **MOS** (Model Output Statistics).

**Bước 2: trộn có trọng số, ra một phân phối (EMOS).** EMOS (Ensemble Model Output Statistics, Gneiting và cộng sự,
2005) dự báo nhiệt độ là một **phân phối chuẩn (Gaussian)**:

- **giá trị giữa** μ = tổ hợp tuyến tính của các mô hình, Persistence và Climatology. Mô hình nào hay đúng ở nơi đó thì
  được trọng số lớn hơn;
- **độ rộng** σ tăng khi các mô hình **bất đồng** với nhau: các mô hình càng cãi nhau thì càng không chắc chắn.

Tham số được học bằng cách làm nhỏ nhất **CRPS** (mục 9) trên **180 ngày gần nhất** (cửa sổ cuộn): độ lệch của mô
hình đổi theo mùa, nên dữ liệu gần đây đáng tin hơn. Cứ 30 ngày học lại một lần.

**Bước 3: hiệu chỉnh độ rộng.** Khi học trên chính các ngày train, EMOS thấy sai số của mình nhỏ hơn thực tế, nên
khoảng tin cậy quá hẹp (khoảng 80% chỉ chứa ~70% số ngày). Bộ trộn đo xem các dự báo **trước đó** của chính nó (chỉ
những ngày đã có quan trắc tại lúc phát hành) sai lớn hơn bao nhiêu lần so với σ, rồi giãn σ đúng chừng đó
(`spread_factor`). Sau bước này, khoảng 80% chứa 77–83% số ngày ở cả 4 thành phố và 5 lead.

**Mưa:** hồi quy logistic trên lượng mưa của các mô hình, **tỷ lệ mô hình báo mưa**, Persistence và tần suất mưa theo
mùa. Kết quả là một xác suất mưa.

## 9. Chấm điểm dự báo xác suất

- **CRPS** (Continuous Ranked Probability Score): sai số của **cả phân phối** so với giá trị thật, cùng đơn vị °C.
  Với một dự báo chỉ có một con số, CRPS đúng bằng sai số tuyệt đối (MAE). Một phân phối tốt vừa phải **đúng chỗ**
  vừa phải **hẹp vừa đủ**: rộng quá thì vô dụng, hẹp quá thì hay sai.
- **`crps_skill`** = 1 − CRPS / CRPS(`nwp_mean`). Bằng +0,30 nghĩa là sai số nhỏ hơn `nwp_mean` 30%.
- **`cover80`**: tỷ lệ ngày mà nhiệt độ thật nằm trong **khoảng 80%** của bộ trộn. Dự báo được hiệu chỉnh tốt
  (calibrated) thì `cover80` ≈ 0,80. Nhỏ hơn là quá tự tin, lớn hơn là quá dè dặt.

## 10. Chấm điểm dự báo mưa

- **Brier score**: trung bình bình phương của (xác suất dự báo − 0 hoặc 1). Càng nhỏ càng tốt. Báo 70% mà có mưa thì
  phạt (1 − 0,7)² = 0,09.
- **`bss`** (Brier skill score) = 1 − Brier / Brier(`nwp_mean`); **`bss_vs_clim`** là bản so với Climatology.
- **CSI** (Critical Success Index) = $\frac{TP}{TP + FP + FN}$: chuẩn ngành khí tượng khi mưa là sự kiện hiếm, vì bỏ
  qua những ngày nắng đoán đúng (TN) quá dễ.
- **Cost-Loss Economic Value**: dùng xác suất mưa của mô hình để quyết định (ví dụ có che hàng hay không) thì tiết
  kiệm được bao nhiêu so với chỉ nhìn khí hậu.

## 11. Đọc bảng xếp hạng (leaderboard)

`python -m meteo.blend --all` ghi `results/blend_leaderboard_design.csv`: một dòng cho mỗi (thành phố, lead, nguồn).

| Cột | Ý nghĩa |
|---|---|
| `rank` | hạng theo `crps_skill` trong cùng thành phố và lead (1 = tốt nhất) |
| `n` | số ngày được chấm; nguồn có `n` nhỏ thì kết luận yếu hơn |
| `crps_skill`, `bss` | skill so với `nwp_mean` trên cùng ngày (dương là tốt hơn) |
| `mae`, `rmse`, `bias` | sai số nhiệt độ (°C); `bias` > 0 là báo nóng hơn thực tế |
| `crps`, `cover80`, `brier`, `bss_vs_clim` | xem mục 9 và 10 |

Kết quả mới nhất nằm trong [README](https://github.com/Yii-de/meteo-ml/blob/main/README.vi.md) và PR #40.

## 12. Từ điển nhanh

| Thuật ngữ | Nghĩa |
|---|---|
| Lead time | dự báo làm trước bao nhiêu ngày |
| Look-ahead bias | vô tình dùng thông tin tương lai khi huấn luyện hoặc đánh giá |
| Walk-forward | train trên quá khứ, test trên đoạn kế tiếp, trượt dần theo thời gian |
| Reanalysis | dữ liệu quá khứ dựng lại từ quan trắc + mô hình vật lý (ERA5) |
| NWP | dự báo số trị bằng mô hình vật lý |
| Zero-shot | dùng mô hình có sẵn, không huấn luyện thêm trên dữ liệu của mình |
| MOS / EMOS | thống kê hậu xử lý đầu ra mô hình: sửa sai lệch / trộn thành phân phối |
| CRPS | sai số của cả phân phối dự báo |
| Calibration | xác suất và khoảng tin cậy nói đúng tần suất xảy ra thật |
| Holdout | dữ liệu để dành, chỉ chấm một lần ở cuối |
