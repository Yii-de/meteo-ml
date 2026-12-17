# Data & Module Contracts (`meteo-ml`)

Tài liệu này khóa **hợp đồng giao diện** giữa 5 thành viên để mọi người code song song trên các nhánh khác nhau mà không làm gãy pipeline chung.

## 1. Weather DataFrame Contract (`meteo.data` -> `features`, `labels`)

Mọi hàm tải dữ liệu (`load_weather`, `fetch_weather`) trả về `pd.DataFrame` với:
- **Index**: `pd.DatetimeIndex`, tên `"time"`, múi giờ `UTC`, đã sắp xếp tăng dần, đã bỏ bar hiện tại chưa đóng (`drop_incomplete_periods`).
- **Columns** (`WEATHER_COLUMNS` trong `src/meteo/contracts.py`, tất cả kiểu `float`):
  - `temp`: nhiệt độ 2m (°C)
  - `humidity`: độ ẩm tương đối 2m (%)
  - `dew_point`: nhiệt độ điểm sương 2m (°C)
  - `pressure`: áp suất bề mặt (hPa)
  - `precip`: lượng mưa trong bar (mm)
  - `wind_speed`: tốc độ gió 10m (km/h)
  - `wind_dir`: hướng gió 10m (độ, 0–360)
  - `radiation`: bức xạ ngắn mặt trời

**Nguồn dữ liệu cố định:** `openmeteo_model: era5_seamless` trong `config.yaml` (ERA5-Land ~11km cho nhiệt độ/độ ẩm/điểm sương, ERA5 ~25km cho các biến còn lại).
Không dùng "best match" mặc định của Open-Meteo: từ 2017 nó chuyển sang ECMWF IFS nên chuỗi bị đứt nguồn (lượng mưa ngày lệch vài mm).
ERA5 trễ khoảng 5 ngày; các bar cuối chưa công bố bị cắt bỏ. Cache: `data/openmeteo_{city}_{tf}_{model}.parquet` (dữ liệu thô).

**Bảo đảm sau QC** (`load_weather(..., clean=True)`, mặc định, xem `quality_control`):
- Lưới thời gian đều (`1d` hoặc `1h`): bar bị thiếu được chèn thành dòng `NaN`, nên `shift(k)` luôn tương ứng đúng `k` bước thời gian.
- Giá trị ngoài ngưỡng vật lý (`PHYSICAL_BOUNDS`) được đặt thành `NaN`; `dew_point <= temp`; `wind_dir` nằm trong `[0, 360)`.
- Chỉ các biến trạng thái (`temp`, `humidity`, `dew_point`, `pressure`, `wind_*`) được forward-fill, tối đa `qc.max_ffill` bar. **Không bao giờ** lấp `precip` và `radiation`.
- Mọi bước QC đều **causal** (theo từng điểm hoặc chỉ nhìn quá khứ): không nội suy, không làm mượt hai phía.
- Có thể vẫn còn `NaN` (lỗ dài); `make_dataset` sẽ bỏ các dòng đó.

## 2. Feature & Label Contract (`meteo.features`, `meteo.labels`)

- `build_features(df: pd.DataFrame, *, cross_city=None, rain_threshold_mm=1.0, timeframe=None) -> pd.DataFrame`
  - **Bắt buộc causal**: tại thời điểm `t`, chỉ dùng dữ liệu $\le t$ (phải qua `test_features_do_not_use_future_data`).
  - Giữ nguyên `df.index`; các dòng warm-up đầu chuỗi được phép chứa `NaN` (hiện tại 15 bar với `1d`, 36 bar với `1h`).
  - Bắt buộc giữ `temp_lag0` và `precip_lag0` vì `PersistenceRegressor` / `PersistenceClassifier` đọc trực tiếp 2 cột này.
  - Không có cột nào toàn `NaN`, và `inf` luôn được chuyển thành `NaN`.
  - Cửa sổ rolling tự chọn theo timeframe suy ra từ khoảng cách index: `1d -> (3, 7, 14, 30)` bar,
    `1h -> (3, 6, 12, 24, 72)` bar. Truyền `timeframe=` để ép thủ công.
  - `cross_city={"danang": df_danang, ...}` (tùy chọn) thêm các cột `x_{city}_*` lấy từ **bar gần nhất `<= t`**
    của thành phố lân cận (`reindex(..., method="ffill")`). Mặc định tắt nên pipeline một thành phố giữ nguyên schema.
- `forward_temp(temp, horizon)` / `rain_label(precip, threshold_mm, horizon)` / `forward_precip_sum(precip, horizon)`
  - `horizon >= 1` (bắt buộc); `horizon <= 0` sẽ raise `ValueError` vì nhãn sẽ chứa chính bar đang quan sát.
- `make_dataset(features, weather, task, horizon, rain_threshold_mm) -> tuple[X, y, current_obs]`
  - Trả về `X` (không `NaN`), `y` (`float` cho `task="temp"`, `int {0, 1}` cho `task="rain"`), và `current_obs`.

## 3. Model Contract (`meteo.models`)

- `make_model(name: str, task: str, seed: int = 42, rain_threshold_mm: float = 1.0)`
  - Hỗ trợ `task in ("temp", "rain")` và `name in ("persistence", "climatology", "linear", "lightgbm")`.
  - Regression (`temp`): có `.fit(X, y)` và `.predict(X) -> np.ndarray`.
  - Classification (`rain`): có `.fit(X, y)` và `.predict_proba(X) -> np.ndarray` shape `(n, 2)` (cột 1 là xác suất mưa).
  - `ClimatologyBaseline` dùng `X.index` để tra theo `(dayofyear, hour)` và **chỉ học trên dữ liệu `fit()`**.

## 4. Validation & Metrics Contract (`meteo.validation`, `meteo.metrics`, `meteo.decision`)

- `run_walk_forward(...) -> WalkForwardResult`
  - `WalkForwardResult.predictions` có index thời gian và cột: `y_true`, `y_pred`, `fold` (thêm `proba` nếu `task == "rain"`).
  - Bắt buộc `gap >= horizon` để tránh nhãn chồng lấn rò rỉ giữa train và test.
- Mọi model đều được so sánh với `Climatology` và `Persistence` qua **Skill Score** (nhiệt độ) hoặc **Brier Skill Score / CSI / PR-AUC / Economic Value** (mưa).
  Với nhánh blend (§6), hai baseline này vẫn bắt buộc có trong bảng, nhưng **tham chiếu chính là `nwp_mean`**.

## 5. Forecast Source Contract (`meteo.nwp_archive`, `meteo.foundation`)

Mọi nguồn dự báo (NWP vật lý, mô hình AI, foundation model) trả về `pd.DataFrame` với:
- **Index**: `pd.DatetimeIndex` theo ngày, tên `"time"`, UTC, sắp xếp tăng dần; mỗi dòng là **ngày mục tiêu** `D`.
- **Columns**: `temp_d{N}` (nhiệt độ 2m trung bình ngày, °C) và `precip_d{N}` (tổng mưa ngày, mm) cho mọi `N` trong
  `LEAD_DAYS = (1, 2, 3, 4, 5)`; `NaN` khi nguồn không có dự báo.
- **Causal theo lead**: giá trị ở dòng `D`, cột `*_d{N}` chỉ dùng thông tin có tới **cuối ngày phát hành `D - N`**
  (NWP lưu trữ: lần chạy `N` ngày trước, `*_previous_dayN`; mô hình chạy tại chỗ: context kết thúc ở `D - N`).
  Mỗi nguồn mới phải có test "tamper" theo lead (xem skill `add-forecast-source`).
- Ngày thiếu giờ nào thì để `NaN` cả ngày (không có trung bình/tổng của ngày thiếu).
- Đăng ký: mô hình Open-Meteo trong `NWP_MODELS` (`kind` = `"physics"` | `"ai"`), mô hình chạy tại chỗ trong
  `FOUNDATION_MODELS` (thư viện nặng chỉ nằm trong extra tùy chọn, ví dụ `[foundation]`). Cache: `data/nwp_*.parquet`,
  `data/tsfm_*.parquet` (không commit).
- Giấy phép dữ liệu/trọng số của nguồn được ghi trong bảng giấy phép (#38) trước khi dùng trên demo công khai.

## 6. Blend & Benchmark Contract (`meteo.blend`)

- `source_table(weather, sources, horizon)`: một dòng mỗi ngày mục tiêu với `obs_temp`, `obs_precip` (ERA5),
  `persistence_*` (ERA5 của ngày `D - horizon`) và `{source}_temp`, `{source}_precip`.
- `walk_forward_blend(...)`: walk-forward theo ngày, `gap >= horizon`, refit mỗi `test_size` ngày, cửa sổ train cuộn
  `blend.window` ngày (mặc định trong `config.yaml`). Climatology (2 điều hòa năm) và mọi tham số EMOS/logistic chỉ
  fit trên ngày **trước** fold test. Kết quả có `blend_temp`, `blend_sigma` (phân phối Gaussian) và `blend_rain`.
- `nwp_mean` = trung bình đều các mô hình NWP/AI có dự báo hôm đó (không gồm foundation model): đây là dự báo người
  dùng đã có miễn phí, nên là **tham chiếu chính**.
- `score(...)`: `crps_skill` (nhiệt độ) và `bss` (mưa) so với `nwp_mean` **trên cùng các ngày**; kèm `mae`, `rmse`,
  `bias`, `crps`, `cover80` (tỷ lệ ngày nằm trong khoảng 80% của blend, mong muốn ≈ 0,80), `brier`, `bss_vs_clim`.
  Bảng luôn có `persistence` và `climatology` (§4) và số ngày `n` của từng nguồn.

### Giai đoạn của blend (quyết định trong #29)

| Giai đoạn | Khoảng thời gian | Dùng để |
|---|---|---|
| Design | ngày đầu có dự báo lưu trữ → `blend.holdout_start` (2026-01-01) | chọn nguồn, phương pháp trộn, `window` |
| Holdout của blend | `blend.holdout_start` → nay | chạy **một lần** với cấu hình đã đóng băng (`--include-holdout`) |

- Năm 2025 đang là Holdout của nhánh ERA5 (§4, #12). Blend chỉ được dùng 2025 làm Design **sau khi** lần chạy Holdout
  ERA5 đã xong và PR ghi lại nó đặt `holdout_released: true`. Trước đó `blend_design_end` tự dừng ở `holdout_start`.
- Không ai chạy blend trên 2025 trước mốc đó (kể cả notebook, script tạm).

## 7. Lộ trình và phân công

Việc hiện tại và người nhận nằm trong roadmap #39 (mỗi issue ghi file sở hữu và DoD). Thay đổi contract này cần
cả 5 thành viên đồng ý trong #29.
