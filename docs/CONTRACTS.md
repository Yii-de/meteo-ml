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

## 5. Nhánh gợi ý cho Chặng 2 (5 người)

1. Người 1: `feat/openmeteo-retry-and-holdout-report` (bổ sung tách Design/Holdout trong `pipeline.py`, xử lý retry/chunk dài Open-Meteo).
2. Người 2: `feat/weather-features-and-eda` (`notebooks/eda.ipynb`, bổ sung rolling/cross-city/interaction features trong `features.py`).
3. Người 3: `feat/lightgbm-and-calibration` (tối ưu `lightgbm`, thêm probability calibration cho `rain`).
4. Người 4: `feat/threshold-tuning-and-costloss` (tối ưu ngưỡng trên validation tail của train, hoàn thiện báo cáo Cost-Loss).
5. Người 5: `feat/dashboard-and-docs` (biểu đồ lỗi theo mùa, calibration curve, Design vs Holdout trong `app.py`, hoàn thiện `docs/GIAI-THICH.md`).
