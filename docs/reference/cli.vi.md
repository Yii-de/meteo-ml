# Dòng lệnh

Mọi lệnh chạy từ thư mục gốc của repo sau khi `pip install -e .`. Cấu hình lấy từ `config.yaml`; các tùy chọn bên
dưới chỉ chọn chạy cái gì.

## `python -m meteo.data`

Tải ERA5 từ Open-Meteo và cache dạng Parquet trong `data/`.

| Tùy chọn | Ý nghĩa |
|---|---|
| `--all` | mọi thành phố và timeframe trong `config.yaml` |
| `--city CITY [CITY ...]` | các thành phố cần tải |
| `--tf TF [TF ...]` | các timeframe cần tải (`1d`, `1h`) |
| `--refresh` | tải lại kể cả khi đã có file cache |
| `--update` | chỉ tải các ngày mới hơn cuối cache |

## `python -m meteo.pipeline`

Chạy walk-forward mọi mô hình trên giai đoạn Design; in bảng tổng hợp và ghi vào `results/`.

| Tùy chọn | Ý nghĩa |
|---|---|
| `--city CITY` | key thành phố trong `config.yaml` (mặc định: thành phố đầu tiên) |
| `--tf {1d,1h}` | timeframe |
| `--task {temp,rain}` | hồi quy nhiệt độ hoặc phân loại mưa |
| `--horizon H` | lead tính theo số bar (mặc định: `horizons` trong `config.yaml`) |
| `--models M [M ...]` | một phần các mô hình (`persistence`, `climatology`, `linear`, `lightgbm`) |
| `--refresh` | tải lại dữ liệu thời tiết |
| `--include-holdout` | **chỉ dùng ở Chặng 4**: chấm thêm Holdout, một lần, với cấu hình đã đóng băng |
| `--all` | mọi thành phố × timeframe × task với horizon mặc định |

## Lệnh của benchmark

### `python -m meteo.nwp_archive`

| Tùy chọn | Ý nghĩa |
|---|---|
| `--all` | mọi thành phố × mô hình |
| `--city CITY` | key thành phố (lặp lại được) |
| `--model KEY` | key mô hình trong `NWP_MODELS` (lặp lại được) |
| `--refresh` | tải lại kể cả khi đã có cache |

### `python -m meteo.blend`

| Tùy chọn | Ý nghĩa |
|---|---|
| `--city CITY`, `--horizon N` | một thành phố và lead (lặp lại được; mặc định `hanoi`, `1`) |
| `--all` | mọi thành phố và lead 1–5; ghi `results/blend_leaderboard_design.csv` và metadata `.json` |
| `--foundation` | trộn thêm mọi foundation model: Chronos-Bolt và TimesFM 2.5 (cần extra `[foundation]`) |
| `--foundation-model NAME` | chỉ trộn foundation model này, `chronos` hoặc `timesfm` (lặp lại được); tự bật `--foundation` |
| `--train-min DAYS`, `--window DAYS` | ghi đè `blend.train_min` và `blend.window` trong `config.yaml` |
| `--rain-calibration {isotonic,platt}`, `--rain-feature {wet5,season}` | hiệu chỉnh xác suất mưa trên phần đuôi của mỗi cửa sổ train, thêm feature mưa (lặp lại được); mặc định tắt (#54) |
| `--include-holdout` | **chỉ dùng cho lần chạy Holdout duy nhất** |

### `python -m meteo.stations`

So sánh nhiệt độ trung bình ngày của ERA5 với các trạm NOAA GHCN-Daily ở Hà Nội (Nội Bài), Đà Nẵng và TP.HCM
(Tân Sơn Hòa) trên giai đoạn Design, tính chung và theo mùa. File trạm được cache ở `data/ghcn_{station}.parquet`.

| Tùy chọn | Ý nghĩa |
|---|---|
| `--with-blend` | chấm lại bảng xếp hạng nhiệt độ `h = 1` với trạm làm giá trị thật và so sánh thứ hạng |
