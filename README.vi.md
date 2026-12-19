# meteo-ml

[English](README.md) · **Tiếng Việt**

[![CI](https://github.com/Yii-de/meteo-ml/actions/workflows/ci.yml/badge.svg?branch=main)](https://github.com/Yii-de/meteo-ml/actions/workflows/ci.yml)
[![Docs](https://github.com/Yii-de/meteo-ml/actions/workflows/docs.yml/badge.svg?branch=main)](https://yii-de.github.io/meteo-ml/vi/)
[![CodeQL](https://github.com/Yii-de/meteo-ml/actions/workflows/codeql.yml/badge.svg?branch=main)](https://github.com/Yii-de/meteo-ml/actions/workflows/codeql.yml)
[![Python 3.11–3.13](https://img.shields.io/badge/python-3.11%E2%80%933.13-blue.svg)](pyproject.toml)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](LICENSE)
[![Code style: ruff](https://img.shields.io/badge/code%20style-ruff-261230.svg)](https://github.com/astral-sh/ruff)
[![Contributor Covenant](https://img.shields.io/badge/Contributor%20Covenant-2.1-4baaaa.svg)](CODE_OF_CONDUCT.vi.md)

> **Ở Việt Nam, nguồn dự báo thời tiết nào đáng tin nhất, và trộn chúng lại thì có tốt hơn không?**

meteo-ml dự báo **nhiệt độ** trung bình ngày và **xác suất mưa** cho Hà Nội, Đà Nẵng, TP.HCM và Đà Lạt, trước 1 đến
5 ngày, và đo một cách trung thực mỗi dự báo tốt đến đâu. Dự án chấm các mô hình thời tiết vật lý, mô hình AI thời
tiết và mô hình Machine Learning trên cùng các ngày, rồi trộn chúng thành một dự báo xác suất đã được hiệu chỉnh.

📖 **Tài liệu:** <https://yii-de.github.io/meteo-ml/vi/> (Tiếng Việt và English)

## Mục lục

- [Tính năng](#tính-năng)
- [Kết quả đến nay](#kết-quả-đến-nay)
- [Cài đặt](#cài-đặt)
- [Sử dụng](#sử-dụng)
- [Cách hoạt động](#cách-hoạt-động)
- [Cấu trúc thư mục](#cấu-trúc-thư-mục)
- [Lộ trình](#lộ-trình)
- [Đóng góp](#đóng-góp)
- [Nhóm phát triển](#nhóm-phát-triển)
- [Lời cảm ơn](#lời-cảm-ơn)
- [Trích dẫn](#trích-dẫn)
- [Giấy phép](#giấy-phép)

## Tính năng

- **Benchmark dự báo mở**: các mô hình NWP vật lý (ECMWF IFS, GFS, ICON, JMA, UK Met Office, GEM), mô hình AI thời
  tiết (ECMWF AIFS, GraphCast) và các foundation model chuỗi thời gian chạy zero-shot (Chronos-Bolt, TimesFM 2.5),
  cùng được chấm so với ERA5 cho lead 1–5 ngày.
- **Bộ trộn xác suất**: EMOS cửa sổ cuộn cho nhiệt độ (một phân phối dự báo với khoảng 80% đã hiệu chỉnh) và hồi quy
  logistic cho mưa, được so với trung bình thô của các mô hình NWP, kèm phân rã Murphy của Brier score để kiểm tra
  xác suất mưa có đáng tin không.
- **Kiểm chứng "sự thật"**: ERA5 được so với các trạm khí tượng NOAA GHCN-Daily ở ba thành phố.
- **Nhánh Machine Learning** trên dữ liệu tái phân tích ERA5: feature causal, Ridge / hồi quy logistic và LightGBM.
- **Không look-ahead ngay từ thiết kế**: mọi feature và nguồn dự báo đều có test phá tương lai và kiểm tra kết quả
  không đổi.
- **Đánh giá trung thực**: walk-forward validation có khoảng đệm, Holdout chỉ chấm một lần, và mọi mô hình đều so với
  Persistence và Climatology.
- **Web app** (FastAPI + HTML/JS, tài liệu JSON API tại `/api/docs`): nơi duy nhất để xem kết quả, cho 4 thành phố.
  - **Dự báo**: lần chạy hôm nay của từng mô hình NWP / AI, trung bình thô của chúng, bộ trộn kèm khoảng 80% và dự báo
    Machine Learning trên ERA5 cho 5 ngày tới;
  - **Bảng xếp hạng**: kết quả giai đoạn Design của mọi nguồn theo thành phố và lead;
  - **Kiểm chứng mô hình**: kết quả walk-forward của các mô hình ERA5, kèm sai số theo mùa, độ tin cậy của xác suất
    mưa và giá trị kinh tế cost-loss.

## Kết quả đến nay

Giai đoạn Design đến hết 2024, 4 thành phố, lead 1–5 ngày ([PR #40](https://github.com/Yii-de/meteo-ml/pull/40)).
Skill được đo so với trung bình thô của các mô hình NWP trên cùng các ngày (dương là tốt hơn):

| Nguồn | Nhiệt độ (CRPS skill) | Mưa (Brier skill) |
|---|---|---|
| **Bộ trộn** | **+0,25 đến +0,63** | **+0,10 đến +0,57** |
| ECMWF IFS, mô hình NWP đơn lẻ tốt nhất tính trung bình (chỉ năm 2024) | −0,06 đến +0,36 | −0,71 đến +0,02 |
| Chronos-Bolt (zero-shot) | −1,07 đến +0,35 | −0,67 đến +0,31 |

Bộ trộn đứng đầu cả 20 ô thành phố × lead, và khoảng 80% của nó chứa 77–83% số ngày. Kết quả còn sơ bộ: dự báo lưu
trữ theo lead chỉ có từ 2021–2025, nên giai đoạn Design có nhiều mô hình còn ngắn; nó kéo dài tới hết 2025 sau lần
chạy Holdout ERA5 duy nhất (#12, theo quyết định ở [#29](https://github.com/Yii-de/meteo-ml/issues/29)).

TimesFM 2.5 (zero-shot, [#52](https://github.com/Yii-de/meteo-ml/issues/52)) có CRPS skill trung bình −0,38 và Brier
skill −0,28, gần với Chronos-Bolt (−0,40 / −0,25): nhỉnh hơn một chút ở nhiệt độ, không hơn ở mưa. Xác suất mưa của
bộ trộn đã đáng tin (reliability Murphy 0,003, so với 0,049 của trung bình NWP thô), và hiệu chỉnh isotonic hay Platt
không làm Brier thấp hơn ([#54](https://github.com/Yii-de/meteo-ml/issues/54)).

**Kiểm chứng ERA5 bằng trạm GHCN-Daily (Design `2016-01-01`–`2024-12-31`, `TAVG`):** Hà Nội Nội Bài (`VMM00048820`, n=3.274): MAE
1,17 °C, bias −0,83 °C, $r=0{,}98$; Đà Nẵng (`VMM00048855`, n=3.275): MAE 0,92 °C, bias −0,64 °C, $r=0{,}96$; TP.HCM Tân
Sơn Hòa (`VM000048900`, n=3.274): MAE 1,16 °C, bias −1,13 °C, $r=0{,}87$ (xem
[phương pháp](https://yii-de.github.io/meteo-ml/vi/explanation/methodology/)).

## Cài đặt

Yêu cầu: Python 3.11–3.13 và Git. Không cần API key; dữ liệu lấy từ các API miễn phí của Open-Meteo.

```bash
git clone https://github.com/Yii-de/meteo-ml.git
cd meteo-ml
python -m venv .venv && source .venv/bin/activate     # Windows PowerShell: .venv\Scripts\Activate.ps1
pip install -e ".[dev]"
pytest                                                 # test offline, không gọi mạng
```

| Extra | Cài thêm | Dùng cho |
|---|---|---|
| `dev` | pytest, ruff, diff-cover | test và lint |
| `notebook` | Jupyter, matplotlib | `notebooks/eda.ipynb` |
| `docs` | MkDocs Material, mkdocstrings, i18n | trang tài liệu: `mkdocs serve` |
| `foundation` | PyTorch, chronos-forecasting, timesfm | nguồn Chronos-Bolt và TimesFM 2.5 (CPU là đủ) |

## Sử dụng

```bash
# Nhánh Machine Learning trên ERA5 (chỉ giai đoạn Design)
python -m meteo.data --all                              # tải và cache ERA5 vào data/
python -m meteo.pipeline --city hanoi --tf 1d --task rain
python -m meteo.pipeline --all

# Ứng dụng
uvicorn meteo.api:app --reload                          # web app tại http://127.0.0.1:8000
docker build -t meteo-ml . && docker run -p 8000:8000 -v meteo-data:/app/data meteo-ml

# Benchmark và bộ trộn
python -m meteo.nwp_archive --all                       # dự báo NWP / AI lưu trữ theo lead
python -m meteo.blend --all --foundation                # bảng xếp hạng -> results/blend_leaderboard_design.csv
python -m meteo.stations --with-blend                   # so ERA5 với trạm GHCN-Daily, chấm lại bảng xếp hạng
```

Mọi tùy chọn có trong [tra cứu dòng lệnh](https://yii-de.github.io/meteo-ml/vi/reference/cli/). Các thiết lập ảnh
hưởng tới kết quả (thành phố, horizon, ngưỡng mưa, Holdout, cửa sổ walk-forward) nằm trong `config.yaml`.

## Cách hoạt động

| Bước | Module | Cách làm |
|---|---|---|
| Dữ liệu | `meteo.data` | ERA5 từ Open-Meteo (cố định `era5_seamless`), theo ngày và giờ, cache Parquet, QC causal |
| Feature | `meteo.features` | lag, thống kê cửa sổ trượt về quá khứ, xu hướng áp suất, chênh lệch điểm sương, gió u/v, thời gian dạng chu kỳ |
| Nhãn | `meteo.labels` | `temp` (`T_{t+h}`) và `rain` (`precip_{t+h} > 1 mm`) cho mỗi horizon |
| Mô hình | `meteo.models` | Persistence, Climatology · Ridge / hồi quy logistic · LightGBM |
| Kiểm định | `meteo.validation` | walk-forward có khoảng đệm `gap >= horizon`; Design (`< 2025-01-01`) và Holdout |
| Đánh giá | `meteo.metrics`, `meteo.decision` | MAE, RMSE, skill score · Brier, PR-AUC, CSI · giá trị kinh tế cost-loss |
| Dự báo live | `meteo.forecast` | mô hình học lại trên mọi ngày ERA5 đã công bố; ERA5 trễ ~5 ngày nên các ngày gần nhất lấy từ Open-Meteo forecast API, đã trừ độ lệch so với ERA5 (#23) |
| Benchmark và bộ trộn | `meteo.nwp_archive`, `meteo.foundation`, `meteo.blend` | dự báo lưu trữ theo lead, Chronos-Bolt và TimesFM 2.5 zero-shot, bộ trộn EMOS, trộn trực tiếp lần chạy hôm nay |
| Kiểm chứng "sự thật" | `meteo.stations` | so ERA5 với các trạm NOAA GHCN-Daily (Nội Bài, Đà Nẵng, Tân Sơn Hòa) |
| Web app | `meteo.api`, `meteo.dashboard`, `web/` | các endpoint FastAPI và ba trang kết quả |

Đọc [phương pháp](https://yii-de.github.io/meteo-ml/vi/explanation/methodology/) để biết luật đánh giá, và
[khái niệm cho người mới](docs/explanation/concepts.vi.md) để có phần giới thiệu bằng lời thường.

## Cấu trúc thư mục

```text
src/meteo/     data · features · labels · models · validation · metrics · decision · pipeline · forecast · analysis ·
               nwp_archive · foundation · blend · stations · api · dashboard
scripts/       script thí nghiệm và vẽ hình có thể chạy lại (hiệu chỉnh mưa, reliability diagram)
web/           giao diện web app (HTML/CSS/JS, Plotly.js) do meteo.api (FastAPI) phục vụ; Dockerfile để chạy
notebooks/     EDA và phân tích lỗi
docs/          trang tài liệu (MkDocs, tiếng Anh và tiếng Việt): hướng dẫn, giải thích, tra cứu
tests/         bộ test pytest (offline, dữ liệu giả)
config.yaml    thành phố, horizon, ngưỡng mưa, Holdout, cửa sổ walk-forward
.github/       workflow CI, docs, CodeQL và release; mẫu issue và PR
```

## Lộ trình

Kế hoạch được theo dõi ở [#39](https://github.com/Yii-de/meteo-ml/issues/39). Đã xong: quyết định Holdout của bộ trộn
(#29), kiểm chứng ERA5 bằng trạm (#30), foundation model thứ hai (#31), hiệu chỉnh xác suất mưa (#32), trang bảng
xếp hạng (#33) và workflow demo công khai (#34). Còn phải làm: lần chạy Holdout duy nhất (#12) và bản release `v1.0.0`
(#36). Các thay đổi được ghi trong [CHANGELOG.md](CHANGELOG.md).

## Đóng góp

Mọi đóng góp đều được chào đón: một nguồn dự báo mới, bản sửa lỗi, test, tài liệu hay thử nghiệm. Bắt đầu từ các issue
gắn nhãn [good first issue](https://github.com/Yii-de/meteo-ml/labels/good%20first%20issue) hoặc
[help wanted](https://github.com/Yii-de/meteo-ml/labels/help%20wanted), rồi đọc [CONTRIBUTING.vi.md](CONTRIBUTING.vi.md)
(quy trình, cổng CI, luật phương pháp, release). Vui lòng tuân theo [Quy tắc ứng xử](CODE_OF_CONDUCT.vi.md) và báo vấn
đề bảo mật một cách riêng tư ([SECURITY.vi.md](SECURITY.vi.md)).

## Nhóm phát triển

meteo-ml do một nhóm 5 sinh viên xây dựng: [@the-daonm](https://github.com/the-daonm),
[@Yii-de](https://github.com/Yii-de), [@trungdatrung](https://github.com/trungdatrung) và
[@hoangdai29](https://github.com/hoangdai29); mọi người đóng góp khác có trong
[trang contributors](https://github.com/Yii-de/meteo-ml/graphs/contributors).

## Lời cảm ơn

- [Open-Meteo](https://open-meteo.com/) vì các API thời tiết, tái phân tích và dự báo lưu trữ miễn phí.
- Copernicus Climate Change Service và ECMWF vì ERA5, cùng các cơ quan khí tượng và nhóm nghiên cứu đứng sau các mô
  hình NWP và AI (ECMWF, NOAA, DWD, JMA, UK Met Office, Environment and Climate Change Canada, Google DeepMind).
- Amazon Science vì Chronos-Bolt, Google Research vì TimesFM, và Gneiting và cộng sự (2005) vì EMOS.
- NOAA NCEI vì dữ liệu quan trắc trạm GHCN-Daily.

## Trích dẫn

Nếu bạn dùng meteo-ml hoặc kết quả benchmark, hãy trích dẫn theo [CITATION.cff](CITATION.cff) (GitHub có nút
"Cite this repository").

## Giấy phép

Code được phát hành theo [giấy phép MIT](LICENSE). Dữ liệu thời tiết từ [Open-Meteo.com](https://open-meteo.com/)
(CC BY 4.0; API miễn phí chỉ dùng phi thương mại), gồm dữ liệu tái phân tích ERA5 của Copernicus Climate Change
Service. Giấy phép của mọi thư viện, nguồn dữ liệu và mô hình được liệt kê trong
[docs/reference/licenses.vi.md](docs/reference/licenses.vi.md).
