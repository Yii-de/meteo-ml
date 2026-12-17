# meteo-ml

[English](README.md) · **Tiếng Việt**

[![CI](https://github.com/Yii-de/meteo-ml/actions/workflows/ci.yml/badge.svg?branch=main)](https://github.com/Yii-de/meteo-ml/actions/workflows/ci.yml)
[![Docs](https://github.com/Yii-de/meteo-ml/actions/workflows/docs.yml/badge.svg?branch=main)](https://yii-de.github.io/meteo-ml/)
[![CodeQL](https://github.com/Yii-de/meteo-ml/actions/workflows/codeql.yml/badge.svg?branch=main)](https://github.com/Yii-de/meteo-ml/actions/workflows/codeql.yml)
[![Python 3.11–3.13](https://img.shields.io/badge/python-3.11%E2%80%933.13-blue.svg)](pyproject.toml)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](LICENSE)
[![Code style: ruff](https://img.shields.io/badge/code%20style-ruff-261230.svg)](https://github.com/astral-sh/ruff)
[![Contributor Covenant](https://img.shields.io/badge/Contributor%20Covenant-2.1-4baaaa.svg)](CODE_OF_CONDUCT.vi.md)

**Ở Việt Nam, nguồn dự báo thời tiết nào đáng tin nhất, và trộn chúng lại thì có tốt hơn không?**

meteo-ml dự báo **nhiệt độ** trung bình ngày và **xác suất mưa** cho Hà Nội, Đà Nẵng, TP.HCM và Đà Lạt, và đo một
cách trung thực mỗi dự báo tốt đến đâu:

- **Mô hình Machine Learning** học trên dữ liệu tái phân tích ERA5, với feature causal và walk-forward validation.
- **Một benchmark mở** (đang làm, [#39](https://github.com/Yii-de/meteo-ml/issues/39)): các mô hình NWP vật lý
  (ECMWF IFS, GFS, ICON, JMA, UK Met Office, GEM), mô hình AI thời tiết (ECMWF AIFS, GraphCast) và một foundation
  model chuỗi thời gian (Chronos-Bolt), cùng được chấm so với ERA5 trên cùng các ngày, lead 1–5 ngày.
- **Một bộ trộn xác suất** các nguồn đó (EMOS cửa sổ cuộn cho nhiệt độ, hồi quy logistic cho mưa). Nó được so với
  trung bình thô của các mô hình NWP, tức thứ mà ai cũng có miễn phí.

📖 **Tài liệu:** <https://yii-de.github.io/meteo-ml/> · 🇻🇳 [Giải thích cho người mới](docs/explanation/concepts.vi.md)

## Nguyên tắc

- **Không nhìn trộm tương lai (look-ahead).** Dự báo cho ngày `D` làm trước `N` ngày chỉ dùng dữ liệu có tới cuối
  ngày `D - N`. Mọi feature và nguồn dự báo đều có test phá tương lai và kiểm tra kết quả không đổi.
- **Holdout chỉ dùng một lần.** Mọi lựa chọn làm trên giai đoạn Design; Holdout được chấm một lần với cấu hình đã
  đóng băng, sau khi cả nhóm đồng ý.
- **Tham chiếu trung thực.** Mọi mô hình đều so với Persistence và Climatology; bộ trộn còn so với trung bình NWP thô.
  Kết quả âm và số cấu hình đã thử đều được ghi lại.

## Kết quả đến nay

Giai đoạn Design đến hết 2024, 4 thành phố, lead 1–5 ngày ([PR #40](https://github.com/Yii-de/meteo-ml/pull/40)):

| | Nhiệt độ (CRPS skill so với trung bình NWP thô) | Mưa (Brier skill so với trung bình NWP thô) |
|---|---|---|
| Bộ trộn | **+0,25 đến +0,63** | **+0,10 đến +0,57** |
| ECMWF IFS, mô hình NWP đơn lẻ tốt nhất tính trung bình (chỉ năm 2024) | −0,06 đến +0,36 | −0,71 đến +0,02 |
| Chronos-Bolt (zero-shot) | −1,07 đến +0,35 | −0,67 đến +0,31 |

Bộ trộn đứng đầu cả 20 ô thành phố × lead, và khoảng 80% của nó chứa 77–83% số ngày (đã hiệu chỉnh tốt). Kết quả
còn sơ bộ: dự báo lưu trữ theo lead chỉ có từ 2021–2025, nên giai đoạn Design có nhiều mô hình còn ngắn cho tới khi
có quyết định ở [#29](https://github.com/Yii-de/meteo-ml/issues/29).

## Bắt đầu nhanh

```bash
git clone https://github.com/Yii-de/meteo-ml.git && cd meteo-ml
python -m venv .venv && source .venv/bin/activate     # Windows PowerShell: .venv\Scripts\Activate.ps1
pip install -e ".[dev]"

pytest                                                 # test offline (không gọi mạng)
python -m meteo.pipeline --city hanoi --tf 1d --task rain
streamlit run app.py                                   # trang dự báo và dashboard tại http://localhost:8501
```

Lần chạy đầu tải dữ liệu từ các API miễn phí của **Open-Meteo** (không cần API key) và lưu cache trong `data/`
(không commit). Extra tùy chọn: `notebook` (EDA), `docs` (trang tài liệu: `mkdocs serve`).

## Cách hoạt động

| Bước | Module | Cách làm |
|---|---|---|
| Dữ liệu | `meteo.data` | ERA5 từ Open-Meteo (cố định `era5_seamless`), theo ngày và giờ, cache Parquet, QC causal |
| Feature | `meteo.features` | lag, thống kê cửa sổ trượt về quá khứ, xu hướng áp suất, chênh lệch điểm sương, gió u/v, thời gian dạng chu kỳ |
| Nhãn | `meteo.labels` | `temp` (`T_{t+h}`) và `rain` (`precip_{t+h} > 1 mm`) cho mỗi horizon |
| Mô hình | `meteo.models` | Persistence, Climatology · Ridge / hồi quy logistic · LightGBM |
| Kiểm định | `meteo.validation` | walk-forward có khoảng đệm `gap >= horizon`; Design (`< 2025-01-01`) và Holdout |
| Đánh giá | `meteo.metrics`, `meteo.decision` | MAE, RMSE, skill score · Brier, PR-AUC, CSI · giá trị kinh tế cost-loss |
| Dự báo live | `meteo.forecast` | mô hình học lại trên mọi ngày ERA5 đã công bố cộng các ngày gần nhất từ Open-Meteo forecast API |

## Cấu trúc thư mục

```text
src/meteo/     data · features · labels · models · validation · metrics · decision · pipeline · forecast · analysis
app.py, pages/ trang dự báo và dashboard kiểm chứng mô hình (Streamlit)
notebooks/     EDA và phân tích lỗi
docs/          trang tài liệu (MkDocs): phương pháp, contract, giấy phép, Giải thích tiếng Việt
tests/         bộ test pytest (offline, dữ liệu giả)
config.yaml    thành phố, horizon, ngưỡng mưa, holdout, cửa sổ walk-forward
.github/       workflow CI, docs, CodeQL và release; mẫu issue và PR
```

## Đóng góp

Mọi đóng góp đều được chào đón: một nguồn dự báo mới, bản sửa lỗi, test, tài liệu hay thử nghiệm. Bắt đầu từ các issue
gắn nhãn [good first issue](https://github.com/Yii-de/meteo-ml/labels/good%20first%20issue) hoặc
[help wanted](https://github.com/Yii-de/meteo-ml/labels/help%20wanted), rồi đọc [CONTRIBUTING.vi.md](CONTRIBUTING.vi.md)
(quy trình, cổng CI, luật phương pháp, release). Vui lòng tuân theo [Quy tắc ứng xử](CODE_OF_CONDUCT.vi.md) và báo vấn
đề bảo mật một cách riêng tư ([SECURITY.vi.md](SECURITY.vi.md)). Các thay đổi được ghi trong [CHANGELOG.md](CHANGELOG.md).

## Trích dẫn

Nếu bạn dùng meteo-ml hoặc kết quả benchmark, hãy trích dẫn theo [CITATION.cff](CITATION.cff) (GitHub có nút
"Cite this repository").

## Giấy phép và ghi nguồn dữ liệu

Code được phát hành theo [giấy phép MIT](LICENSE). Dữ liệu thời tiết từ [Open-Meteo.com](https://open-meteo.com/)
(CC BY 4.0; API miễn phí chỉ dùng phi thương mại), gồm dữ liệu tái phân tích ERA5 của Copernicus Climate Change
Service. Giấy phép của mọi thư viện, nguồn dữ liệu và mô hình được liệt kê trong [docs/reference/licenses.vi.md](docs/reference/licenses.vi.md).
