# Giấy phép của code, dữ liệu và mô hình

**Code** của meteo-ml phát hành theo [giấy phép MIT](https://github.com/Yii-de/meteo-ml/blob/main/LICENSE). Mọi thứ
bên dưới được dự án sử dụng nhưng giữ giấy phép riêng của nó. Các dòng ghi *to verify* phải được đối chiếu với điều
khoản gốc trước khi hiển thị trên demo công khai hoặc phân phối lại.

## Thư viện Python

Kiểm tra bằng `pip-licenses` (phiên bản tại thời điểm viết bảng). CI liệt kê mọi gói đã cài và fail nếu có giấy phép
GPL / AGPL / LGPL (xem `.github/workflows/ci.yml`, job *Licences*).

| Gói | Giấy phép | Dùng để |
|---|---|---|
| pandas, numpy, scikit-learn, scipy | BSD-3-Clause (numpy kèm thêm phần 0BSD, MIT, Zlib, CC0) | xử lý dữ liệu, mô hình, metric |
| LightGBM | MIT | mô hình gradient boosting |
| requests | Apache-2.0 | tải dữ liệu Open-Meteo / NOAA |
| PyArrow | Apache-2.0 | cache Parquet |
| PyYAML | MIT | `config.yaml` |
| FastAPI | MIT | web API |
| Uvicorn | BSD-3-Clause | web server |
| threadpoolctl | BSD-3-Clause | một luồng BLAS cho bộ trộn trực tiếp |
| certifi, tqdm (phụ thuộc gián tiếp) | MPL-2.0 (tqdm: MPL-2.0 AND MIT) | chứng chỉ TLS, thanh tiến trình |
| pytest, pytest-cov, pytest-socket, ruff | MIT | chỉ dùng khi phát triển |
| diff-cover | Apache-2.0 | chỉ dùng khi phát triển |
| PyTorch, chronos-forecasting | Apache-2.0 (PyTorch kèm phần BSD và LLVM-exception) | extra tùy chọn `[foundation]` |
| timesfm | Apache-2.0 (metadata PyPI và `pyproject.toml` của repo, bản 3.0.2) | extra tùy chọn `[foundation]`: chạy TimesFM 2.5 |

**Tương thích với MIT:** tất cả đều là giấy phép dễ dãi (MIT, BSD, Apache-2.0) hoặc copyleft ở mức file (MPL-2.0, dùng
nguyên trạng như thư viện), nên một dự án MIT được dùng chúng và đóng gói chúng trong Docker image. Khi phân phối lại
thành phần Apache-2.0 phải giữ file `NOTICE` của chúng. Không có thư viện nào dùng GPL, AGPL hay LGPL.

## Tài nguyên front-end

| Tài nguyên | Giấy phép | Cách dùng |
|---|---|---|
| Plotly.js | MIT | các trang web app tải từ CDN của Plotly, không lưu trong repo |

## Dữ liệu

| Dữ liệu | Giấy phép / điều khoản | Ghi chú |
|---|---|---|
| Các API Open-Meteo (archive, forecast, previous runs) | Dữ liệu: **CC BY 4.0**; API miễn phí chỉ dùng **phi thương mại** | Mọi trang hiển thị dữ liệu phải ghi "Weather data by Open-Meteo.com" kèm link. Triển khai thương mại cần gói API trả phí của Open-Meteo. |
| ERA5 / ERA5-Land (qua Open-Meteo) | Giấy phép Copernicus Climate Change Service | Phải ghi nguồn Copernicus / ECMWF (*to verify* câu chữ chính xác) |
| Mô hình NWP qua Open-Meteo: ECMWF IFS và AIFS, NOAA GFS và GraphCast-GFS, DWD ICON, JMA GSM, UK Met Office, Canada GEM | Open-Meteo cung cấp theo CC BY 4.0; mỗi cơ quan khí tượng có điều khoản dữ liệu mở riêng | *to verify* theo từng nơi trước khi nêu tên đầu ra của một mô hình trên trang công khai |
| Dữ liệu trạm NOAA GHCN-Daily (#30) | Dữ liệu của Chính phủ Mỹ; một số trạm ngoài Mỹ chịu hạn chế WMO Resolution 40 | *to verify* trong readme GHCN-Daily trước khi phân phối lại file trạm |

Dữ liệu thô không bao giờ được commit (`data/` nằm trong `.gitignore`); chỉ công bố điểm số đã tính.

## Trọng số mô hình

| Mô hình | Giấy phép trọng số | Cách dùng |
|---|---|---|
| Chronos-Bolt (`amazon/chronos-bolt-small`) | Apache-2.0 (model card trên Hugging Face) | tải khi chạy để dự báo zero-shot (`meteo.foundation`) |
| TimesFM 2.5 (`google/timesfm-2.5-200m-pytorch`) | Apache-2.0 (model card trên Hugging Face, đọc ngày 2026-12-18; issue #38) | tải khi chạy để dự báo zero-shot (`meteo.foundation`); tiền huấn luyện trên GiftEvalPretrain, Wikimedia Pageviews, Google Trends và dữ liệu tổng hợp |
| GraphCast | trọng số theo CC BY-NC-SA 4.0 (*to verify*) | **không chạy ở đây**: dự án chỉ đọc dự báo GraphCast-GFS của NOAA qua Open-Meteo |
| ECMWF AIFS | dữ liệu mở của ECMWF (*to verify*) | **không chạy ở đây**: dự báo được đọc qua Open-Meteo |

Một nguồn dữ liệu hay mô hình mới phải thêm một dòng vào đây trong cùng pull request (xem skill `add-forecast-source`).
