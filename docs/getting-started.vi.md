# Bắt đầu

Cần Python 3.11 trở lên. Không cần API key: dữ liệu lấy từ các API miễn phí của Open-Meteo và lưu cache trong `data/`.

```bash
git clone https://github.com/Yii-de/meteo-ml.git
cd meteo-ml
python -m venv .venv && source .venv/bin/activate     # Windows PowerShell: .venv\Scripts\Activate.ps1
pip install -e ".[dev]"
pytest                                                 # test offline, không gọi mạng
```

## Chạy pipeline ERA5

```bash
python -m meteo.data --all                             # tải và cache ERA5 cho mọi thành phố trong config.yaml
python -m meteo.pipeline --city hanoi --tf 1d --task rain
python -m meteo.pipeline --all                         # mọi thành phố x timeframe x task
```

Mỗi lần chạy in bảng giai đoạn Design (mọi mô hình kèm skill so với Persistence và Climatology), và ghi dự báo cùng
file `*_meta.json` (cấu hình, các fold, commit git) vào `results/`. Giai đoạn Holdout bị cắt bỏ trừ khi có
`--include-holdout`, cờ chỉ dùng trong lần chạy Chặng 4 duy nhất.

## Chạy benchmark và bộ trộn

Có sau khi [pull request #40](https://github.com/Yii-de/meteo-ml/pull/40) được merge:

```bash
python -m meteo.nwp_archive --all                      # dự báo NWP / AI lưu trữ theo lead, cache trong data/
pip install -e ".[foundation]"                         # tùy chọn: PyTorch + Chronos-Bolt, CPU là đủ
python -m meteo.blend --city hanoi --horizon 1         # một thành phố, một lead
python -m meteo.blend --all --foundation               # bảng xếp hạng -> results/blend_leaderboard_design.csv
```

## Chạy ứng dụng

```bash
uvicorn meteo.api:app --reload                         # web app tại http://127.0.0.1:8000 (tài liệu API ở /api/docs)
streamlit run app.py                                   # bản Streamlit tại http://localhost:8501
docker build -t meteo-ml . && docker run -p 8000:8000 -v "$PWD/data:/app/data" meteo-ml
```

## Extra tùy chọn

| Extra | Cài thêm | Dùng cho |
|---|---|---|
| `dev` | pytest, ruff, diff-cover | test và lint |
| `notebook` | Jupyter, matplotlib | `notebooks/eda.ipynb` |
| `docs` | MkDocs Material, mkdocstrings | trang tài liệu này: `mkdocs serve` |

## Cấu hình

Mọi thứ ảnh hưởng tới kết quả nằm trong `config.yaml`: thành phố, timeframe, horizon, ngưỡng mưa, mốc Holdout và
cửa sổ walk-forward. Các key bị đóng băng trước lần chạy Holdout.
