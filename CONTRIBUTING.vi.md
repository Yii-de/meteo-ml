[English](CONTRIBUTING.md) · **Tiếng Việt**

# Đóng góp cho meteo-ml

Chào mừng bạn! Dự án được xây dựng bởi một nhóm 5 người theo kỷ luật chặt chẽ về kỹ thuật và phương pháp ML.
Khi có khác biệt, [bản tiếng Anh](CONTRIBUTING.md) là bản có hiệu lực.

## Phân công module

| Vai trò | File sở hữu |
|---|---|
| 1. Tech Lead: Dữ liệu & Pipeline | `src/meteo/data.py`, `src/meteo/pipeline.py`, `config.yaml`, `docs/CONTRACTS.md`, `tests/helpers.py`, `tests/test_data.py`, `tests/test_pipeline.py`, CI/CD |
| 2. Feature, EDA & Phân tích lỗi | `src/meteo/features.py`, `src/meteo/labels.py`, `src/meteo/analysis.py`, `notebooks/eda.ipynb`, `tests/test_features.py`, `tests/test_analysis.py` |
| 3. Mô hình & Baseline | `src/meteo/models.py`, `tests/test_models.py` |
| 4. Kiểm định, Metric & Quyết định | `src/meteo/validation.py`, `src/meteo/metrics.py`, `src/meteo/decision.py`, `tests/test_validation.py` |
| 5. Web app & Tài liệu | `src/meteo/api.py`, `src/meteo/dashboard.py`, `web/`, `README.md`, `docs/` (trừ `docs/CONTRACTS.md`) |

File dùng chung:

- `docs/CONTRACTS.md`: mọi thay đổi chữ ký hàm hoặc schema giữa các module cần cả 5 thành viên đồng ý; Tech Lead merge.
- `config.yaml`: ai cũng được thêm key cho module của mình trong PR của mình; Tech Lead review. Các key bị đóng băng trước lần chạy Holdout.
- `tests/helpers.py`: được mở rộng bộ sinh dữ liệu giả, nhưng không đổi output của các tham số đang có (test khác phụ thuộc vào đó).
- Tách đuôi của fold train (calibration, chọn ngưỡng) chỉ dùng một helper duy nhất trong `validation.py`; không tự viết cách tách khác.
- Lần chạy Holdout duy nhất (`python -m meteo.pipeline --all --include-holdout`) và tag release do Tech Lead thực hiện sau khi cả 5 người đồng ý.

Đọc [docs/CONTRACTS.md](docs/CONTRACTS.md) trước khi đổi chữ ký hàm hoặc schema DataFrame dùng giữa các module.

## Cài đặt môi trường

```bash
git clone <your-repo-url>
cd meteo-ml
python -m venv .venv && source .venv/bin/activate
pip install -e ".[dev,notebook]"
pytest
```

## Quy trình làm việc

1. Tạo nhánh có tên rõ nghĩa từ `main`: `feat/weather-features`, `feat/climatology-baseline`, `fix/openmeteo-tz`, `docs/guide`.
2. Thay đổi gọn, thêm test offline và kiểm tra ở máy:
   ```bash
   ruff check . && ruff format --check .
   pytest
   ```
3. Commit theo nguyên tắc **một commit, một mục đích**, tiêu đề ở thể mệnh lệnh (<= 72 ký tự), ví dụ `Add wind u/v features`.
4. Mở pull request vào `main` theo mẫu PR. Mọi PR cần CI xanh và một approval.
5. **Tech Lead là người review chính** của mọi PR (tự động qua `.github/CODEOWNERS`): kiểm tra contract giữa các module,
   luật look-ahead/Holdout và ảnh hưởng chéo, rồi merge. PR do Tech Lead mở được ít nhất một thành viên khác review
   (GitHub không cho tác giả tự approve PR của mình).

## Quy ước code

- Python >= 3.11, định dạng bằng `ruff format`, lint bằng `ruff check`.
- Code, comment, docstring và tên test viết bằng tiếng Anh; hướng dẫn cho người dùng trong `docs/` có thể bằng tiếng Việt.
- **Test không được truy cập mạng**: luôn dùng dữ liệu thời tiết giả (`tests/helpers.py`).
- Không bao giờ commit dữ liệu thô (`data/`), kết quả thử nghiệm (`results/`) hay secret.

## Các cổng CI (mọi pull request)

| Job | Fail khi |
|---|---|
| Lint | `ruff check .` hoặc `ruff format --check .` lỗi |
| Test (Python 3.11 / 3.12 / 3.13) | có test lỗi, có test gọi mạng (`pytest-socket`), hoặc coverage tổng thấp hơn `fail_under` trong `pyproject.toml` |
| Tests cover changed lines | dưới **90%** số dòng PR thêm hoặc sửa trong `src/` được test chạy qua (`diff-cover`) |
| Source changes come with tests | sửa `src/meteo/` mà không sửa gì trong `tests/` (Tech Lead có thể gắn nhãn `no-tests-needed` cho refactor thuần) |
| Repo hygiene | commit `data/`, `results/`, `*.parquet`, `.env`, file coverage hoặc file > 2 MB; tiêu đề commit > 72 ký tự; commit có trailer đồng tác giả AI |
| Licences | có thư viện dùng giấy phép GPL, AGPL hoặc LGPL (xem [docs/reference/licenses.vi.md](docs/reference/licenses.vi.md)) |
| Build docs | trang tài liệu MkDocs build lỗi ở chế độ `--strict` (ví dụ link hỏng) |

Cài pre-commit một lần (`pip install pre-commit && pre-commit install`) để ruff và các kiểm tra file cơ bản tự chạy
mỗi lần commit. Chạy lại các kiểm tra giống CI trước khi push:

```bash
ruff check . && ruff format --check .
pytest --cov --cov-report=xml
diff-cover coverage.xml --compare-branch=origin/main --fail-under=90
```

## Luật phương pháp (bắt buộc với thử nghiệm)

1. **Không look-ahead.** Feature tại thời điểm `t` chỉ dùng quan trắc tới `t`, được kiểm tra bởi `test_features_do_not_use_future_data`.
2. **Baseline không rò rỉ mùa.** Thống kê của `Climatology` chỉ được tính bên trong từng fold train.
3. **Chỉ chọn trên giai đoạn Design** (trước `holdout_start` trong `config.yaml`). Holdout được chấm **một lần** với cấu hình đã đóng băng.
4. **Luôn so với Persistence và Climatology** (Skill Score > 0 quan trọng hơn độ chính xác thô).
5. **Báo cả kết quả âm**: ghi lại đã thử bao nhiêu cấu hình trên giai đoạn Design.
6. **Nguồn dự báo phải causal theo lead.** Dự báo cho ngày `D` ở lead `N` chỉ dùng dữ liệu tới hết ngày `D - N`, được
   kiểm tra bằng test tamper theo ngày phát hành (các module benchmark).
7. **Bộ trộn phải thắng trung bình NWP thô.** Kết quả benchmark đưa skill so với `nwp_mean` (tính trên cùng ngày) lên
   đầu, và vẫn báo Persistence, Climatology.

## Release và đánh số phiên bản

Dự án theo [Semantic Versioning](https://semver.org/): `MAJOR.MINOR.PATCH`.

- **MAJOR**: thay đổi phá vỡ tương thích một contract trong `docs/CONTRACTS.md` (chữ ký hàm, schema DataFrame, key
  config) hoặc web API.
- **MINOR**: tính năng mới vẫn tương thích ngược (nguồn dự báo, metric, trang hoặc tùy chọn CLI mới).
- **PATCH**: sửa lỗi vẫn tương thích ngược.

Mọi pull request thay đổi hành vi đều thêm một dòng dưới `## [Unreleased]` trong `CHANGELOG.md`
(Added / Changed / Fixed / Removed), kèm số PR.

Cách release (Tech Lead, sau khi cả 5 người đồng ý; `v1.0.0` làm sau lần chạy Holdout duy nhất):

1. Trong một PR: đổi `## [Unreleased]` thành `## [X.Y.Z] - YYYY-MM-DD`, thêm một `## [Unreleased]` trống phía trên, và
   đặt `version = "X.Y.Z"` trong `pyproject.toml`.
2. Sau khi merge: `git tag vX.Y.Z origin/main && git push origin vX.Y.Z`.
3. Workflow `Release` kiểm tra tag khớp `pyproject.toml`, tạo GitHub Release từ đúng mục changelog đó, và đẩy image
   Docker lên `ghcr.io/yii-de/meteo-ml:X.Y.Z` (khi repo đã có `Dockerfile`).

## Cộng đồng

- Hãy tử tế và mang tính xây dựng: xem [Quy tắc ứng xử](CODE_OF_CONDUCT.vi.md).
- Báo vấn đề bảo mật một cách riêng tư: xem [SECURITY.vi.md](SECURITY.vi.md).
- Dùng các mẫu issue cho lỗi, đề xuất tính năng và thử nghiệm.
- Văn bản tiếng Việt trên GitHub (issue, PR, review) xưng "tôi" / gọi "bạn": cả nhóm bằng tuổi.
