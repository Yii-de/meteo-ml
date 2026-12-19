# Triển khai bản demo công khai

Web app chạy dưới dạng demo công khai trên [Hugging Face Spaces](https://huggingface.co/docs/hub/spaces-sdks-docker),
do workflow `Deploy demo` (`.github/workflows/deploy-demo.yml`) triển khai.

## Vì sao chọn Hugging Face Spaces

| Nơi host | Gói miễn phí | Mức phù hợp |
|---|---|---|
| **Hugging Face Spaces** (đã chọn) | Docker Space, 2 vCPU, 16 GB RAM, không cần thẻ | Chạy được `Dockerfile` sẵn có; container chạy bằng UID 1000, trùng với user không phải root của image (#28) |
| Render | 512 MB RAM, ngủ sau 15 phút không có truy cập | Bộ trộn trực tiếp fit một mô hình cho mỗi lead nên có thể thiếu bộ nhớ |
| Fly.io | Tài khoản cần thẻ tín dụng | Về kỹ thuật thì ổn, nhưng không phải thành viên nào cũng mở được tài khoản |

## Cách hoạt động

- **Hằng tuần (thứ Hai 02:00 UTC) và khi chạy tay**, workflow cập nhật cache
  (`python -m meteo.data --all --update`, `python -m meteo.nwp_archive --all --refresh`), chạy lại bảng xếp hạng
  bộ trộn giai đoạn Design (`python -m meteo.blend --all`, kết quả duy nhất web app đọc; phần kiểm tra mô hình ERA5
  chạy khi có yêu cầu), lưu `data/` và `results/` vào cache của GitHub Actions, rồi triển khai.
- **Mỗi lần push lên `main`**, workflow triển khai code mới cùng kết quả của lần chạy lại gần nhất, chỉ mất vài phút.
  Nếu một lần merge làm đổi điểm số, số mới sẽ hiện sau lần chạy lại hằng tuần tiếp theo, hoặc ngay khi chạy tay.
- `.github/scripts/stage_space.sh` dựng thư mục cho Space: bản build Docker của repo, chép thêm `data/` và `results/`
  vào image (thuộc user không phải root để app vẫn cập nhật được cache), và phần cài đặt Space nằm trong front matter
  của `README.md`. Chạy lệnh này ở máy bạn để xem chính xác những gì sẽ được tải lên:

  ```bash
  .github/scripts/stage_space.sh build/space
  ```

Workflow không bao giờ chấm Holdout: nó không truyền `--include-holdout`.

## Cài đặt một lần (người quản trị repo)

1. Tạo một Docker Space trên Hugging Face (ví dụ `<org>/meteo-ml`), chế độ **Public**.
2. Tạo access token Hugging Face có quyền **write** vào Space đó.
3. Trong repo GitHub, *Settings → Secrets and variables → Actions*: thêm secret `HF_TOKEN` và biến `HF_SPACE`
   (`<org>/meteo-ml`). Khi chưa đặt `HF_SPACE`, workflow sẽ bị bỏ qua.
4. Chạy *Actions → Deploy demo → Run workflow* một lần để có kết quả đầu tiên, rồi đặt link Space ở đầu `README.md`.

## Điều khoản dữ liệu

- Dữ liệu Open-Meteo theo **CC BY 4.0**, và API miễn phí chỉ dùng cho mục đích **phi thương mại**. Mọi trang của web
  app đều ghi nguồn kèm link, bạn hãy giữ nguyên. Triển khai thương mại cần gói trả phí của Open-Meteo.
- Bản demo hiển thị đầu ra mô hình của các cơ quan khí tượng qua Open-Meteo. Hãy kiểm tra điều khoản dữ liệu mở của
  từng nơi trong [bảng giấy phép](../reference/licenses.md) trước khi quảng bá demo rộng rãi.
- Bản demo không chứa cache và trọng số của foundation model (không chạy `--foundation`).
