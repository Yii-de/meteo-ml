# Thêm một nguồn dự báo vào benchmark

!!! note
    Các module benchmark (`meteo.nwp_archive`, `meteo.foundation`, `meteo.blend`) có trong
    [pull request #40](https://github.com/Yii-de/meteo-ml/pull/40). Trang này mô tả cách thêm nguồn sau khi PR đó được merge.

Mọi dự báo đều có thể lên bảng xếp hạng: một mô hình NWP hoặc AI có trên Open-Meteo, một mô hình bạn tự chạy, hay
một phương pháp thống kê. Nó chỉ cần tuân theo một contract.

## Contract của nguồn dự báo

Một `pandas.DataFrame` với:

- **index**: các ngày UTC tên `time`, mỗi dòng là một **ngày mục tiêu** `D`;
- **các cột** `temp_d{N}` (nhiệt độ 2 m trung bình ngày, °C) và `precip_d{N}` (lượng mưa ngày, mm) cho mọi lead `N`
  từ 1 đến 5, `NaN` khi không có dự báo;
- **causal**: dòng `D`, cột `*_d{N}` chỉ dùng thông tin có tới cuối ngày `D - N`;
- mỗi ngày hoặc đủ hoặc `NaN`, không bao giờ là trung bình hay tổng của một ngày thiếu giờ.

## Các bước

1. **Mô hình có trên Open-Meteo**: thêm một mục vào `NWP_MODELS` trong `meteo/nwp_archive.py` (key, id Open-Meteo,
   tên hiển thị, `physics` hoặc `ai`). **Mô hình bạn tự chạy**: thêm một predictor vào `FOUNDATION_MODELS` trong
   `meteo/foundation.py`; thư viện nặng đặt trong extra tùy chọn.
2. **Test offline**: một test tamper theo lead (đổi mọi quan trắc từ ngày `c` trở đi; các dự báo phát hành trước `c`
   không được đổi) và một giá trị căn chỉnh kiểm tra bằng tay. Mock API hoặc truyền predictor giả.
3. **Giấy phép**: thêm giấy phép của dữ liệu hoặc trọng số vào [Giấy phép](../reference/licenses.md).
4. **Chấm trên giai đoạn Design**:

    ```bash
    python -m meteo.nwp_archive --city hanoi --model <key>
    python -m meteo.blend --all            # ghi results/blend_leaderboard_design.csv
    ```

5. Mở pull request kèm các dòng bảng xếp hạng, độ phủ của nguồn (ngày đầu tiên, số ngày) và số cấu hình đã thử, theo
   [Đóng góp](contribute.md).

## Cách chấm điểm các nguồn

Với mỗi thành phố và lead, mỗi nguồn được chấm so với ERA5 trên những ngày nó có dự báo:

| Cột | Ý nghĩa |
|---|---|
| `crps_skill` | `1 - CRPS / CRPS(nwp_mean)` trên cùng ngày (nhiệt độ; CRPS bằng sai số tuyệt đối với dự báo một giá trị) |
| `bss` | `1 - Brier / Brier(nwp_mean)` trên cùng ngày (mưa) |
| `mae`, `rmse`, `bias` | sai số nhiệt độ, °C |
| `cover80` | tỷ lệ ngày nằm trong khoảng 80% của bộ trộn (khoảng 0,80 khi đã hiệu chỉnh) |
| `bss_vs_clim` | Brier skill so với Climatology |
| `n` | số ngày được chấm |
| `rank` | hạng theo `crps_skill` trong cùng thành phố và lead |
