# meteo-ml

Dự báo **nhiệt độ trung bình ngày** và **xác suất mưa** cho các thành phố Việt Nam, và đo một cách trung thực mỗi
dự báo tốt đến đâu.

- **Causal ngay từ thiết kế.** Dự báo cho ngày `D` làm trước `N` ngày chỉ dùng dữ liệu có tới cuối ngày `D - N`. Mọi
  feature và nguồn dự báo đều có test phá tương lai và kiểm tra kết quả không đổi.
- **Walk-forward validation** có khoảng đệm, và một giai đoạn Holdout chỉ được chấm đúng một lần.
- **Tham chiếu trung thực.** Mọi mô hình đều so với Persistence và Climatology; bộ trộn nhiều mô hình còn so với
  trung bình thô của các mô hình NWP công khai, thứ mà ai cũng có miễn phí.
- **Benchmark mở** (đang làm, roadmap [#39](https://github.com/Yii-de/meteo-ml/issues/39)): NWP vật lý (ECMWF IFS,
  GFS, ICON, ...), mô hình AI thời tiết (ECMWF AIFS, GraphCast) và foundation model chuỗi thời gian (Chronos-Bolt,
  TimesFM 2.5)
  được chấm trên cùng các ngày, rồi trộn thành một dự báo xác suất.

| Bạn muốn | Đọc |
|---|---|
| Cài đặt và chạy | [Bắt đầu](getting-started.md) |
| Hiểu cách đánh giá | [Phương pháp](explanation/methodology.md) |
| Đưa mô hình của bạn lên bảng xếp hạng | [Thêm nguồn dự báo](how-to/add-forecast-source.md) |
| Đóng góp code, tài liệu, thử nghiệm | [Đóng góp](how-to/contribute.md) |
| Giao diện giữa các module | [Contract các module](CONTRACTS.md) |
| Giấy phép code, dữ liệu, mô hình | [Giấy phép](reference/licenses.md) |
| Người mới bắt đầu | [Giải thích dự án](explanation/concepts.md) |

Code phát hành theo giấy phép MIT. Dữ liệu thời tiết từ [Open-Meteo.com](https://open-meteo.com/) (CC BY 4.0; API
miễn phí chỉ dùng phi thương mại), gồm dữ liệu tái phân tích ERA5 của Copernicus Climate Change Service.
