[English](SECURITY.md) · **Tiếng Việt**

# Chính sách bảo mật

## Phiên bản được hỗ trợ

Chỉ bản release mới nhất và nhánh `main` được sửa lỗi bảo mật.

## Báo cáo lỗ hổng

Vui lòng **không mở issue công khai** cho vấn đề bảo mật.

Hãy báo riêng tư qua GitHub: **Security → Report a vulnerability** trên repo này (private vulnerability reporting).
Nếu chưa thấy nút đó, hãy liên hệ riêng các maintainer (`@the-daonm`, `@Yii-de`) qua nhóm chat của nhóm.

Báo cáo nên ghi rõ phần bị ảnh hưởng (module, endpoint hoặc workflow), cách tái hiện và tác động bạn dự đoán.
Chúng tôi cố gắng phản hồi trong vòng 3 ngày và thống nhất với bạn về bản sửa và thời điểm công bố.

## Phạm vi

- Package Python (`src/meteo/`), web API (`meteo.api`) và các workflow GitHub Actions.
- Dự án gọi các API công khai không cần key (Open-Meteo, NOAA). Không bao giờ commit API key, token hay dữ liệu cá nhân;
  bước kiểm tra hygiene trong CI sẽ chặn các file trông giống secret.
- Ngoài phạm vi: độ chính xác của dự báo thời tiết (hãy mở issue bình thường) và lỗi của dịch vụ bên thứ ba.
