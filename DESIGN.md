# Thiết kế

## Sơ đồ (theo hình thầy duyệt)

```
                    ┌────────────────┐   liên kết (CK)
                    │ Web giới thiệu │ ─────────────────────────────┐
                    └────────────────┘                              ▼
 ┌───────┐  xác thực   Web DA1 → API+mô hình DA1 → CSDL DA1
 │       │ ─────────►  Web DA2 → API+mô hình DA2 → CSDL DA2
 │  SSO  │ ─────────►  Web DA3 → API+mô hình DA3 → CSDL DA3
 │       │ ─────────►  Web DA4 → API+mô hình DA4 → CSDL DA4
 └───────┘
```
Sơ đồ vẽ đẹp nằm ở trang chủ của `portal/`.

## Thay đổi so với bản trước

| Góp ý của thầy | Cách làm |
|---|---|
| SSO tách thành dịch vụ độc lập | `sso/` là một dịch vụ FastAPI riêng, DB riêng, triển khai riêng |
| Web giới thiệu không cần đăng nhập | `portal/` chỉ là trang dựng sẵn + bảng trạng thái, không DB, không tài khoản |
| SSO cấp/mở cổng API cho bên thứ ba | `client_credentials`: API key → token 10 phút, có `scope` và `aud` theo dự án, hạn mức mỗi ngày |
| API hiện còn mở, thực tế phải đóng | `sso.protect_api(...)` trong `sso_client.py`, bật bằng `SSO_PROTECT_API=1` |
| Có nút chuyển qua lại giữa web giới thiệu và 4 web | Portal → dự án (nút silent-SSO); dự án → SSO qua `/sso/login`; SSO có trang chủ liệt kê 4 ứng dụng |
| Thiết kế phù hợp hạ tầng miễn phí | 2 dịch vụ nhẹ, Neon cho DB của SSO, token ký RS256 nên dự án kiểm cục bộ, không gọi SSO mỗi request |
| Một module sập không kéo cả hệ thống | Bảng bên dưới |

## Luồng đăng nhập (Authorization Code + PKCE)

1. Người dùng mở dự án, chưa có phiên → `/sso/login` của dự án chuyển sang `SSO/sso/authorize`.
2. SSO chưa có phiên thì hiện trang đăng nhập/đăng ký, có rồi thì cấp mã dùng một lần (60 giây) và chuyển lại dự án.
3. Dự án đổi mã lấy token RS256 (kèm `client_secret` và `code_verifier`), kiểm chữ ký bằng JWKS, rồi cấp phiên sẵn có của dự án (hook mode) hoặc cookie token (token mode).
4. Token hết hạn (30 phút) → xin lại âm thầm (`prompt=none`). SSO hết phiên thì trả `login_required` và dự án coi là đã đăng xuất, không ép đăng nhập ở trang công khai.

## Cổng API cho bên thứ ba

`POST /sso/token` với `grant_type=client_credentials`: kiểm secret (lưu dạng sha256), kiểm quyền của key với `scope` (`da1:predict`, `da2:predict`, `da3:forecast`, `da4:recommend`), trừ hạn mức bằng một câu UPDATE nguyên tử (hết thì 429), cấp token `aud` = dự án. Dự án kiểm chữ ký, `aud`, `scope`. Hạn mức theo ngày là chỗ gắn tính phí: đổi `API_DAILY_TOKENS` theo gói, hoặc đếm theo `api_usage`.

## Chịu lỗi: một khối sập thì sao

| Khối sập | Còn hoạt động | Mất | Cơ chế |
|---|---|---|---|
| SSO | Web giới thiệu; 4 dự án; người dùng đang đăng nhập; gọi API bằng token đã cấp tới khi hết hạn; đăng nhập bằng tài khoản riêng của dự án | Đăng nhập/đăng ký bằng SSO, cấp token mới, tạo key | JWKS nhớ tới 7 ngày (stale-if-error); phiên dự án độc lập; lỗi SSO trả thông báo rõ ràng, không treo |
| Web giới thiệu | SSO và 4 dự án (truy cập trực tiếp) | Trang giới thiệu | Không dự án nào phụ thuộc vào nó |
| Một dự án (web, API hoặc DB) | SSO, portal, 3 dự án còn lại | Chỉ dự án đó | Mỗi dự án có DB và triển khai riêng; portal đo trạng thái từng dịch vụ riêng, lỗi một cái chỉ hiện "không truy cập được" |
| DB của SSO | Web giới thiệu, 4 dự án, phiên đang có, token đã cấp | Đăng nhập/đăng ký mới, key | `/health` báo trạng thái DB; dự án không chạm DB của SSO |
| Dịch vụ ngủ (Render miễn phí) | Sau 30–60 giây khởi động | Lần mở đầu chậm | Portal gọi đánh thức và hiện "đang khởi động" |

Hạn chế thật: nếu SSO chết **và** token hết hạn, người dùng muốn đăng nhập bằng SSO phải chờ SSO hồi phục. Cả bốn dự án vẫn có tài khoản riêng làm đường dự phòng.

## Bảo mật

Mật khẩu băm scrypt; mã đăng nhập dùng một lần, gắn với `client_id` và `redirect_uri`; `redirect_uri` theo danh sách trắng; PKCE S256; kiểm `Origin` chống CSRF; giới hạn số lần đăng nhập sai; API secret chỉ hiện một lần và lưu dạng băm; khóa bí mật chỉ đặt trong biến môi trường của Render.
