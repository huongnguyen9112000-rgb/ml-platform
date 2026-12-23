# ML Platform: SSO độc lập + web giới thiệu riêng + 4 dự án

Theo góp ý của thầy: **SSO là một dịch vụ riêng**, **web giới thiệu không đăng nhập**, mỗi dự án (da1–da4) giữ web + API mô hình + CSDL của mình.

```
sso/            Dịch vụ SSO: đăng ký, đăng nhập, cấp token, API key cho bên thứ ba   (service 1)
portal/         Web giới thiệu: chỉ có liên kết, không đăng nhập, không DB            (service 2)
sso_client/     sso_client.py: 1 file gắn vào mỗi dự án
integrations/   Các file đã sửa của da1–da4 (chép đè vào repo của bạn, xem bước 4)
tests/          Kiểm thử (pytest + chạy thật da1, da2, da3)
DESIGN.md       Kiến trúc, cổng API, bảng chịu lỗi
```

## 1. Chạy thử trên máy (PowerShell, trong thư mục ml-platform)

```powershell
pip install -r sso/requirements.txt -r portal/requirements.txt
python scripts/gen_secrets.py        # xem khóa mẫu, đừng dán vào chat

# cửa sổ 1: SSO
cd sso
$env:SSO_SECRET_DA1="a"; $env:SSO_SECRET_DA2="b"; $env:SSO_SECRET_DA3="c"; $env:SSO_SECRET_DA4="d"
python -m uvicorn sso_app.main:app --port 8100

# cửa sổ 2: web giới thiệu
cd portal
$env:SSO_URL="http://localhost:8100"
python -m uvicorn portal_app.main:app --port 8200
```
Mở http://localhost:8200 (giới thiệu) và http://localhost:8100 (SSO). Không đặt `DATABASE_URL` thì SSO dùng SQLite trong `sso/data/`.

## 2. Triển khai SSO (Render + Neon, đều miễn phí)

1. Tạo CSDL PostgreSQL miễn phí ở **Neon** (neon.tech), chép chuỗi kết nối.
2. Đưa thư mục này lên một kho GitHub mới (ví dụ `ml-platform`). Không đưa file `.env`.
3. Render → New → Blueprint → chọn kho đó. `render.yaml` tạo 2 dịch vụ `ml-sso` và `ml-portal` (mỗi cái một thư mục gốc).
4. Điền biến môi trường cho **ml-sso**: `DATABASE_URL`, `PUBLIC_URL` (địa chỉ của chính nó), `PORTAL_URL`, và `SSO_SECRET_DA1..DA4` (chạy `scripts/gen_secrets.py` để lấy, mỗi khóa dùng thêm ở bước 4).
5. Điền cho **ml-portal**: `SSO_URL` = địa chỉ của ml-sso.
6. Nếu địa chỉ Render của dự án khác `sso/config/clients.json` thì sửa file đó (`app_url`, `redirect_uris`, `logout_uris`).

## 3. Thông tin cá nhân trên web giới thiệu

Sửa `portal/config/profile.json` (tên, trường, giới thiệu, kỹ năng, liên kết) và `portal/config/projects.json` rồi đẩy lên GitHub.

## 4. Gắn vào bốn dự án

Các file trong `integrations/` được tạo trên commit: da1 `177756a`, da2 `a651df4`, da3 `a9878a8`, da4 `892ec1d`.
**Nếu bạn đã sửa các file đó sau các commit này, chép đè sẽ mất thay đổi của bạn.** Hãy so sánh bằng `git diff` trước khi commit.

```powershell
# ví dụ da1 (repo iris). Làm tương tự cho các dự án còn lại theo thư mục tương ứng
Copy-Item ..\ml-platform\integrations\da1\* . -Recurse -Force
git diff            # kiểm tra
git add . ; git commit -m "Dang nhap chung qua SSO" ; git push
```

Biến môi trường trên Render cho **mỗi dự án** (`SSO_CLIENT_SECRET` phải trùng `SSO_SECRET_DAn` ở ml-sso):

| Biến | Giá trị |
|---|---|
| `SSO_URL` | địa chỉ ml-sso |
| `SSO_CLIENT_ID` | `da1` / `da2` / `da3` / `da4` |
| `SSO_CLIENT_SECRET` | khóa của dự án đó |
| `SSO_PROTECT_API` | `1` để đóng API mô hình (tùy chọn, xem dưới) |

Thứ tự khuyến nghị: triển khai SSO → triển khai từng dự án đã tích hợp → kiểm tra → đặt `SSO_PROTECT_API=1`.

## 5. Vì sao đăng ký ở SSO rồi mở dự án vẫn chưa đăng nhập, và cách giờ đã xử lý

Trình duyệt không chia sẻ cookie giữa các tên miền `*.onrender.com`, nên mỗi dự án phải hỏi SSO. Giờ nút **Mở ứng dụng** ở web giới thiệu và ở trang chủ SSO trỏ tới `/sso/login?silent=1`: nếu bạn đã đăng nhập ở SSO thì vào thẳng dự án; nếu chưa thì vẫn xem được bình thường, chỉ khi cần dùng mới bị yêu cầu đăng nhập. Tính năng này chỉ chạy khi dự án **đã triển khai bản tích hợp** (bước 4). Chưa tích hợp thì đặt `SSO_LINK=0` ở ml-portal để nút trỏ thẳng.

## 6. API cho bên thứ ba

Người dùng đăng nhập SSO → trang **API cho nhà phát triển** → tạo key (chọn quyền theo dự án, secret chỉ hiện một lần) → đổi lấy token 10 phút → gọi API của dự án:

```bash
curl -X POST $SSO_URL/sso/token -d grant_type=client_credentials -d client_id=ak_... -d client_secret=sk_... -d scope=da2:predict
curl https://oncocare-svm-app.onrender.com/kernels -H "Authorization: Bearer <access_token>"
```
Mỗi key có hạn mức 2000 lần cấp token mỗi ngày (`API_DAILY_TOKENS`), tối đa 5 key mỗi người, thu hồi được ngay.
Khi bật `SSO_PROTECT_API=1`, các đường dẫn mô hình chỉ nhận **phiên đăng nhập hợp lệ** hoặc **Bearer token có đúng quyền**. Lưu ý: da3 bật đóng API thì dashboard cần đăng nhập mới xem được dự báo.

## 7. Kiểm thử

```powershell
python -m pytest tests/test_e2e.py -q                      # 12 test: SSO, web giới thiệu, API key, hạn mức, chịu lỗi
python tests/check_integrations.py <thư mục chứa các repo>   # chạy thật da1, da2, da3
```

## 8. Phạm vi đã kiểm tra, nói thẳng

- Đã chạy thật trên máy: SSO, web giới thiệu, da1, da2, da3 (SQLite), luồng API key, cổng API, chịu lỗi khi SSO dừng.
- **da4 (MovieMatch) chưa chạy thật** vì cần PostgreSQL; mới kiểm biên dịch. Hãy thử đăng nhập ở da4 sau khi triển khai.
- **Chưa thử trên Render thật** (môi trường làm việc không truy cập được các trang onrender.com).
- da1 và da2 dùng SQLite: trên Render miễn phí, dữ liệu mất khi triển khai lại. Muốn bền thì chuyển sang PostgreSQL (da2 đã hỗ trợ qua `DATABASE_URL`).
- Gói Postgres miễn phí của Render hết hạn sau một thời gian; Neon/Supabase phù hợp hơn cho CSDL của SSO.


## 9. Platform overview APIs (bản nâng cấp)

- GET /api/system: tổng hợp trạng thái thực tế từ health endpoint của SSO và DA1–DA4; trả số dịch vụ online/waking/down/error và độ trễ probe trung bình của những dịch vụ có số đo.
- GET /api/models: danh mục metadata tập trung cho bốn mô hình (họ mô hình, phương pháp, API phục vụ, nơi lưu dữ liệu và nơi sở hữu phiên bản/metrics).
- GET /api/status vẫn được giữ nguyên để không phá vỡ frontend/consumer cũ.

**Lưu ý về số liệu:** latency ở /api/system là thời gian gọi health endpoint từ Portal, không phải benchmark tải hay latency dự đoán. Model catalog là metadata mô tả, chưa phải artifact registry có khả năng lưu file model, duyệt version hoặc rollback.

## 10. Phạm vi kỹ thuật và việc cần hoàn tất trước khi nghiệm thu

- integrations/ là snapshot các file tích hợp để chép vào bốn repository ứng dụng; không phải toàn bộ mã nguồn bốn ứng dụng. Thay đổi ở đây chưa tự động cập nhật các repo ứng dụng độc lập.
- DA3 trong snapshot hiện tại lưu lịch sử quan trắc trong buffer RAM; muốn dữ liệu bền qua restart cần triển khai adapter lưu trữ và migration trong repository Air Quality gốc, sau đó kiểm thử backfill/idempotency.
- DA1 đang dùng SQLite; DA2 hỗ trợ PostgreSQL nhưng phải cấu hình DATABASE_URL; cần xác minh cấu hình database bền vững trên từng dịch vụ đang chạy.
- DA4 cần kiểm thử end-to-end trên PostgreSQL thật hoặc môi trường test tương đương trước khi xác nhận SSO/API.
- GitHub Actions kiểm tra Portal API/UI và compile Portal/SSO. Nó không thay thế kiểm thử tích hợp thật với bốn dịch vụ triển khai riêng.

