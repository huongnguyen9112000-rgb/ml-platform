"""Sinh khóa bí mật cho 4 dự án. Chạy: python scripts/gen_secrets.py
Mỗi khóa đặt ở HAI nơi: dịch vụ SSO (SSO_SECRET_DAn) và dự án tương ứng (SSO_CLIENT_SECRET). Không đưa lên GitHub,
không dán vào chat hay chụp màn hình."""
import secrets

for i in range(1, 5):
    key = secrets.token_hex(32)
    print(f"da{i}")
    print(f"  Dịch vụ SSO trên Render : SSO_SECRET_DA{i} = {key}")
    print(f"  Dự án da{i} trên Render  : SSO_CLIENT_SECRET = {key}")
