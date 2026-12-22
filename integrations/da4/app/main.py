import base64
import hmac
import json
import os
import re
import secrets
from pathlib import Path
from urllib.parse import urlencode

from fastapi import Depends, FastAPI, HTTPException, Query, Request
from fastapi.concurrency import run_in_threadpool
from fastapi.responses import HTMLResponse, JSONResponse, RedirectResponse
from fastapi.staticfiles import StaticFiles
from fastapi.templating import Jinja2Templates
from sqlalchemy import text
from sqlalchemy.orm import Session

from app import auth
from app.database import SessionLocal, engine, get_db
from app.sso_client import SSOClient
from app.display import (
    GENRES,
    backdrop_url,
    cast_list,
    genre_names,
    movie_details,
    parse_ids,
    poster_url,
    split_title,
)
from app.queries import (
    ACCOUNT_DDL,
    CREATE_OAUTH_USER,
    CREATE_SHARE,
    CREATE_USER,
    DELETE_FEEDBACK,
    DELETE_SHARE,
    DELETE_USER,
    DELETE_USER_FEEDBACK,
    FEEDBACK_BY_RANK,
    FEEDBACK_BY_SIMILARITY,
    FEEDBACK_PAIRS,
    FEEDBACK_TOTALS,
    FIND_OAUTH_USER,
    FIND_SHARE,
    FIND_USER,
    GET_SHARE_TOKEN,
    GET_USER,
    LIST_NAMES,
    LIST_SHARES,
    LIST_SQL,
    MY_FEEDBACK,
    SAVE_FEEDBACK,
    SET_DISPLAY_NAME,
    SET_PASSWORD,
    USER_COUNTS,
    GENRE_MOVIES,
    GET_MOVIE,
    GET_MOVIES_BY_IDS,
    GET_SIMILAR_MOVIES,
    POPULAR_MOVIES,
    RANDOM_MOVIE,
    RECOMMEND_FOR_PICKS,
    SEARCH_MOVIES,
    TOP_RATED_MOVIES,
    browse_queries,
)

BASE_DIR = Path(__file__).resolve().parent

app = FastAPI(
    title="MovieMatch",
    description="Hệ thống gợi ý phim MovieLens theo item-item collaborative filtering.",
    version="1.0.0",
)
app.mount("/static", StaticFiles(directory=BASE_DIR / "static"), name="static")
templates = Jinja2Templates(directory=BASE_DIR / "templates")
templates.env.filters["split_title"] = split_title
templates.env.filters["genre_names"] = genre_names
templates.env.filters["poster"] = poster_url
templates.env.filters["backdrop"] = backdrop_url
templates.env.globals["GENRES"] = GENRES
templates.env.globals["LIST_NAMES"] = LIST_NAMES


@app.on_event("startup")
def create_account_tables():
    try:
        with engine.begin() as conn:
            for statement in ACCOUNT_DDL:
                conn.execute(text(statement))
    except Exception as error:  # web van chay duoc, chi thieu tinh nang tai khoan
        print(f"Khong tao duoc bang tai khoan: {error}")


@app.middleware("http")
async def session_and_csrf(request: Request, call_next):
    request.state.user = auth.read_session(request.cookies.get(auth.COOKIE))
    if request.method in ("POST", "PUT", "DELETE"):
        origin = request.headers.get("origin")
        if origin and origin.split("://", 1)[-1] != request.headers.get("host", ""):
            return JSONResponse({"detail": "Yêu cầu không hợp lệ."}, status_code=403)
    return await call_next(request)


def start_session(response, request: Request, user_id: int, username: str):
    response.set_cookie(
        auth.COOKIE,
        auth.make_session(user_id, username),
        max_age=auth.SESSION_SECONDS,
        httponly=True,
        samesite="lax",
        secure=request.headers.get("x-forwarded-proto", request.url.scheme) == "https",
    )
    return response


def hub_login(request: Request, ident: dict, response):
    """Đăng nhập tập trung: ánh xạ tài khoản của hub sang một dòng trong bảng users (provider='hub'),
    rồi cấp đúng cookie phiên mm_session như đăng nhập thường. Phần còn lại của web không đổi."""
    params = {"provider": "hub", "provider_id": ident["sub"]}
    with SessionLocal() as db:
        row = db.execute(FIND_OAUTH_USER, params).mappings().first()
        if row:
            user_id, name = row["id"], row["display_name"] or row["username"]
        else:
            base, name, user_id = auth.username_base(ident["name"], "hub"), ident["name"] or "hub", None
            for attempt in range(5):
                username = base if attempt == 0 else f"{base[:20]}{secrets.randbelow(10**4):04d}"
                user_id = db.execute(CREATE_OAUTH_USER, {**params, "username": username,
                                                         "display_name": name}).scalar()
                db.commit()
                if user_id is not None:
                    break
                row = db.execute(FIND_OAUTH_USER, params).mappings().first()
                if row:
                    user_id = row["id"]
                    break
    return start_session(response, request, user_id, name)


sso = SSOClient(on_login=hub_login).install(app)
# Cổng API (tùy chọn): đặt SSO_PROTECT_API=1 để chỉ nhận người đã đăng nhập hoặc Bearer token từ SSO.
sso.protect_api(app, [r"^/api/movies/\d+/similar"], "da4:recommend",
                session_ok=lambda r: auth.read_session(r.cookies.get(auth.COOKIE)) is not None)
templates.env.globals["HUB_ENABLED"] = sso.enabled


def auth_page(request: Request, name: str, **context):
    context.setdefault("error", "")
    context.setdefault("username", "")
    context.setdefault("next", auth.safe_next(request.query_params.get("next", "")))
    context["providers"] = auth.enabled_providers()
    return templates.TemplateResponse(request=request, name=name, context=context)


PAGE_SIZE = 24
SORT_LABELS = {
    "popular": "Nhiều lượt đánh giá",
    "rating": "Điểm cao nhất",
    "newest": "Mới nhất",
    "oldest": "Cũ nhất",
    "title": "Tên A → Z",
}


def to_int(raw: str, low: int, high: int):
    raw = raw.strip()
    return int(raw) if raw.isdigit() and low <= int(raw) <= high else None


def to_rating(raw: str):
    try:
        value = float(raw)
    except ValueError:
        return None
    return value if 0 < value <= 5 else None


@app.get("/", response_class=HTMLResponse, include_in_schema=False)
def home(
    request: Request,
    q: str = Query(default="", max_length=100),
    genre: list[str] = Query(default=[]),
    sort: str = Query(default="", max_length=10),
    year_from: str = Query(default="", max_length=4),
    year_to: str = Query(default="", max_length=4),
    min_rating: str = Query(default="", max_length=4),
    page: int = Query(default=1, ge=1, le=500),
    browse: str = Query(default="", max_length=1),
    partial: str = Query(default="", max_length=1),
    db: Session = Depends(get_db),
):
    def fetch(query, **params):
        return db.execute(query, params).mappings().all()

    q = q.strip()
    genres = [g for g in dict.fromkeys(genre) if g in GENRES][:4]
    sort = sort if sort in SORT_LABELS else ""
    low, high = to_int(year_from, 1880, 2100), to_int(year_to, 1880, 2100)
    rating = to_rating(min_rating)
    filtering = bool(q or genres or sort or low or high or rating or browse)

    context = {
        "query": q, "genres": genres, "sort": sort, "sorts": SORT_LABELS,
        "year_from": low or "", "year_to": high or "", "min_rating": rating or "",
    }
    if filtering:
        page_query, count_query, params = browse_queries(q, genres, low, high, rating, sort)
        movies = db.execute(
            page_query, {**params, "limit": PAGE_SIZE, "offset": (page - 1) * PAGE_SIZE}
        ).mappings().all()
        if partial:
            return templates.TemplateResponse(
                request=request, name="_cards.html", context={"movies": movies}
            )
        total = db.execute(count_query, params).scalar() or 0
        args = [("q", q)] if q else []
        args += [("genre", g) for g in genres]
        args += [(k, v) for k, v in (
            ("sort", sort), ("year_from", low), ("year_to", high), ("min_rating", rating),
        ) if v]
        args.append(("browse", "1"))
        context.update(
            movies=movies,
            total=total,
            page=page,
            next_url=(
                "/?" + urlencode(args + [("page", page + 1)])
                if page * PAGE_SIZE < total else ""
            ),
            more_query=urlencode(args),
            heading=(
                f"Kết quả cho “{q}”" if q
                else "Phim " + ", ".join(GENRES[g].lower() for g in genres) if genres
                else "Tất cả phim"
            ),
        )
    else:
        top_rated = fetch(TOP_RATED_MOVIES, limit=18)
        context["featured"] = top_rated[:6]
        context["rows"] = [
            ("popular", "Được đánh giá nhiều nhất", fetch(POPULAR_MOVIES, limit=18)),
            ("top", "Điểm cao nhất", top_rated),
        ] + [
            (g, GENRES[g], fetch(GENRE_MOVIES, pattern=f"%{g}%", limit=18))
            for g in ("Animation", "Comedy", "Action", "Romance")
        ]
    return templates.TemplateResponse(
        request=request, name="index.html", context=context
    )


def movies_by_ids(db: Session, ids: list[int]):
    """Tra ve phim theo dung thu tu ids."""
    if not ids:
        return []
    rows = {
        row["movie_id"]: row
        for row in db.execute(GET_MOVIES_BY_IDS, {"ids": ids}).mappings().all()
    }
    return [rows[i] for i in ids if i in rows]


def movie_summary(row) -> dict:
    name, year = split_title(row["title"])
    return {
        "id": row["movie_id"], "name": name, "year": year,
        "poster": poster_url(row["movie_id"], "w92"),
    }


@app.get("/api/suggest", tags=["Movies"])
def suggest_api(
    q: str = Query(min_length=1, max_length=100),
    db: Session = Depends(get_db),
):
    rows = db.execute(
        SEARCH_MOVIES, {"pattern": f"%{q.strip()}%", "limit": 6}
    ).mappings().all()
    return [movie_summary(row) for row in rows]


@app.get("/api/movies/by-ids", tags=["Movies"])
def movies_by_ids_api(ids: str = Query(max_length=600), db: Session = Depends(get_db)):
    return [movie_summary(row) for row in movies_by_ids(db, parse_ids(ids))]


@app.get("/partial/cards", response_class=HTMLResponse, include_in_schema=False)
def cards_partial(request: Request, ids: str = Query(max_length=600), db: Session = Depends(get_db)):
    return templates.TemplateResponse(
        request=request,
        name="_cards.html",
        context={"movies": movies_by_ids(db, parse_ids(ids, 100))},
    )


LIST_PATHS = {"fav": "/favorites", "watched": "/watched", "later": "/watch-later"}
templates.env.globals["LIST_PATHS"] = LIST_PATHS


def list_page(request: Request, name: str):
    return templates.TemplateResponse(
        request=request, name="list.html", context={"list_name": name}
    )


@app.get("/favorites", response_class=HTMLResponse, include_in_schema=False)
def favorites_page(request: Request):
    return list_page(request, "fav")


@app.get("/watched", response_class=HTMLResponse, include_in_schema=False)
def watched_page(request: Request):
    return list_page(request, "watched")


@app.get("/watch-later", response_class=HTMLResponse, include_in_schema=False)
def watch_later_page(request: Request):
    return list_page(request, "later")


@app.get("/for-you", response_class=HTMLResponse, include_in_schema=False)
def for_you_page(
    request: Request,
    ids: str = Query(default="", max_length=300),
    seen: str = Query(default="", max_length=4000),
    db: Session = Depends(get_db),
):
    picked = movies_by_ids(db, parse_ids(ids, 15))
    results = []
    if picked:
        # Bo cac phim da xem (tai khoan: lay tu database; khach: gui kem qua ?seen=)
        seen_ids = parse_ids(seen, 400)
        if request.state.user:
            seen_ids += db.execute(
                LIST_SQL["watched"]["ids"], {"user_id": request.state.user["id"]}
            ).scalars().all()
        rows = db.execute(
            RECOMMEND_FOR_PICKS,
            {"ids": [m["movie_id"] for m in picked], "seen": seen_ids or [-1], "limit": 30},
        ).mappings().all()
        for row in rows:
            sources = [split_title(t)[0] for t in (row["sources"] or "").split("|")][:3]
            note = "Vì bạn thích " + ", ".join(sources)
            results.append((row, note))
    return templates.TemplateResponse(
        request=request,
        name="for_you.html",
        context={
            "picked": [movie_summary(m) for m in picked],
            "results": results,
            "asked": bool(ids.strip()),
        },
    )


@app.get("/random", include_in_schema=False)
def random_movie(db: Session = Depends(get_db)):
    movie_id = db.execute(RANDOM_MOVIE).scalar()
    url = f"/recommendations/{movie_id}" if movie_id is not None else "/"
    return RedirectResponse(url, status_code=303)


@app.get(
    "/recommendations/{movie_id}",
    response_class=HTMLResponse,
    include_in_schema=False,
)
def recommendation_page(request: Request, movie_id: int, db: Session = Depends(get_db)):
    movie = db.execute(GET_MOVIE, {"movie_id": movie_id}).mappings().first()
    if movie is None:
        raise HTTPException(status_code=404, detail="Không tìm thấy phim.")
    recommendations = db.execute(
        GET_SIMILAR_MOVIES, {"movie_id": movie_id, "limit": 20}
    ).mappings().all()
    return templates.TemplateResponse(
        request=request,
        name="recommendations.html",
        context={
            "movie": movie,
            "recommendations": recommendations,
            "details": movie_details(movie_id),
            "cast": cast_list(movie_details(movie_id)),
            "summary": movie_summary(movie),
        },
    )


@app.get("/api/movies", tags=["Movies"])
def search_movies_api(
    q: str = Query(min_length=1, max_length=100),
    limit: int = Query(default=10, ge=1, le=50),
    db: Session = Depends(get_db),
):
    rows = db.execute(
        SEARCH_MOVIES, {"pattern": f"%{q.strip()}%", "limit": limit}
    ).mappings().all()
    return [dict(row) for row in rows]


@app.get("/api/movies/{movie_id}/similar", tags=["Recommendations"])
def similar_movies_api(
    movie_id: int,
    limit: int = Query(default=20, ge=1, le=20),
    db: Session = Depends(get_db),
):
    movie = db.execute(GET_MOVIE, {"movie_id": movie_id}).mappings().first()
    if movie is None:
        raise HTTPException(status_code=404, detail="Không tìm thấy phim.")
    rows = db.execute(
        GET_SIMILAR_MOVIES, {"movie_id": movie_id, "limit": limit}
    ).mappings().all()
    return {"movie": dict(movie), "recommendations": [dict(row) for row in rows]}


@app.get("/register", response_class=HTMLResponse, include_in_schema=False)
def register_form(request: Request):
    if request.state.user:
        return RedirectResponse("/", status_code=303)
    return auth_page(request, "register.html")


@app.post("/register", response_class=HTMLResponse, include_in_schema=False)
async def register_submit(request: Request, db: Session = Depends(get_db)):
    form = auth.parse_form(await request.body())
    username = form.get("username", "").strip()
    password, confirm = form.get("password", ""), form.get("confirm", "")
    target = auth.safe_next(form.get("next", ""))
    error = auth.validate_registration(username, password, confirm)
    if not error:
        def create():
            user_id = db.execute(
                CREATE_USER,
                {"username": username, "password_hash": auth.hash_password(password)},
            ).scalar()
            db.commit()
            return user_id
        user_id = await run_in_threadpool(create)
        if user_id is None:
            error = "Tên đăng nhập này đã có người dùng."
        else:
            return start_session(RedirectResponse(target, status_code=303), request, user_id, username)
    return auth_page(request, "register.html", error=error, username=username, next=target)


@app.get("/login", response_class=HTMLResponse, include_in_schema=False)
def login_form(request: Request):
    if request.state.user:
        return RedirectResponse("/", status_code=303)
    return auth_page(request, "login.html")


@app.post("/login", response_class=HTMLResponse, include_in_schema=False)
async def login_submit(request: Request, db: Session = Depends(get_db)):
    form = auth.parse_form(await request.body())
    username, password = form.get("username", "").strip(), form.get("password", "")
    target = auth.safe_next(form.get("next", ""))
    client = request.headers.get("x-forwarded-for", request.client.host if request.client else "?")
    key = f"{client.split(',')[0].strip()}|{username.lower()}"
    if auth.too_many_attempts(key):
        error = "Sai quá nhiều lần. Hãy thử lại sau vài phút."
    else:
        def check():
            row = db.execute(FIND_USER, {"username": username}).mappings().first()
            if row and auth.verify_password(password, row["password_hash"]):
                return row
            if not row:  # tranh lo viec ten co ton tai hay khong qua thoi gian phan hoi
                auth.verify_password(password, "scrypt$AAAAAAAAAAAAAAAAAAAAAA==$AAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAA=")
            return None
        row = await run_in_threadpool(check)
        if row:
            auth.clear_failures(key)
            return start_session(
                RedirectResponse(target, status_code=303), request,
                row["id"], row["display_name"] or row["username"],
            )
        auth.record_failure(key)
        error = "Tên đăng nhập hoặc mật khẩu không đúng."
    return auth_page(request, "login.html", error=error, username=username, next=target)


OAUTH_COOKIE = "mm_oauth"


def public_base(request: Request) -> str:
    configured = os.getenv("PUBLIC_URL", "").rstrip("/")
    if configured:
        return configured
    proto = request.headers.get("x-forwarded-proto", request.url.scheme)
    return f"{proto}://{request.headers.get('host', request.url.netloc)}"


@app.get("/auth/{provider}", include_in_schema=False)
def oauth_start(provider: str, request: Request, next: str = ""):
    if provider not in dict(auth.enabled_providers()):
        raise HTTPException(status_code=404, detail="Chưa bật đăng nhập bằng dịch vụ này.")
    state = secrets.token_urlsafe(24)
    redirect_uri = f"{public_base(request)}/auth/{provider}/callback"
    response = RedirectResponse(auth.authorize_url(provider, redirect_uri, state), status_code=303)
    payload = base64.urlsafe_b64encode(
        json.dumps({"s": state, "n": auth.safe_next(next)}).encode()
    ).decode()
    response.set_cookie(
        OAUTH_COOKIE, payload, max_age=600, httponly=True, samesite="lax",
        secure=request.headers.get("x-forwarded-proto", request.url.scheme) == "https",
    )
    return response


@app.get("/auth/{provider}/callback", include_in_schema=False)
async def oauth_callback(
    provider: str,
    request: Request,
    code: str = "",
    state: str = "",
    error: str = "",
    db: Session = Depends(get_db),
):
    if provider not in dict(auth.enabled_providers()):
        raise HTTPException(status_code=404, detail="Chưa bật đăng nhập bằng dịch vụ này.")
    try:
        saved = json.loads(base64.urlsafe_b64decode(request.cookies.get(OAUTH_COOKIE, "")))
    except ValueError:
        saved = {}
    target = auth.safe_next(str(saved.get("n", "/")))

    def fail(message: str):
        response = auth_page(request, "login.html", error=message, next=target)
        response.delete_cookie(OAUTH_COOKIE)
        return response

    if error or not code:
        return fail("Bạn đã hủy đăng nhập, hoặc dịch vụ từ chối yêu cầu.")
    if not state or not hmac.compare_digest(state, str(saved.get("s", ""))):
        return fail("Phiên đăng nhập đã hết hạn. Hãy thử lại.")

    def finish():
        provider_id, name = auth.fetch_profile(
            provider, code, f"{public_base(request)}/auth/{provider}/callback"
        )
        params = {"provider": provider, "provider_id": provider_id}
        row = db.execute(FIND_OAUTH_USER, params).mappings().first()
        if row:
            return row["id"], row["display_name"] or row["username"]
        base = auth.username_base(name, provider)
        for attempt in range(5):
            username = base if attempt == 0 else f"{base[:20]}{secrets.randbelow(10**4):04d}"
            new_id = db.execute(
                CREATE_OAUTH_USER,
                {**params, "username": username, "display_name": name or username},
            ).scalar()
            db.commit()
            if new_id is not None:
                return new_id, name or username
            row = db.execute(FIND_OAUTH_USER, params).mappings().first()
            if row:  # hai yeu cau cung luc: tai khoan da duoc tao
                return row["id"], row["display_name"] or row["username"]
        raise auth.OAuthError("Khong tao duoc tai khoan")

    try:
        user_id, display = await run_in_threadpool(finish)
    except auth.OAuthError:
        return fail("Không đăng nhập được bằng " + dict(auth.enabled_providers())[provider] + ". Hãy thử lại.")
    response = start_session(RedirectResponse(target, status_code=303), request, user_id, display)
    response.delete_cookie(OAUTH_COOKIE)
    return response


@app.post("/logout", include_in_schema=False)
def logout():
    response = RedirectResponse("/", status_code=303)
    response.delete_cookie(auth.COOKIE)
    return response


def require_user(request: Request) -> dict:
    if not request.state.user:
        raise HTTPException(status_code=401, detail="Cần đăng nhập.")
    return request.state.user


def client_ip(request: Request) -> str:
    forwarded = request.headers.get("x-forwarded-for", "")
    return forwarded.split(",")[0].strip() or (request.client.host if request.client else "?")


def valid_id(value) -> bool:
    return isinstance(value, int) and not isinstance(value, bool) and 0 < value < 10**9


# ---------- danh sach: Yeu thich, Da xem, Xem sau ----------
def check_list(name: str) -> None:
    if name not in LIST_SQL:
        raise HTTPException(status_code=404, detail="Không có danh sách này.")


def change_list(db: Session, user_id: int, name: str, movie_id: int, adding: bool) -> None:
    params = {"user_id": user_id, "movie_id": movie_id}
    db.execute(LIST_SQL[name]["add" if adding else "remove"], params)
    if adding and name == "watched":  # xem roi thi bo khoi "Xem sau"
        db.execute(LIST_SQL["later"]["remove"], params)


@app.get("/api/lists", tags=["Lists"])
def lists_api(request: Request, db: Session = Depends(get_db)):
    user = require_user(request)
    return {
        name: list(db.execute(queries["ids"], {"user_id": user["id"]}).scalars().all())
        for name, queries in LIST_SQL.items()
    }


@app.put("/api/lists/{name}/{movie_id}", tags=["Lists"])
def add_to_list_api(name: str, movie_id: int, request: Request, db: Session = Depends(get_db)):
    user = require_user(request)
    check_list(name)
    change_list(db, user["id"], name, movie_id, True)
    db.commit()
    return {"ok": True}


@app.delete("/api/lists/{name}/{movie_id}", tags=["Lists"])
def remove_from_list_api(name: str, movie_id: int, request: Request, db: Session = Depends(get_db)):
    user = require_user(request)
    check_list(name)
    change_list(db, user["id"], name, movie_id, False)
    db.commit()
    return {"ok": True}


@app.post("/api/lists/merge", tags=["Lists"])
async def merge_lists_api(request: Request, db: Session = Depends(get_db)):
    """Gop cac danh sach luu tren trinh duyet (luc chua dang nhap) vao tai khoan."""
    user = require_user(request)
    try:
        body = await request.json()
    except ValueError:
        body = {}
    if not isinstance(body, dict):
        body = {}
    for name in ("fav", "later", "watched"):  # "watched" sau cung de bo phim da xem khoi "Xem sau"
        ids = body.get(name)
        if not isinstance(ids, list):
            continue
        for movie_id in [i for i in ids if valid_id(i)][:300]:
            change_list(db, user["id"], name, movie_id, True)
    db.commit()
    return {"ok": True}


# Giu cac duong dan cu cho trinh duyet con luu ban JS truoc
@app.get("/api/favorites", tags=["Lists"], include_in_schema=False)
def list_favorites_api(request: Request, db: Session = Depends(get_db)):
    return {"ids": lists_api(request, db)["fav"]}


@app.put("/api/favorites/{movie_id}", include_in_schema=False)
def add_favorite_api(movie_id: int, request: Request, db: Session = Depends(get_db)):
    return add_to_list_api("fav", movie_id, request, db)


@app.delete("/api/favorites/{movie_id}", include_in_schema=False)
def remove_favorite_api(movie_id: int, request: Request, db: Session = Depends(get_db)):
    return remove_from_list_api("fav", movie_id, request, db)


# ---------- chia se danh sach ----------
TOKEN_RE = re.compile(r"^[A-Za-z0-9_-]{8,40}$")


def share_links(request: Request, db: Session, user_id: int) -> dict:
    rows = db.execute(LIST_SHARES, {"user_id": user_id}).mappings().all()
    links = {name: None for name in LIST_NAMES}
    for row in rows:
        links[row["list"]] = f"{public_base(request)}/s/{row['token']}"
    return links


@app.get("/api/share", tags=["Share"])
def shares_api(request: Request, db: Session = Depends(get_db)):
    user = require_user(request)
    return share_links(request, db, user["id"])


@app.post("/api/share/{name}", tags=["Share"])
def create_share_api(name: str, request: Request, db: Session = Depends(get_db)):
    user = require_user(request)
    check_list(name)
    params = {"user_id": user["id"], "list": name}
    db.execute(CREATE_SHARE, {**params, "token": secrets.token_urlsafe(9)})
    db.commit()
    token = db.execute(GET_SHARE_TOKEN, params).scalar()
    if not token:
        raise HTTPException(status_code=401, detail="Tài khoản không còn tồn tại.")
    return {"url": f"{public_base(request)}/s/{token}"}


@app.delete("/api/share/{name}", tags=["Share"])
def delete_share_api(name: str, request: Request, db: Session = Depends(get_db)):
    user = require_user(request)
    check_list(name)
    db.execute(DELETE_SHARE, {"user_id": user["id"], "list": name})
    db.commit()
    return {"ok": True}


@app.get("/s/{token}", response_class=HTMLResponse, include_in_schema=False)
def shared_list_page(token: str, request: Request, db: Session = Depends(get_db)):
    share = db.execute(FIND_SHARE, {"token": token}).mappings().first() if TOKEN_RE.match(token) else None
    if share is None:
        return templates.TemplateResponse(
            request=request, name="shared.html", context={"share": None}, status_code=404
        )
    ids = db.execute(LIST_SQL[share["list"]]["ids"], {"user_id": share["user_id"]}).scalars().all()
    movies = movies_by_ids(db, list(ids)[:200])
    return templates.TemplateResponse(
        request=request,
        name="shared.html",
        context={
            "share": share,
            "movies": movies,
            "pick_ids": ",".join(str(m["movie_id"]) for m in movies[:15]),
        },
    )


# ---------- trang ca nhan ----------
PROFILE_MESSAGES = {
    "name": ("ok", "Đã đổi tên hiển thị."),
    "password": ("ok", "Đã lưu mật khẩu mới."),
    "badname": ("error", "Tên hiển thị cần từ 1 đến 40 ký tự."),
    "badcurrent": ("error", "Mật khẩu hiện tại không đúng."),
    "tooshort": ("error", "Mật khẩu mới cần từ 8 đến 128 ký tự."),
    "mismatch": ("error", "Hai mật khẩu mới không giống nhau."),
    "confirm": ("error", "Bạn chưa gõ đúng tên đăng nhập để xác nhận xóa."),
    "locked": ("error", "Sai quá nhiều lần. Hãy thử lại sau vài phút."),
}
PROVIDER_LABELS = {"google": "Google", "facebook": "Facebook"}


def current_account(request: Request, db: Session):
    """Dong users cua nguoi dang dang nhap, hoac None."""
    if not request.state.user:
        return None
    return db.execute(GET_USER, {"user_id": request.state.user["id"]}).mappings().first()


def signed_out(target: str = "/"):
    response = RedirectResponse(target, status_code=303)
    response.delete_cookie(auth.COOKIE)
    return response


@app.get("/profile", response_class=HTMLResponse, include_in_schema=False)
def profile_page(request: Request, msg: str = "", db: Session = Depends(get_db)):
    if not request.state.user:
        return RedirectResponse("/login?next=/profile", status_code=303)
    account = current_account(request, db)
    if account is None:  # tai khoan da bi xoa
        return signed_out("/login")
    counts = db.execute(
        USER_COUNTS, {"user_id": account["id"], "voter": f"u:{account['id']}"}
    ).mappings().first()
    return templates.TemplateResponse(
        request=request,
        name="profile.html",
        context={
            "account": account,
            "display": account["display_name"] or account["username"],
            "method": PROVIDER_LABELS.get(account["provider"] or "", "Tên đăng nhập và mật khẩu"),
            "counts": counts,
            "shares": share_links(request, db, account["id"]),
            "message": PROFILE_MESSAGES.get(msg),
        },
    )


def back_to_profile(msg: str):
    return RedirectResponse(f"/profile?msg={msg}", status_code=303)


@app.post("/profile/name", include_in_schema=False)
async def profile_name(request: Request, db: Session = Depends(get_db)):
    account = current_account(request, db)
    if account is None:
        return signed_out("/login")
    name = auth.clean_display_name(auth.parse_form(await request.body()).get("display_name", ""))
    if not name:
        return back_to_profile("badname")
    db.execute(SET_DISPLAY_NAME, {"name": name, "user_id": account["id"]})
    db.commit()
    return start_session(back_to_profile("name"), request, account["id"], name)


@app.post("/profile/password", include_in_schema=False)
async def profile_password(request: Request, db: Session = Depends(get_db)):
    account = current_account(request, db)
    if account is None:
        return signed_out("/login")
    form = auth.parse_form(await request.body())
    key = f"profile|{account['id']}"
    if account["has_password"]:
        if auth.too_many_attempts(key):
            return back_to_profile("locked")
        ok = await run_in_threadpool(
            auth.verify_password, form.get("current", ""), account["password_hash"]
        )
        if not ok:
            auth.record_failure(key)
            return back_to_profile("badcurrent")
    password, confirm = form.get("password", ""), form.get("confirm", "")
    error = auth.validate_password(password, confirm)
    if error:
        return back_to_profile("mismatch" if password != confirm and 8 <= len(password) <= 128 else "tooshort")
    hashed = await run_in_threadpool(auth.hash_password, password)
    db.execute(SET_PASSWORD, {"password_hash": hashed, "user_id": account["id"]})
    db.commit()
    auth.clear_failures(key)
    return back_to_profile("password")


@app.post("/profile/delete", include_in_schema=False)
async def profile_delete(request: Request, db: Session = Depends(get_db)):
    account = current_account(request, db)
    if account is None:
        return signed_out("/")
    form = auth.parse_form(await request.body())
    if form.get("confirm", "").strip().lower() != account["username"].lower():
        return back_to_profile("confirm")
    key = f"profile|{account['id']}"
    if account["has_password"]:
        if auth.too_many_attempts(key):
            return back_to_profile("locked")
        ok = await run_in_threadpool(
            auth.verify_password, form.get("current", ""), account["password_hash"]
        )
        if not ok:
            auth.record_failure(key)
            return back_to_profile("badcurrent")
    db.execute(DELETE_USER_FEEDBACK, {"voter": f"u:{account['id']}"})
    db.execute(DELETE_USER, {"user_id": account["id"]})  # danh sach, chia se tu xoa theo
    db.commit()
    return signed_out("/")


# ---------- phan hoi 👍 / 👎 tren goi y ----------
CLIENT_RE = re.compile(r"^[A-Za-z0-9_-]{8,40}$")
FEEDBACK_SOURCES = ("similar", "picks")


def voter_for(request: Request, client: str):
    """'u:<id>' khi da dang nhap, 'a:<ma trinh duyet>' khi chua; None neu khong hop le."""
    if request.state.user:
        return f"u:{request.state.user['id']}"
    return f"a:{client}" if CLIENT_RE.match(client or "") else None


@app.get("/api/feedback", tags=["Feedback"])
def my_feedback_api(
    request: Request,
    source: str = Query(max_length=10),
    context: int = Query(default=0, ge=0, lt=10**9),
    client: str = Query(default="", max_length=40),
    db: Session = Depends(get_db),
):
    voter = voter_for(request, client)
    if not voter or source not in FEEDBACK_SOURCES:
        return {}
    rows = db.execute(
        MY_FEEDBACK, {"voter": voter, "source": source, "context_id": context}
    ).all()
    return {str(movie_id): vote for movie_id, vote in rows}


@app.post("/api/feedback", tags=["Feedback"])
async def save_feedback_api(request: Request, db: Session = Depends(get_db)):
    try:
        body = await request.json()
    except ValueError:
        body = None
    if not isinstance(body, dict):
        raise HTTPException(status_code=400, detail="Dữ liệu không hợp lệ.")
    source, context, movie, vote = (
        body.get("source"), body.get("context", 0), body.get("movie"), body.get("vote")
    )
    voter = voter_for(request, str(body.get("client", "")))
    if (
        not voter
        or source not in FEEDBACK_SOURCES
        or not valid_id(movie)
        or vote not in (-1, 0, 1) or isinstance(vote, bool)
        or not (valid_id(context) if source == "similar" else context == 0)
    ):
        raise HTTPException(status_code=400, detail="Dữ liệu không hợp lệ.")
    if auth.rate_limited(f"feedback|{client_ip(request)}", 300):
        raise HTTPException(status_code=429, detail="Bạn thao tác quá nhanh, thử lại sau.")
    params = {"voter": voter, "source": source, "context_id": context, "movie_id": movie}
    if vote == 0:
        db.execute(DELETE_FEEDBACK, params)
    else:
        db.execute(SAVE_FEEDBACK, {**params, "vote": vote})
    db.commit()
    return {"ok": True}


def with_rate(rows) -> list[dict]:
    result = []
    for row in rows:
        item = dict(row)
        item["rate"] = round(100 * item["up"] / item["total"]) if item.get("total") else 0
        result.append(item)
    return result


@app.get("/feedback", response_class=HTMLResponse, include_in_schema=False)
def feedback_page(request: Request, db: Session = Depends(get_db)):
    totals = with_rate(db.execute(FEEDBACK_TOTALS).mappings().all())
    overall_total = sum(t["total"] for t in totals)
    overall_up = sum(t["up"] for t in totals)
    return templates.TemplateResponse(
        request=request,
        name="feedback.html",
        context={
            "totals": {t["source"]: t for t in totals},
            "overall": {
                "total": overall_total,
                "up": overall_up,
                "rate": round(100 * overall_up / overall_total) if overall_total else 0,
            },
            "by_rank": with_rate(db.execute(FEEDBACK_BY_RANK).mappings().all()),
            "by_similarity": with_rate(db.execute(FEEDBACK_BY_SIMILARITY).mappings().all()),
            "liked": db.execute(FEEDBACK_PAIRS, {"vote": 1}).mappings().all(),
            "disliked": db.execute(FEEDBACK_PAIRS, {"vote": -1}).mappings().all(),
        },
    )


@app.get("/health", include_in_schema=False)
def health(db: Session = Depends(get_db)):
    db.execute(text("SELECT 1"))
    return {"status": "ok", "database": "connected"}
