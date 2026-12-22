// File: forecast_app/static/auth.js - nút Đăng nhập/Đăng ký, hộp thoại, trạm yêu thích
(() => {
  const API = "/api/v1/auth";
  const $ = (id) => document.getElementById(id);
  let user = null;
  let mode = "login";
  let appliedFavorite = false;

  const call = async (path, method = "GET", body) => {
    const r = await fetch(API + path, {
      method,
      credentials: "same-origin",
      cache: "no-store",
      headers: body ? { "Content-Type": "application/json" } : undefined,
      body: body ? JSON.stringify(body) : undefined,
    });
    let data = null;
    try { data = await r.json(); } catch (_) { /* không có nội dung */ }
    if (!r.ok) {
      const d = data && data.detail;
      let msg = typeof d === "string" ? d : "Có lỗi xảy ra, thử lại sau";
      if (r.status === 422 && Array.isArray(d)) msg = "Thông tin chưa hợp lệ, kiểm tra lại các ô";
      const e = new Error(msg);
      e.status = r.status;
      throw e;
    }
    return data;
  };

  const el = (tag, attrs = {}, ...kids) => {
    const n = document.createElement(tag);
    for (const [k, v] of Object.entries(attrs)) {
      if (k === "class") n.className = v;
      else if (k === "text") n.textContent = v;
      else n.setAttribute(k, v);
    }
    kids.forEach((c) => n.append(c));
    return n;
  };

  // ---------- nút trên thanh đầu trang ----------
  const box = el("div", { class: "auth-box", id: "authBox" });
  const btn = el("button", { type: "button", class: "auth-btn", id: "authBtn", text: "Đăng nhập" });
  const out = el("button", { type: "button", class: "auth-out", id: "authOut", text: "Đăng xuất", hidden: "" });
  box.append(btn, out);
  const header = document.querySelector(".topbar");
  if (header) header.append(box);
  else document.body.prepend(box);

  // ---------- hộp thoại ----------
  const dlg = el("dialog", { class: "auth-dlg", id: "authDlg", "aria-labelledby": "authTitle" });
  const tabs = el("div", { class: "auth-tabs", role: "tablist" });
  const tLogin = el("button", { type: "button", role: "tab", class: "on", text: "Đăng nhập" });
  const tReg = el("button", { type: "button", role: "tab", text: "Đăng ký" });
  tabs.append(tLogin, tReg);
  const title = el("h2", { id: "authTitle", text: "Đăng nhập" });
  const hint = el("p", { class: "auth-hint", text: "Đăng nhập để lưu trạm yêu thích; trang tự mở đúng trạm đó lần sau." });
  const form = el("form", { class: "auth-form", novalidate: "" });
  const fUser = el("input", { id: "authUser", name: "username", type: "text", autocomplete: "username", maxlength: "32", required: "", spellcheck: "false" });
  const fPass = el("input", { id: "authPass", name: "password", type: "password", autocomplete: "current-password", maxlength: "128", required: "" });
  const fPass2 = el("input", { id: "authPass2", name: "password2", type: "password", autocomplete: "new-password", maxlength: "128" });
  const showPw = el("input", { type: "checkbox", id: "authShow" });
  const rowPass2 = el("label", { class: "auth-f", for: "authPass2" }, el("span", { text: "Nhập lại mật khẩu" }), fPass2);
  const msg = el("p", { class: "auth-msg", id: "authMsg", role: "alert", "aria-live": "polite" });
  const submit = el("button", { type: "submit", class: "auth-submit", text: "Đăng nhập" });
  const cancel = el("button", { type: "button", class: "auth-cancel", text: "Đóng" });
  form.append(
    el("label", { class: "auth-f", for: "authUser" }, el("span", { text: "Tên đăng nhập" }), fUser),
    el("label", { class: "auth-f", for: "authPass" }, el("span", { text: "Mật khẩu" }), fPass),
    rowPass2,
    el("label", { class: "auth-show", for: "authShow" }, showPw, el("span", { text: "Hiện mật khẩu" })),
    msg,
    el("div", { class: "auth-actions" }, cancel, submit)
  );
  const hubBtn = el("a", { class: "auth-hub", href: "/sso/login", hidden: "", text: "Tiếp tục với tài khoản chung" });
  dlg.append(tabs, title, hint, form, hubBtn);
  // Chỉ hiện khi dịch vụ đã cấu hình đăng nhập chung (HUB_URL...).
  fetch("/sso/me").then((r) => r.json()).then((j) => { if (j.enabled) hubBtn.hidden = false; }).catch(() => {});
  document.body.append(dlg);

  const setMsg = (t, ok = false) => {
    msg.textContent = t || "";
    msg.classList.toggle("ok", !!ok);
  };

  const setMode = (m) => {
    mode = m;
    const reg = m === "register";
    tLogin.classList.toggle("on", !reg);
    tReg.classList.toggle("on", reg);
    tLogin.setAttribute("aria-selected", String(!reg));
    tReg.setAttribute("aria-selected", String(reg));
    title.textContent = reg ? "Tạo tài khoản" : "Đăng nhập";
    submit.textContent = reg ? "Đăng ký" : "Đăng nhập";
    rowPass2.hidden = !reg;
    fPass.autocomplete = reg ? "new-password" : "current-password";
    hint.textContent = reg
      ? "Tên đăng nhập 3–32 ký tự (chữ không dấu, số, . _ -). Mật khẩu từ 8 ký tự."
      : "Đăng nhập để lưu trạm yêu thích; trang tự mở đúng trạm đó lần sau.";
    setMsg("");
  };

  const open = (m) => {
    setMode(m);
    form.reset();
    showPw.checked = false;
    fPass.type = fPass2.type = "password";
    if (typeof dlg.showModal === "function") dlg.showModal();
    else dlg.setAttribute("open", "");
    fUser.focus();
  };
  const close = () => (typeof dlg.close === "function" ? dlg.close() : dlg.removeAttribute("open"));

  tLogin.addEventListener("click", () => setMode("login"));
  tReg.addEventListener("click", () => setMode("register"));
  cancel.addEventListener("click", close);
  dlg.addEventListener("click", (e) => { if (e.target === dlg) close(); });
  showPw.addEventListener("change", () => {
    fPass.type = fPass2.type = showPw.checked ? "text" : "password";
  });

  form.addEventListener("submit", async (e) => {
    e.preventDefault();
    const username = fUser.value.trim();
    const password = fPass.value;
    if (!username || !password) return setMsg("Nhập đủ tên đăng nhập và mật khẩu");
    if (mode === "register") {
      if (password.length < 8) return setMsg("Mật khẩu cần ít nhất 8 ký tự");
      if (password !== fPass2.value) return setMsg("Hai mật khẩu chưa giống nhau");
    }
    submit.disabled = true;
    setMsg(mode === "register" ? "Đang tạo tài khoản…" : "Đang đăng nhập…", true);
    try {
      const d = await call(mode === "register" ? "/register" : "/login", "POST", { username, password });
      user = d.user;
      close();
      render();
      applyFavorite();
    } catch (err) {
      setMsg(err.message);
    } finally {
      submit.disabled = false;
    }
  });

  btn.addEventListener("click", () => { if (!user) open("login"); });
  out.addEventListener("click", async () => {
    try { await call("/logout", "POST"); } catch (_) { /* vẫn đăng xuất phía giao diện */ }
    user = null;
    appliedFavorite = false;
    render();
  });

  // ---------- trạm yêu thích ----------
  const star = el("button", { type: "button", class: "fav-btn", id: "favBtn", hidden: "" });
  const sel = () => $("stationSelect");
  const attachStar = () => {
    const s = sel();
    if (s && !star.isConnected) s.insertAdjacentElement("afterend", star);
  };
  const paintStar = () => {
    const s = sel();
    const on = !!(user && s && user.favorite_station && s.value === user.favorite_station);
    star.hidden = !user || !s;
    star.textContent = on ? "★" : "☆";
    star.classList.toggle("on", on);
    star.title = on ? "Bỏ trạm yêu thích" : "Đặt trạm này làm trạm yêu thích";
    star.setAttribute("aria-label", star.title);
    star.setAttribute("aria-pressed", String(on));
  };
  star.addEventListener("click", async () => {
    const s = sel();
    if (!user || !s || !s.value) return;
    const isFav = user.favorite_station === s.value;
    star.disabled = true;
    try {
      const d = await call("/favorite", "PUT", { station: isFav ? null : s.value });
      user = d.user;
    } catch (err) {
      if (err.status === 401) { user = null; render(); }
    } finally {
      star.disabled = false;
      paintStar();
    }
  });

  // Mở đúng trạm yêu thích một lần sau khi danh sách trạm được nạp.
  const applyFavorite = () => {
    if (appliedFavorite || !user || !user.favorite_station) return;
    let tries = 0;
    const tick = () => {
      const s = sel();
      const has = s && [...s.options].some((o) => o.value === user.favorite_station);
      if (has) {
        appliedFavorite = true;
        if (s.value !== user.favorite_station) {
          s.value = user.favorite_station;
          s.dispatchEvent(new Event("change", { bubbles: true }));
        }
        paintStar();
      } else if (++tries < 40) {
        setTimeout(tick, 500);
      }
    };
    tick();
  };

  function render() {
    if (user) {
      btn.textContent = "👤 " + user.username;
      btn.classList.add("in");
      btn.title = "Đã đăng nhập";
      out.hidden = false;
    } else {
      btn.textContent = "Đăng nhập";
      btn.classList.remove("in");
      btn.title = "";
      out.hidden = true;
    }
    attachStar();
    paintStar();
  }

  const s0 = () => sel() && sel().addEventListener("change", paintStar);
  document.addEventListener("DOMContentLoaded", s0);
  if (document.readyState !== "loading") s0();

  (async () => {
    try {
      const d = await call("/me");
      user = d.user;
    } catch (_) { user = null; }
    render();
    applyFavorite();
  })();
})();
