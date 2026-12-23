(function () {
  "use strict";
  var LABEL = { up: "Đang chạy", waking: "Đang khởi động", down: "Không truy cập được", error: "Lỗi", unknown: "Đang kiểm tra…" };
  function text(selector, value) {
    var node = document.querySelector(selector);
    if (node) node.textContent = value;
  }
  function paintProjectBadges(list) {
    list.forEach(function (service) {
      document.querySelectorAll('[data-status="' + service.id + '"]').forEach(function (node) {
        node.dataset.state = service.state;
        node.textContent = LABEL[service.state] || service.state;
      });
    });
  }
  function paintSystem(data) {
    var summary = data.summary || {};
    text('[data-summary="up"]', String(summary.up == null ? "—" : summary.up));
    text('[data-summary="total"]', String(summary.total_services == null ? "—" : summary.total_services));
    text('[data-summary="latency"]', summary.average_probe_latency_ms == null
      ? "—" : summary.average_probe_latency_ms + " ms");
    text('[data-summary="checked"]', data.checked_at
      ? new Date(data.checked_at * 1000).toLocaleTimeString([], {hour: "2-digit", minute: "2-digit"})
      : "—");
    (data.services || []).forEach(function (service) {
      var state = document.querySelector('[data-service-state="' + service.id + '"]');
      if (state) {
        state.dataset.state = service.state;
        state.textContent = LABEL[service.state] || service.state;
      }
      var latency = document.querySelector('[data-service-latency="' + service.id + '"]');
      if (latency) {
        latency.textContent = Number.isFinite(service.latency_ms)
          ? "Health probe · " + service.latency_ms + " ms"
          : (service.state === "waking" ? "Đang chờ dịch vụ khởi động" : "Chưa có phép đo");
      }
    });
  }
  var busy = false;
  function poll() {
    if (busy || document.visibilityState === "hidden") return;
    busy = true;
    fetch("/api/system", {headers: {"Accept": "application/json"}, cache: "no-store"})
      .then(function (response) {
        if (!response.ok) throw new Error("system status unavailable");
        return response.json();
      })
      .then(function (data) {
        paintProjectBadges(data.services || []);
        paintSystem(data);
      })
      .catch(function () {
        text('[data-summary="checked"]', "Tạm gián đoạn");
      })
      .finally(function () { busy = false; });
  }
  if (document.querySelector("[data-service-state]")) {
    poll();
    window.setInterval(poll, 30000);
    document.addEventListener("visibilitychange", poll);
  } else if (document.querySelector("[data-status]")) {
    fetch("/api/status").then(function (r) { return r.json(); })
      .then(function (data) { paintProjectBadges(data.projects || []); }).catch(function () {});
  }
})();