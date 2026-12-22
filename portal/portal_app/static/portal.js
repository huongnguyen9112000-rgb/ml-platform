(function () {
  "use strict";
  var LABEL = { up: "Đang chạy", waking: "Đang khởi động", down: "Không truy cập được", error: "Lỗi", unknown: "Đang kiểm tra…" };
  function paint(list) {
    var waking = false;
    list.forEach(function (p) {
      document.querySelectorAll('[data-status="' + p.id + '"]').forEach(function (b) { b.dataset.state = p.state; b.textContent = LABEL[p.state] || p.state; });
      var lat = document.querySelector('[data-latency="' + p.id + '"]');
      if (lat) lat.textContent = p.latency_ms ? p.latency_ms + " ms" : "";
      if (p.state === "waking") waking = true;
    });
    return waking;
  }
  var tries = 0;
  function poll() {
    fetch("/api/status").then(function (r) { return r.json(); }).then(function (j) {
      if (paint(j.projects) && ++tries < 8) setTimeout(poll, 10000);
    }).catch(function () {});
  }
  if (document.querySelector("[data-status]")) poll();
})();
