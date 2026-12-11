/* User-click playback only; show media failures without opening DevTools. */
(() => {
  const errorNames = {
    1: "加载被中止",
    2: "媒体读取或网络错误",
    3: "媒体解码失败",
    4: "浏览器未能使用此媒体源"
  };
  for (const audio of document.querySelectorAll("audio")) {
    const status = document.createElement("p");
    status.setAttribute("role", "status");
    status.style.fontSize = "14px";
    status.style.margin = "4px 0";
    status.textContent = "正在读取内嵌音频的时长……";
    audio.insertAdjacentElement("afterend", status);
    const showReady = () => {
      status.textContent = Number.isFinite(audio.duration)
        ? `已读到时长：${audio.duration.toFixed(2)} 秒；请点击播放。`
        : "已读取音频；请点击播放。";
    };
    const showError = () => {
      const error = audio.error;
      if (!error) return;
      const detail = error.message ? `；${error.message}` : "";
      status.textContent = `播放错误 ${error.code}：${errorNames[error.code] || "未知错误"}${detail}`;
    };
    audio.addEventListener("loadedmetadata", showReady);
    audio.addEventListener("canplay", showReady);
    audio.addEventListener("error", showError);
    audio.addEventListener("playing", () => { status.textContent = "正在播放"; });
    audio.addEventListener("ended", () => { status.textContent = "播放完成"; });
    audio.addEventListener("pause", () => {
      if (!audio.error && !audio.ended) showReady();
    });
    audio.preload = "metadata";
    audio.load();
    setTimeout(() => {
      if (audio.error) showError();
      else if (audio.readyState >= 1) showReady();
      else status.textContent = "尚未读到音频时长；可能是当前预览环境未能加载媒体。";
    }, 12000);
  }
})();
