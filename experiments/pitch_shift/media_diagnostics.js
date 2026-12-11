/* Local, user-initiated playback; report media failures without DevTools. */
(() => {
  const names = {1:"加载被中止", 2:"媒体读取错误", 3:"解码失败", 4:"媒体源不可用"};
  for (const audio of document.querySelectorAll("audio")) {
    const status = document.createElement("p");
    status.setAttribute("role", "status");
    status.style.fontSize = "14px";
    status.style.margin = "4px 0";
    status.textContent = "正在读取音频时长……";
    audio.insertAdjacentElement("afterend", status);
    const update = () => {
      if (audio.error) {
        const e = audio.error;
        status.textContent = `播放错误 ${e.code}：${names[e.code] || "未知错误"}；${e.message || ""}`;
      } else if (!audio.paused) status.textContent = "正在播放";
      else if (audio.ended) status.textContent = "播放完成";
      else if (audio.readyState >= 1) {
        status.textContent = `已读到时长：${audio.duration.toFixed(2)} 秒；请点击播放。`;
      } else status.textContent = "尚未读到时长；当前预览环境可能未能加载媒体。";
    };
    for (const name of ["loadedmetadata", "canplay", "error", "playing", "ended", "pause"]) {
      audio.addEventListener(name, update);
    }
    audio.preload = "metadata";
    audio.load();
    setTimeout(update, 12000);
  }
})();
