// Keep the exit control inside the enlarged view, including embedded browsers.
(() => {
  const preview = document.querySelector("#image-preview");
  const title = preview.querySelector("h2");
  const image = preview.querySelector("img");
  let opener;

  document.addEventListener("click", (event) => {
    const link = event.target.closest("a[data-preview]");
    if (
      !link ||
      event.defaultPrevented ||
      event.button !== 0 ||
      event.ctrlKey ||
      event.metaKey ||
      event.shiftKey ||
      event.altKey
    )
      return;
    event.preventDefault();
    opener = link;
    title.textContent = image.alt = link.dataset.preview;
    image.src = link.href;
    preview.showModal();
  });
  preview.querySelector("button").onclick = () => preview.close();
  preview.onclick = (event) => {
    if (event.target === preview) preview.close();
  };
  preview.onclose = () => {
    image.removeAttribute("src");
    if (opener?.isConnected) opener.focus({ preventScroll: true });
    opener = null;
  };
  window.addEventListener("hashchange", () => {
    if (preview.open) preview.close();
  });

  class VideoView extends HTMLElement {
    connectedCallback() {
      if (this.button) return;
      this.button = this.querySelector("#full");
      if (!this.button) {
        this.button = document.createElement("button");
        this.button.className = "native-full";
        this.button.type = "button";
        this.button.textContent = "全屏";
        this.append(this.button);
        this.querySelector("video").setAttribute(
          "controlslist",
          "nofullscreen",
        );
      }
      this.button.setAttribute("aria-label", "全屏");
      this.button.title = "全屏";
      this.button.onclick = () => this.expand();
      this.exitButton = document.createElement("button");
      this.exitButton.className = "media-close video-exit";
      this.exitButton.type = "button";
      this.exitButton.textContent = "× 退出全屏";
      this.exitButton.setAttribute("aria-label", "退出全屏");
      this.exitButton.onclick = () => this.exit();
      this.append(this.exitButton);
      this.onfullscreenchange = () => {
        if (document.fullscreenElement === this)
          this.exitButton.focus({ preventScroll: true });
        else if (this.isConnected) this.button.focus({ preventScroll: true });
      };
    }
    async expand() {
      if (this.requestFullscreen && document.fullscreenEnabled) {
        try {
          await this.requestFullscreen();
          return;
        } catch {
          // The host can deny fullscreen even when the browser exposes the API.
        }
      }
      if (!this.isConnected) return;
      this.classList.add("expanded");
      this.exitButton.focus({ preventScroll: true });
    }
    exit() {
      if (document.fullscreenElement === this) return document.exitFullscreen();
      this.classList.remove("expanded");
      this.button.focus({ preventScroll: true });
    }
  }
  customElements.define("video-view", VideoView);
  document.addEventListener("keydown", (event) => {
    const enlarged = document.querySelector(
      "video-view.expanded, video-view:fullscreen",
    );
    if (enlarged && event.key === "Escape") {
      event.preventDefault();
      enlarged.exit();
    }
  });
})();
