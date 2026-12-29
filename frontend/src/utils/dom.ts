export const SUPPORTS_BASE_SELECT =
  typeof CSS !== "undefined" && typeof CSS.supports === "function" && CSS.supports("appearance", "base-select");

export function safeStorageGet(store: Storage, key: string): string | null {
  try {
    return store.getItem(key);
  } catch {
    return null;
  }
}

export function safeStorageSet(store: Storage, key: string, val: string): void {
  try {
    store.setItem(key, val);
  } catch {
    // Ignore storage quota/private-mode errors
  }
}

export function safeStorageRemove(store: Storage, key: string): void {
  try {
    store.removeItem(key);
  } catch {
    // Ignore
  }
}

export function deepClone<T>(obj: T): T {
  return JSON.parse(JSON.stringify(obj)) as T;
}

export function isValidHttpUrl(raw: string): boolean {
  const val = raw.trim();
  if (!val || val.includes("'") || val.includes('"') || /\s/.test(val)) return false;
  try {
    const u = new URL(val);
    return (u.protocol === "http:" || u.protocol === "https:") && Boolean(u.hostname);
  } catch {
    return false;
  }
}

let lastLiveMsg = "";

export function announceSR(msg: string): void {
  const doc = document as Document & { ariaNotify?: (text: string) => void };
  if (typeof doc.ariaNotify === "function") {
    try {
      doc.ariaNotify(msg);
      return;
    } catch {
      // Fall through to live region
    }
  }
  const live = document.getElementById("srLive");
  if (live) {
    const announced = msg === lastLiveMsg ? msg + "\u00A0" : msg;
    lastLiveMsg = announced;
    live.textContent = announced;
  }
}

export async function copyTextToClipboard(text: string): Promise<boolean> {
  if (!text || text === "—") return false;
  try {
    await navigator.clipboard.writeText(text);
    return true;
  } catch {
    const prevFocus = document.activeElement as HTMLElement | null;
    const ta = document.createElement("textarea");
    ta.value = text;
    ta.setAttribute("readonly", "");
    ta.style.cssText = "position:fixed;top:-9999px;left:-9999px;opacity:0;";
    document.body.appendChild(ta);
    ta.focus();
    ta.select();
    let ok = false;
    try {
      ok = document.execCommand("copy");
    } catch {
      ok = false;
    } finally {
      ta.remove();
      prevFocus?.focus?.({ preventScroll: true });
    }
    return ok;
  }
}

let _supportsDisplayTransition: boolean | undefined;

function canTransitionDisplay(): boolean {
  if (_supportsDisplayTransition !== undefined) return _supportsDisplayTransition;
  if (!window.CSS?.supports?.("transition-behavior", "allow-discrete")) return false;
  const probe = document.createElement("div");
  probe.style.cssText = "transition: display 1s allow-discrete !important; display: block;";
  document.body.appendChild(probe);
  getComputedStyle(probe).display;
  probe.style.display = "none";
  _supportsDisplayTransition = getComputedStyle(probe).display === "block";
  probe.remove();
  return _supportsDisplayTransition;
}

function supportsTopLayerExit(): boolean {
  return Boolean(window.CSS?.supports?.("overlay", "auto") && canTransitionDisplay());
}

let closeSeq = 0;

export async function closeTopLayer(dlg: HTMLDialogElement | null): Promise<void> {
  if (!dlg || !dlg.open) return;
  if (!supportsTopLayerExit()) {
    const closeId = String(++closeSeq);
    dlg.dataset.closing = closeId;
    const anims = typeof dlg.getAnimations === "function" ? dlg.getAnimations({ subtree: true }) : [];
    if (anims.length > 0) {
      await Promise.race([
        Promise.allSettled(anims.map((a) => a.finished)),
        new Promise((r) => setTimeout(r, 360)),
      ]);
    }
    if (dlg.dataset.closing !== closeId) return;
    delete dlg.dataset.closing;
  }
  if (dlg.open) dlg.close();
}

export function attachBackdropFallback(dlg: HTMLDialogElement, onOutsideClick: () => void): () => void {
  if ("closedBy" in HTMLDialogElement.prototype) return () => {};
  const outside = (e: PointerEvent) => {
    const r = dlg.getBoundingClientRect();
    return e.clientX < r.left || e.clientX > r.right || e.clientY < r.top || e.clientY > r.bottom;
  };
  let pressedOutside = false;
  const onDown = (e: PointerEvent) => {
    pressedOutside = outside(e);
  };
  const onUp = (e: PointerEvent) => {
    if (pressedOutside && outside(e)) onOutsideClick();
    pressedOutside = false;
  };
  dlg.addEventListener("pointerdown", onDown);
  dlg.addEventListener("pointerup", onUp);
  return () => {
    dlg.removeEventListener("pointerdown", onDown);
    dlg.removeEventListener("pointerup", onUp);
  };
}
