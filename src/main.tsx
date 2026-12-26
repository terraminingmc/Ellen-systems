import { createRoot } from "react-dom/client";
import { registerSW } from "virtual:pwa-register";
import App from "./App.tsx";
import { APP_BUILD_ID } from "./buildInfo.ts";
import "./index.css";

const RELOAD_GUARD_KEY = "ledsagare_auto_reloaded_build";

type LedsagareWindow = Window & {
  __ledsagareWalkActive?: boolean;
  __ledsagareCheckForUpdate?: () => void;
};

function isWalkActive(): boolean {
  return Boolean((window as LedsagareWindow).__ledsagareWalkActive);
}

async function clearStaleCachesAndReload(targetBuildId: string): Promise<void> {
  if (isWalkActive()) return;
  try {
    if (window.sessionStorage.getItem(RELOAD_GUARD_KEY) === targetBuildId) {
      return;
    }
    window.sessionStorage.setItem(RELOAD_GUARD_KEY, targetBuildId);
  } catch {
    // Continue reload even if sessionStorage is unavailable
  }

  try {
    if ("serviceWorker" in navigator) {
      const regs = await navigator.serviceWorker.getRegistrations();
      await Promise.all(regs.map((r) => r.unregister().catch(() => false)));
    }
    if ("caches" in window) {
      const keys = await window.caches.keys();
      await Promise.all(keys.map((k) => window.caches.delete(k).catch(() => false)));
    }
  } catch {
    // Ignore cleanup errors before reload
  }

  if (isWalkActive()) return;
  const nextUrl = new URL(window.location.href);
  nextUrl.searchParams.set("v", targetBuildId);
  window.location.replace(nextUrl.toString());
}

async function ensureLatestBuild(): Promise<void> {
  if (isWalkActive()) return;
  try {
    const res = await fetch(`/api/version?t=${Date.now()}`, {
      cache: "no-store",
      headers: { "Cache-Control": "no-cache" },
    });
    if (!res.ok) return;
    const data = (await res.json()) as { buildId?: string };
    if (data.buildId && data.buildId !== APP_BUILD_ID) {
      await clearStaleCachesAndReload(data.buildId);
    }
  } catch {
    // Offline or server temporarily restarting — keep current local build
  }
}

(window as LedsagareWindow).__ledsagareCheckForUpdate = () => {
  void ensureLatestBuild();
};

if (import.meta.env.DEV) {
  if ("serviceWorker" in navigator) {
    void navigator.serviceWorker.getRegistrations().then((regs) => {
      for (const reg of regs) {
        void reg.unregister();
      }
    });
  }
} else {
  registerSW({ immediate: true });
  if ("serviceWorker" in navigator) {
    let swReloadTriggered = false;
    navigator.serviceWorker.addEventListener("controllerchange", () => {
      if (swReloadTriggered || isWalkActive()) return;
      swReloadTriggered = true;
      void ensureLatestBuild();
    });
  }
}

void ensureLatestBuild();

window.addEventListener("pageshow", (event) => {
  if (event.persisted) {
    void ensureLatestBuild();
  }
});

window.addEventListener("focus", () => {
  void ensureLatestBuild();
});

document.addEventListener("visibilitychange", () => {
  if (document.visibilityState === "visible") {
    void ensureLatestBuild();
  }
});

createRoot(document.getElementById("root")!).render(<App />);
