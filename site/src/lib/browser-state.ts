"use client";

import { useCallback, useSyncExternalStore } from "react";

/* Browser state the server cannot know: the clock, the URL hash and the theme.
   Each reads through useSyncExternalStore, so the first client render matches the server. */

function subscribeClock(notify: () => void) {
  const timer = setInterval(notify, 1000);
  return () => clearInterval(timer);
}

/** Unix seconds, ticking. Until hydration it reads `serverSeconds`. */
export function useNow(serverSeconds: number): number {
  return useSyncExternalStore(
    subscribeClock,
    () => Math.floor(Date.now() / 1000),
    () => Math.floor(serverSeconds),
  );
}

function subscribeHash(notify: () => void) {
  window.addEventListener("hashchange", notify);
  return () => window.removeEventListener("hashchange", notify);
}

/** The version in the URL hash (`/#v6`), so a view can be linked to. */
export function useHashVersion() {
  const hash = useSyncExternalStore(
    subscribeHash,
    () => window.location.hash.slice(1),
    () => "",
  );
  const setHash = useCallback((id: string) => {
    window.history.replaceState(window.history.state, "", `#${id}`);
    window.dispatchEvent(new Event("hashchange"));
  }, []);
  return [hash, setHash] as const;
}

export type Theme = "light" | "dark";

const THEME_KEY = "theme";
const root = () => document.documentElement;

function subscribeTheme(notify: () => void) {
  const observer = new MutationObserver(notify);
  observer.observe(root(), { attributes: true, attributeFilter: ["class"] });
  // Follow the system until the visitor picks a theme.
  const system = window.matchMedia("(prefers-color-scheme: dark)");
  const follow = () => {
    if (!readStoredTheme()) root().classList.toggle("dark", system.matches);
  };
  system.addEventListener("change", follow);
  return () => {
    observer.disconnect();
    system.removeEventListener("change", follow);
  };
}

function readStoredTheme(): string | null {
  try {
    return localStorage.getItem(THEME_KEY);
  } catch {
    return null;
  }
}

export function useTheme() {
  const theme = useSyncExternalStore<Theme>(
    subscribeTheme,
    () => (root().classList.contains("dark") ? "dark" : "light"),
    () => "light",
  );
  const setTheme = useCallback((next: Theme) => {
    root().classList.toggle("dark", next === "dark");
    try {
      localStorage.setItem(THEME_KEY, next);
    } catch {
      // Private mode: the choice lasts for this page only.
    }
  }, []);
  return [theme, setTheme] as const;
}
