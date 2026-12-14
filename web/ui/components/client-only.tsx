"use client";

// The dashboard is all live data and clock-relative times, so it renders in the browser only.
// The prerendered page is just this blank shell, which keeps server and browser output identical.
import { useSyncExternalStore } from "react";

const subscribe = () => () => {};

export function ClientOnly({ children }: { children: React.ReactNode }) {
  const mounted = useSyncExternalStore(subscribe, () => true, () => false);
  return mounted ? children : <div className="h-full bg-background" />;
}
