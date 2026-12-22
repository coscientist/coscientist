import { readFileSync } from "node:fs";
import path from "node:path";
import { Dashboard, type SitePayload } from "@/components/dashboard";

function loadInitialPayload(): SitePayload {
  try {
    const file = path.join(process.cwd(), "public", "status.json");
    return JSON.parse(readFileSync(file, "utf-8")) as SitePayload;
  } catch {
    return { updated_at: 0, versions: [] };
  }
}

export default function Home() {
  const initialData = loadInitialPayload();
  return <Dashboard initialData={initialData} />;
}
