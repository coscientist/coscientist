import { Dashboard } from "@/components/dashboard";
import { loadStatusPayload } from "@/lib/telemetry";

export default function Home() {
  return <Dashboard initialData={loadStatusPayload()} />;
}
