import type { Metadata } from "next";
import { AgentApp } from "@/components/agent/agent-app";
import { ClientOnly } from "@/components/client-only";

export const metadata: Metadata = { title: "Agent · SamGPT" };

export default function AgentPage() {
  return <ClientOnly><AgentApp /></ClientOnly>;
}
