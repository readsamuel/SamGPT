import type { Metadata } from "next";
import { AdminApp } from "@/components/admin/admin-app";
import { ClientOnly } from "@/components/client-only";

export const metadata: Metadata = { title: "Admin · SamGPT" };

export default function AdminPage() {
  return <ClientOnly><AdminApp /></ClientOnly>;
}
