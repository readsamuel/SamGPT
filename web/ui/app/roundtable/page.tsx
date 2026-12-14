import type { Metadata } from "next";
import { ClientOnly } from "@/components/client-only";
import { RoundtableApp } from "@/components/roundtable/roundtable-app";

export const metadata: Metadata = { title: "Roundtable · SamGPT" };

export default function RoundtablePage() {
  return <ClientOnly><RoundtableApp /></ClientOnly>;
}
