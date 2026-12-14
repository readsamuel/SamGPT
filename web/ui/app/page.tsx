import { ChatApp } from "@/components/chat/chat-app";
import { ClientOnly } from "@/components/client-only";

export default function Home() {
  return <ClientOnly><ChatApp /></ClientOnly>;
}
