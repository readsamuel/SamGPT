import type { Metadata, Viewport } from "next";
import { Geist, Geist_Mono } from "next/font/google";
import { LiveProvider } from "@/components/live-provider";
import { PowerBanner } from "@/components/power-control";
import { TooltipProvider } from "@/components/ui";
import "./globals.css";

const geistSans = Geist({ variable: "--font-geist-sans", subsets: ["latin"] });
const geistMono = Geist_Mono({ variable: "--font-geist-mono", subsets: ["latin"] });

export const metadata: Metadata = {
  title: "SamGPT",
  description: "Private models running on your own GPU",
};

export const viewport: Viewport = { themeColor: "#000000", colorScheme: "dark" };

export default function RootLayout({ children }: LayoutProps<"/">) {
  return (
    <html lang="en" className={`${geistSans.variable} ${geistMono.variable} dark h-full antialiased`}>
      <body className="h-full overflow-hidden bg-background text-foreground">
        <LiveProvider>
          <TooltipProvider>{children}<PowerBanner /></TooltipProvider>
        </LiveProvider>
      </body>
    </html>
  );
}
