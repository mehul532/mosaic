import type { Metadata } from "next";
import { headers } from "next/headers";
import { Geist, Geist_Mono } from "next/font/google";
import "./globals.css";

const geistSans = Geist({
  variable: "--font-geist-sans",
  subsets: ["latin"],
});

const geistMono = Geist_Mono({
  variable: "--font-geist-mono",
  subsets: ["latin"],
});

export async function generateMetadata(): Promise<Metadata> {
  const requestHeaders = await headers();
  const host =
    requestHeaders.get("x-forwarded-host") ??
    requestHeaders.get("host") ??
    "localhost:3000";
  const protocol = requestHeaders.get("x-forwarded-proto") ?? "http";

  return {
    metadataBase: new URL(`${protocol}://${host}`),
    title: {
      default: "Mosaic — Agentic Equity Research Copilot",
      template: "%s · Mosaic",
    },
    description:
      "Auditable equity research assembled from public filings, facts, calls, and news — with every claim checked against its source.",
    openGraph: {
      title: "Mosaic — Agentic Equity Research Copilot",
      description: "Every claim, checked against the source.",
      images: [{ url: "/og.png", width: 1731, height: 909 }],
      type: "website",
    },
    twitter: {
      card: "summary_large_image",
      title: "Mosaic — Agentic Equity Research Copilot",
      description: "Every claim, checked against the source.",
      images: ["/og.png"],
    },
  };
}

export default function RootLayout({
  children,
}: Readonly<{
  children: React.ReactNode;
}>) {
  return (
    <html lang="en">
      <body className={`${geistSans.variable} ${geistMono.variable}`}>
        {children}
      </body>
    </html>
  );
}

