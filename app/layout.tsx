import type { Metadata } from "next";
import "./globals.css";

export const metadata: Metadata = {
  title: "VoxGuard | AI Voice Agent Safety Intelligence",
  description:
    "An AI-powered safety, compliance, and invariant verification platform for autonomous voice agents in financial services.",
  applicationName: "VoxGuard",
  keywords: [
    "VoxGuard",
    "AI Safety",
    "Voice Agent Monitoring",
    "Financial Services",
    "AI Governance",
    "Invariant Verification",
    "Compliance Monitoring",
  ],
};

export default function RootLayout({
  children,
}: Readonly<{
  children: React.ReactNode;
}>) {
  return (
    <html lang="en">
      <body className="antialiased">
        {children}
      </body>
    </html>
  );
}