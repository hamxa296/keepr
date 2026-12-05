import type { Metadata } from "next";
// Geist ships inside the `geist` package, so the font works offline (next/font/google needs the network
// at dev time and silently fell back to Arial on a laptop).
import { GeistMono } from "geist/font/mono";
import { GeistSans } from "geist/font/sans";
import "./globals.css";

export const metadata: Metadata = {
  title: "Keepr",
  description: "Pick the best photo in a burst, on your device.",
};

export default function RootLayout({ children }: LayoutProps<"/">) {
  return (
    <html
      lang="en"
      className={`${GeistSans.variable} ${GeistMono.variable} h-full antialiased`}
    >
      {/* Browser extensions (e.g. Bitdefender: bis_register, __processed_*) add attributes to <body> before
          React hydrates; this silences that one-level attribute mismatch only. */}
      <body className="min-h-full flex flex-col font-sans" suppressHydrationWarning>
        {children}
      </body>
    </html>
  );
}
