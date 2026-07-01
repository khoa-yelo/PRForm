import "./globals.css";
import type { ReactNode } from "react";

export const metadata = {
  title: "PRForm",
  description: "Predict programmed ribosomal frameshift sites in viral genomes."
};

export default function RootLayout({ children }: { children: ReactNode }) {
  return (
    <html lang="en">
      <body>{children}</body>
    </html>
  );
}
