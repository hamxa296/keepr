import Link from "next/link";
import type { ReactNode } from "react";

export function PageShell({
  title,
  lede,
  status,
  children,
}: {
  title: string;
  lede: string;
  status?: string;
  children: ReactNode;
}) {
  return (
    <main className="mx-auto w-full max-w-5xl px-4 py-10 sm:px-8 sm:py-14">
      <Link href="/lab" className="text-sm text-muted hover:text-foreground">
        ← Lab
      </Link>
      <h1 className="mt-4 text-3xl font-semibold tracking-tight">{title}</h1>
      <p className="mt-2 max-w-2xl text-muted">{lede}</p>
      {status && (
        <p role="status" id="status" className="mt-6 text-sm">
          {status}
        </p>
      )}
      <div className="mt-6">{children}</div>
    </main>
  );
}
