// Keepr mark: a viewfinder frame with a check, the "keeper" of a burst.
export function Logo({ className = "" }: { className?: string }) {
  return (
    <span className={`inline-flex items-center gap-2.5 ${className}`}>
      <svg width="28" height="28" viewBox="0 0 28 28" aria-hidden className="shrink-0">
        <rect x="1" y="1" width="26" height="26" rx="8" fill="var(--accent)" />
        <path d="M7 11V8.5A1.5 1.5 0 0 1 8.5 7H11M17 7h2.5A1.5 1.5 0 0 1 21 8.5V11M21 17v2.5a1.5 1.5 0 0 1-1.5 1.5H17M11 21H8.5A1.5 1.5 0 0 1 7 19.5V17" stroke="var(--accent-ink)" strokeWidth="1.8" fill="none" strokeLinecap="round" />
        <path d="M10.5 14.2l2.3 2.3 4.7-4.8" stroke="var(--accent-ink)" strokeWidth="2" fill="none" strokeLinecap="round" strokeLinejoin="round" />
      </svg>
      <span className="text-lg font-semibold tracking-tight">Keepr</span>
    </span>
  );
}
