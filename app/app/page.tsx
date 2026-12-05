import Link from "next/link";

const demos = [
  { href: "/faces", title: "Face boxes", body: "MediaPipe face detection on your own photos.", day: "Day 1" },
  { href: "/onnx", title: "Hello world ONNX", body: "Pretrained MobileNet running with onnxruntime-web.", day: "Day 1" },
  { href: "/speed", title: "Browser speed test", body: "Average ms per photo over 50 photos.", day: "Day 2" },
  { href: "/rank", title: "Rank a burst", body: "Our trained scorer picks the best photo (INT8).", day: "Day 3" },
  { href: "/bursts", title: "Bursts", body: "Group a camera roll into bursts, Best badge or Not sure in each.", day: "Day 4" },
];

export default function Home() {
  return (
    <main className="mx-auto w-full max-w-5xl px-4 py-14 sm:px-8 sm:py-20">
      <h1 className="text-4xl font-semibold tracking-tight">Keepr</h1>
      <p className="mt-3 max-w-xl text-muted">
        Pick the best photo in a burst, on your device. These are the feasibility-week checks; nothing you
        pick here leaves the browser.
      </p>
      <ul className="mt-10 grid gap-4 sm:grid-cols-2 lg:grid-cols-3">
        {demos.map((d) => (
          <li key={d.href}>
            <Link href={d.href} className="card block h-full p-5 transition-colors hover:border-foreground/30">
              <span className="text-xs font-medium text-accent">{d.day}</span>
              <h2 className="mt-2 font-semibold">{d.title}</h2>
              <p className="mt-1 text-sm text-muted">{d.body}</p>
            </Link>
          </li>
        ))}
      </ul>
    </main>
  );
}
