interface MetricCardProps {
  label: string;
  value: string | number;
  sublabel: string;
  accent?: "cyan" | "green" | "purple";
}

export function MetricCard({ label, value, sublabel, accent = "green" }: MetricCardProps) {
  const accentCls =
    accent === "cyan"
      ? "text-[#39b9ed]"
      : accent === "purple"
      ? "text-[#a9baff]"
      : "text-[#68d9b2]";

  return (
    <div className="rounded-xl border border-[#253544] bg-[#111b28] p-5 transition-colors hover:border-[#4aa8d0]/60">
      <div className="text-xs text-[#9aaec0]">{label}</div>
      <div className="my-2.5 text-2xl font-semibold tabular-nums text-[#edf5ff]">{value}</div>
      <div className={`text-xs ${accentCls}`}>{sublabel}</div>
    </div>
  );
}
