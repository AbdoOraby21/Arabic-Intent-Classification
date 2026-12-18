import { Cell, Pie, PieChart, ResponsiveContainer, Tooltip } from 'recharts';
import { useLanguage } from '../../contexts/LanguageContext';
import type { IntentCount } from '../../types/api';
import { formatNumber, formatPercent } from '../../utils/format';
import { colorForIndex } from '../../utils/palette';

const TOOLTIP_STYLE = {
  background: 'var(--surface-2)',
  border: '1px solid var(--line)',
  borderRadius: 12,
  color: 'var(--fg)',
  fontSize: 12,
  padding: '8px 12px',
  boxShadow: 'var(--shadow)',
} as const;

export function IntentDistributionChart({ data }: { data: IntentCount[] }) {
  const { locale } = useLanguage();
  const total = data.reduce((sum, entry) => sum + entry.count, 0);

  return (
    <div className="flex flex-col items-center gap-6 sm:flex-row">
      <div className="relative h-56 w-56 shrink-0">
        <ResponsiveContainer width="100%" height="100%">
          <PieChart>
            <Pie
              data={data}
              dataKey="count"
              nameKey="intent"
              innerRadius="64%"
              outerRadius="92%"
              paddingAngle={3}
              stroke="none"
              cornerRadius={5}
              isAnimationActive
            >
              {data.map((entry, index) => (
                <Cell key={entry.intent} fill={colorForIndex(index)} />
              ))}
            </Pie>
            <Tooltip contentStyle={TOOLTIP_STYLE} itemStyle={{ color: 'var(--fg)' }} />
          </PieChart>
        </ResponsiveContainer>
        <div className="pointer-events-none absolute inset-0 flex flex-col items-center justify-center gap-0.5">
          <span className="text-2xl font-semibold tabular-nums text-fg">
            {formatNumber(total, locale)}
          </span>
          <span className="text-[10px] tracking-wider text-faint uppercase">total</span>
        </div>
      </div>

      <ul className="w-full min-w-0 flex-1 space-y-2.5">
        {data.map((entry, index) => (
          <li key={entry.intent} className="flex items-center gap-2.5 text-sm">
            <span
              aria-hidden
              className="size-2.5 shrink-0 rounded-full"
              style={{ backgroundColor: colorForIndex(index) }}
            />
            <span className="min-w-0 flex-1 truncate text-fg-soft" title={entry.intent}>
              {entry.intent}
            </span>
            <span className="tabular-nums text-muted">{formatNumber(entry.count, locale)}</span>
            <span className="w-12 text-end text-xs tabular-nums text-faint">
              {total > 0 ? formatPercent(entry.count / total, locale) : '—'}
            </span>
          </li>
        ))}
      </ul>
    </div>
  );
}
