import {
  Bar,
  BarChart,
  CartesianGrid,
  Legend,
  ResponsiveContainer,
  Tooltip,
  XAxis,
  YAxis,
} from 'recharts';
import { useLanguage } from '../../contexts/LanguageContext';
import { formatPercent } from '../../utils/format';

export interface ComparisonRow {
  label: string;
  zero?: number;
  few?: number;
}

const TOOLTIP_STYLE = {
  background: 'var(--surface-2)',
  border: '1px solid var(--line)',
  borderRadius: 12,
  color: 'var(--fg)',
  fontSize: 12,
  padding: '8px 12px',
  boxShadow: 'var(--shadow)',
} as const;

interface MetricComparisonChartProps {
  rows: ComparisonRow[];
  zeroLabel: string;
  fewLabel: string;
}

export function MetricComparisonChart({ rows, zeroLabel, fewLabel }: MetricComparisonChartProps) {
  const { locale } = useLanguage();

  return (
    <div className="h-72 w-full" dir="ltr">
      <ResponsiveContainer width="100%" height="100%">
        <BarChart data={rows} layout="vertical" margin={{ top: 4, right: 16, bottom: 4, left: 8 }} barGap={4}>
          <CartesianGrid stroke="var(--line)" horizontal={false} strokeDasharray="3 3" />
          <XAxis
            type="number"
            domain={[0, 1]}
            tick={{ fontSize: 10, fill: 'var(--muted)' }}
            tickFormatter={(value) => formatPercent(Number(value), locale)}
            axisLine={false}
            tickLine={false}
          />
          <YAxis
            type="category"
            dataKey="label"
            width={130}
            tick={{ fontSize: 11, fill: 'var(--muted)' }}
            axisLine={false}
            tickLine={false}
          />
          <Tooltip
            contentStyle={TOOLTIP_STYLE}
            cursor={{ fill: 'var(--primary-soft)' }}
            formatter={(value) => formatPercent(Number(value), locale)}
          />
          <Legend
            wrapperStyle={{ fontSize: 12, color: 'var(--muted)' }}
            iconType="circle"
            iconSize={8}
          />
          <Bar dataKey="zero" name={zeroLabel} fill="var(--primary)" radius={[0, 6, 6, 0]} maxBarSize={16} />
          <Bar dataKey="few" name={fewLabel} fill="var(--accent)" radius={[0, 6, 6, 0]} maxBarSize={16} />
        </BarChart>
      </ResponsiveContainer>
    </div>
  );
}
