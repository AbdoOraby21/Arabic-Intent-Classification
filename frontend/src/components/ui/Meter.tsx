import { cn } from '../../utils/cn';

interface MeterProps {
  value: number;
  label: string;
  display?: string;
  className?: string;
  tone?: 'primary' | 'accent' | 'success';
}

const TONES = {
  primary: 'from-primary to-accent',
  accent: 'from-accent to-primary',
  success: 'from-success to-accent',
} as const;

export function Meter({ value, label, display, className, tone = 'primary' }: MeterProps) {
  const clamped = Math.min(1, Math.max(0, value));
  const percentage = Math.round(clamped * 100);

  return (
    <div className={cn('space-y-1.5', className)}>
      <div className="flex items-center justify-between gap-2 text-xs">
        <span className="text-muted">{label}</span>
        <span className="font-medium tabular-nums text-fg-soft">{display ?? `${percentage}%`}</span>
      </div>
      <div
        role="progressbar"
        aria-label={label}
        aria-valuemin={0}
        aria-valuemax={100}
        aria-valuenow={percentage}
        className="h-1.5 overflow-hidden rounded-full bg-surface-3"
      >
        <div
          className={cn('h-full rounded-full bg-gradient-to-r transition-[width] duration-500', TONES[tone])}
          style={{ width: `${percentage}%` }}
        />
      </div>
    </div>
  );
}
