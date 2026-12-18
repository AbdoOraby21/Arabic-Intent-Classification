import type { LucideIcon } from 'lucide-react';
import type { ReactNode } from 'react';
import { cn } from '../../utils/cn';
import { Card } from './Card';
import { Skeleton } from './Skeleton';

interface StatCardProps {
  label: string;
  value?: ReactNode;
  hint?: string;
  icon: LucideIcon;
  loading?: boolean;
  tone?: 'primary' | 'accent' | 'success' | 'warning';
}

const TONES = {
  primary: 'border-primary/20 bg-primary-soft text-primary',
  accent: 'border-accent/20 bg-accent-soft text-accent',
  success: 'border-success/20 bg-success-soft text-success',
  warning: 'border-warning/20 bg-warning-soft text-warning',
} as const;

export function StatCard({
  label,
  value,
  hint,
  icon: Icon,
  loading = false,
  tone = 'primary',
}: StatCardProps) {
  return (
    <Card className="relative overflow-hidden p-5">
      <div
        aria-hidden
        className="pointer-events-none absolute -top-12 -end-10 size-28 rounded-full bg-primary/5 blur-2xl"
      />
      <div className="flex items-start justify-between gap-3">
        <div className="min-w-0 space-y-2">
          <p className="text-xs font-medium text-muted">{label}</p>
          {loading ? (
            <Skeleton className="h-7 w-24" />
          ) : (
            <div className="truncate text-2xl font-semibold tracking-tight text-fg">{value}</div>
          )}
          {loading ? (
            <Skeleton className="h-3 w-32" />
          ) : hint ? (
            <p className="truncate text-xs text-faint">{hint}</p>
          ) : null}
        </div>
        <div className={cn('flex size-9 shrink-0 items-center justify-center rounded-xl border', TONES[tone])}>
          <Icon className="size-4" aria-hidden />
        </div>
      </div>
    </Card>
  );
}
