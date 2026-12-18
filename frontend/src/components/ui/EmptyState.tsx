import type { LucideIcon } from 'lucide-react';
import type { ReactNode } from 'react';
import { cn } from '../../utils/cn';

interface EmptyStateProps {
  icon: LucideIcon;
  title: string;
  description?: string;
  action?: ReactNode;
  className?: string;
  compact?: boolean;
}

export function EmptyState({
  icon: Icon,
  title,
  description,
  action,
  className,
  compact = false,
}: EmptyStateProps) {
  return (
    <div
      className={cn(
        'flex flex-col items-center justify-center text-center',
        compact ? 'gap-2 px-4 py-8' : 'gap-3 px-6 py-14',
        className,
      )}
    >
      <div
        className={cn(
          'flex items-center justify-center rounded-2xl border border-line bg-surface-2 text-primary',
          compact ? 'size-10' : 'size-12',
        )}
      >
        <Icon className={compact ? 'size-4.5' : 'size-5'} aria-hidden />
      </div>
      <div className="max-w-sm space-y-1">
        <p className={cn('font-medium text-fg', compact ? 'text-sm' : 'text-base')}>{title}</p>
        {description ? <p className="text-sm leading-6 text-muted">{description}</p> : null}
      </div>
      {action}
    </div>
  );
}
