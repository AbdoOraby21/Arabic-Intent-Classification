import { cn } from '../../utils/cn';
import { colorForLabel } from '../../utils/palette';

interface IntentBadgeProps {
  intent: string;
  className?: string;
  size?: 'sm' | 'md';
  withDot?: boolean;
}

export function IntentBadge({ intent, className, size = 'sm', withDot = true }: IntentBadgeProps) {
  return (
    <span
      className={cn(
        'inline-flex max-w-full items-center gap-1.5 rounded-full border border-line bg-surface-2 font-medium text-fg-soft',
        size === 'sm' ? 'px-2.5 py-0.5 text-xs' : 'px-3 py-1 text-sm',
        className,
      )}
      title={intent}
    >
      {withDot ? (
        <span
          aria-hidden
          className="size-1.5 shrink-0 rounded-full"
          style={{ backgroundColor: colorForLabel(intent) }}
        />
      ) : null}
      <span className="truncate">{intent}</span>
    </span>
  );
}
