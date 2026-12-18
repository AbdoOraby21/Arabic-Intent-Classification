import type { LucideIcon } from 'lucide-react';
import { cn } from '../../utils/cn';

export interface SegmentedOption {
  value: string;
  label: string;
  icon?: LucideIcon;
  hint?: string;
}

interface SegmentedControlProps {
  options: SegmentedOption[];
  value: string;
  onChange: (value: string) => void;
  ariaLabel: string;
  size?: 'sm' | 'md';
  className?: string;
}

export function SegmentedControl({
  options,
  value,
  onChange,
  ariaLabel,
  size = 'md',
  className,
}: SegmentedControlProps) {
  return (
    <div
      role="radiogroup"
      aria-label={ariaLabel}
      className={cn(
        'inline-flex w-full items-stretch rounded-xl border border-line bg-surface-2 p-1',
        className,
      )}
    >
      {options.map((option) => {
        const active = option.value === value;
        const Icon = option.icon;
        return (
          <button
            key={option.value}
            type="button"
            role="radio"
            aria-checked={active}
            onClick={() => onChange(option.value)}
            className={cn(
              'flex flex-1 flex-col items-center justify-center gap-0.5 rounded-lg font-medium transition-all duration-150',
              size === 'md' ? 'min-h-11 px-3 py-2 text-sm' : 'h-8 px-2.5 text-xs',
              active
                ? 'bg-surface text-fg shadow-sm ring-1 ring-line'
                : 'text-muted hover:text-fg',
            )}
          >
            <span className="flex items-center gap-1.5">
              {Icon ? <Icon className={size === 'md' ? 'size-4' : 'size-3.5'} aria-hidden /> : null}
              {option.label}
            </span>
            {option.hint ? (
              <span className="text-[11px] font-normal text-faint">{option.hint}</span>
            ) : null}
          </button>
        );
      })}
    </div>
  );
}
