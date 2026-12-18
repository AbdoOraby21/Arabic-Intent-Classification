import { ChevronDown, Search } from 'lucide-react';
import type {
  InputHTMLAttributes,
  SelectHTMLAttributes,
  TextareaHTMLAttributes,
} from 'react';
import { cn } from '../../utils/cn';

const FIELD_BASE =
  'w-full rounded-xl border border-line bg-surface-2 text-sm text-fg placeholder:text-faint transition-colors focus:border-primary/60 focus:bg-surface focus:ring-2 focus:ring-primary/20 focus:outline-none disabled:cursor-not-allowed disabled:opacity-60';

export function TextInput({ className, ...props }: InputHTMLAttributes<HTMLInputElement>) {
  return <input className={cn(FIELD_BASE, 'h-10 px-3.5', className)} {...props} />;
}

export function SearchInput({ className, ...props }: InputHTMLAttributes<HTMLInputElement>) {
  return (
    <div className={cn('relative', className)}>
      <Search
        className="pointer-events-none absolute inset-y-0 start-3 my-auto size-4 text-faint"
        aria-hidden
      />
      <input className={cn(FIELD_BASE, 'h-10 ps-9.5 pe-3.5')} type="search" {...props} />
    </div>
  );
}

export function Textarea({ className, ...props }: TextareaHTMLAttributes<HTMLTextAreaElement>) {
  return <textarea className={cn(FIELD_BASE, 'px-3.5 py-3', className)} {...props} />;
}

export function Select({ className, children, ...props }: SelectHTMLAttributes<HTMLSelectElement>) {
  return (
    <div className={cn('relative', className)}>
      <select
        className={cn(FIELD_BASE, 'h-10 cursor-pointer appearance-none px-3.5 pe-9')}
        {...props}
      >
        {children}
      </select>
      <ChevronDown
        className="pointer-events-none absolute inset-y-0 end-3 my-auto size-4 text-faint"
        aria-hidden
      />
    </div>
  );
}
