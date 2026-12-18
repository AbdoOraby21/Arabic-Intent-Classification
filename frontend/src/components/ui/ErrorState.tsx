import { Plug, ServerCrash, TimerOff, WifiOff } from 'lucide-react';
import { useLanguage } from '../../contexts/LanguageContext';
import { ApiError } from '../../services/errors';
import { cn } from '../../utils/cn';
import { Button } from './Button';

interface ErrorInfo {
  title: string;
  description: string;
  icon: typeof WifiOff;
  technical?: string;
}

function useErrorInfo(error: unknown): ErrorInfo {
  const { t } = useLanguage();

  if (error instanceof ApiError) {
    switch (error.code) {
      case 'config':
        return {
          title: t('state.connection.notConfiguredTitle'),
          description: t('state.connection.notConfiguredDescription'),
          icon: Plug,
        };
      case 'http':
        return {
          title: t('state.connection.title'),
          description: error.status
            ? t('state.connection.http', { status: error.status })
            : error.message,
          icon: ServerCrash,
          technical: error.message,
        };
      case 'timeout':
        return {
          title: t('state.connection.title'),
          description: t('state.connection.timeout'),
          icon: TimerOff,
        };
      case 'invalid':
        return {
          title: t('state.invalid.title'),
          description: t('state.invalid.description'),
          icon: ServerCrash,
          technical: error.message,
        };
      default:
        return {
          title: t('state.connection.title'),
          description: t('state.connection.description'),
          icon: WifiOff,
        };
    }
  }

  return {
    title: t('state.connection.title'),
    description: t('state.connection.description'),
    icon: WifiOff,
    technical: error instanceof Error ? error.message : undefined,
  };
}

interface ErrorStateProps {
  error: unknown;
  onRetry?: () => void;
  compact?: boolean;
  className?: string;
}

export function ErrorState({ error, onRetry, compact = false, className }: ErrorStateProps) {
  const { t } = useLanguage();
  const info = useErrorInfo(error);
  const Icon = info.icon;

  return (
    <div
      role="alert"
      className={cn(
        'flex flex-col items-center justify-center rounded-2xl border border-danger/20 bg-danger-soft/40 text-center',
        compact ? 'gap-2 px-4 py-8' : 'gap-3 px-6 py-14',
        className,
      )}
    >
      <div className="flex size-11 items-center justify-center rounded-2xl border border-danger/25 bg-surface text-danger">
        <Icon className="size-5" aria-hidden />
      </div>
      <div className="max-w-md space-y-1.5">
        <p className="font-medium text-fg">{info.title}</p>
        <p className="text-sm leading-6 text-muted">{info.description}</p>
        {info.technical && info.technical !== info.description ? (
          <p
            dir="ltr"
            className="mx-auto max-w-full truncate rounded-md bg-surface-2 px-2 py-1 font-mono text-[11px] text-faint"
            title={info.technical}
          >
            {info.technical}
          </p>
        ) : null}
      </div>
      {onRetry ? (
        <Button variant="secondary" size="sm" onClick={onRetry}>
          {t('common.retry')}
        </Button>
      ) : null}
    </div>
  );
}
