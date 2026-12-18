import { Link } from 'react-router-dom';
import { useLanguage } from '../../contexts/LanguageContext';
import { useBackendStatus, type BackendStatus } from '../../hooks/useApi';
import { cn } from '../../utils/cn';

const DOT_STYLES: Record<BackendStatus, string> = {
  online: 'bg-success shadow-[0_0_10px_var(--success)]',
  offline: 'bg-danger',
  checking: 'bg-warning animate-pulse',
  'not-configured': 'bg-faint',
};

const LABEL_KEYS = {
  online: 'status.online',
  offline: 'status.offline',
  checking: 'status.checking',
  'not-configured': 'status.notConfigured',
} as const;

export function ConnectionPill({ compact = false }: { compact?: boolean }) {
  const { t } = useLanguage();
  const { status } = useBackendStatus();

  return (
    <Link
      to="/settings"
      title={t(LABEL_KEYS[status])}
      className={cn(
        'inline-flex h-9 items-center gap-2 rounded-lg border border-line bg-surface-2 px-2.5 text-xs font-medium text-muted transition hover:bg-surface-3 hover:text-fg',
        compact && 'size-9 justify-center px-0',
      )}
    >
      <span aria-hidden className={cn('size-1.5 rounded-full', DOT_STYLES[status])} />
      {compact ? (
        <span className="sr-only">{t(LABEL_KEYS[status])}</span>
      ) : (
        <span className="hidden sm:inline">{t(LABEL_KEYS[status])}</span>
      )}
    </Link>
  );
}
