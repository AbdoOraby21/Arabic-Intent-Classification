import { RefreshCw } from 'lucide-react';
import type { ReactNode } from 'react';
import { Button } from '../components/ui/Button';
import { Card, CardHeader } from '../components/ui/Card';
import { PageHeader } from '../components/ui/PageHeader';
import { useLanguage } from '../contexts/LanguageContext';
import { useTheme, type Theme } from '../contexts/ThemeContext';
import { useBackendStatus, type BackendStatus } from '../hooks/useApi';
import { API_BASE_URL, isApiConfigured } from '../services/api';
import { cn } from '../utils/cn';
import { formatDate } from '../utils/format';

function ChoiceTile({
  selected,
  onClick,
  title,
  hint,
  leading,
}: {
  selected: boolean;
  onClick: () => void;
  title: string;
  hint: string;
  leading: ReactNode;
}) {
  return (
    <button
      type="button"
      onClick={onClick}
      aria-pressed={selected}
      className={cn(
        'flex items-center gap-3 rounded-xl border p-3.5 text-start transition',
        selected
          ? 'border-primary/50 bg-primary-soft ring-1 ring-primary/30'
          : 'border-line bg-surface-2 hover:border-line-strong hover:bg-surface-3',
      )}
    >
      <span className="flex size-10 shrink-0 items-center justify-center rounded-lg border border-line bg-surface">
        {leading}
      </span>
      <span className="min-w-0 flex-1">
        <span className="block text-sm font-medium text-fg">{title}</span>
        <span className="block truncate text-xs text-muted">{hint}</span>
      </span>
      <span
        aria-hidden
        className={cn(
          'flex size-4.5 shrink-0 items-center justify-center rounded-full border transition',
          selected ? 'border-primary bg-primary' : 'border-line-strong bg-transparent',
        )}
      >
        {selected ? <span className="size-1.5 rounded-full bg-white" /> : null}
      </span>
    </button>
  );
}

function ThemePreview({ theme }: { theme: Theme }) {
  const dark = theme === 'dark';
  return (
    <span
      aria-hidden
      className={cn(
        'flex h-8 w-11 flex-col justify-center gap-1 rounded-md border p-1',
        dark ? 'border-white/10 bg-[#0a1122]' : 'border-black/10 bg-white',
      )}
    >
      <span className="h-1 w-6 rounded-full bg-gradient-to-r from-violet-500 to-sky-400" />
      <span className={cn('h-1 w-8 rounded-full', dark ? 'bg-white/25' : 'bg-slate-300')} />
      <span className={cn('h-1 w-5 rounded-full', dark ? 'bg-white/15' : 'bg-slate-200')} />
    </span>
  );
}

const STATUS_DOT: Record<BackendStatus, string> = {
  online: 'bg-success shadow-[0_0_10px_var(--success)]',
  offline: 'bg-danger',
  checking: 'bg-warning animate-pulse',
  'not-configured': 'bg-faint',
};

export function SettingsPage() {
  const { t, language, setLanguage, locale } = useLanguage();
  const { theme, setTheme } = useTheme();
  const { status, query } = useBackendStatus();

  const statusLabel: Record<BackendStatus, string> = {
    online: t('settings.connection.online'),
    offline: t('settings.connection.offline'),
    checking: t('settings.connection.checking'),
    'not-configured': t('settings.connection.notConfigured'),
  };

  return (
    <div className="space-y-6">
      <PageHeader title={t('settings.title')} description={t('settings.subtitle')} />

      <div className="grid gap-6 lg:grid-cols-2">
        <Card className="p-5 sm:p-6">
          <CardHeader
            title={t('settings.language.title')}
            description={t('settings.language.description')}
          />
          <div className="mt-4 grid gap-3 sm:grid-cols-2">
            <ChoiceTile
              selected={language === 'ar'}
              onClick={() => setLanguage('ar')}
              title={t('settings.language.ar')}
              hint={t('settings.language.arHint')}
              leading={<span className="arabic-text text-base font-semibold text-fg">ع</span>}
            />
            <ChoiceTile
              selected={language === 'en'}
              onClick={() => setLanguage('en')}
              title={t('settings.language.en')}
              hint={t('settings.language.enHint')}
              leading={<span className="text-sm font-semibold text-fg">EN</span>}
            />
          </div>
        </Card>

        <Card className="p-5 sm:p-6">
          <CardHeader
            title={t('settings.theme.title')}
            description={t('settings.theme.description')}
          />
          <div className="mt-4 grid gap-3 sm:grid-cols-2">
            <ChoiceTile
              selected={theme === 'dark'}
              onClick={() => setTheme('dark')}
              title={t('settings.theme.dark')}
              hint={t('settings.theme.darkHint')}
              leading={<ThemePreview theme="dark" />}
            />
            <ChoiceTile
              selected={theme === 'light'}
              onClick={() => setTheme('light')}
              title={t('settings.theme.light')}
              hint={t('settings.theme.lightHint')}
              leading={<ThemePreview theme="light" />}
            />
          </div>
        </Card>
      </div>

      <Card className="p-5 sm:p-6">
        <div className="flex flex-wrap items-start justify-between gap-3">
          <CardHeader
            title={t('settings.connection.title')}
            description={t('settings.connection.description')}
          />
          <Button
            variant="secondary"
            size="sm"
            onClick={() => void query.refetch()}
            disabled={!isApiConfigured || query.isFetching}
          >
            <RefreshCw className={cn('size-3.5', query.isFetching && 'animate-spin')} aria-hidden />
            {t('settings.connection.check')}
          </Button>
        </div>

        <div className="mt-4 grid gap-3 sm:grid-cols-3">
          <div className="rounded-xl border border-line bg-surface-2 px-3.5 py-3">
            <p className="text-[10px] font-medium tracking-wider text-faint uppercase">
              {t('common.status')}
            </p>
            <p className="mt-1.5 flex items-center gap-2 text-sm font-medium text-fg-soft">
              <span aria-hidden className={cn('size-2 rounded-full', STATUS_DOT[status])} />
              {statusLabel[status]}
            </p>
          </div>
          <div className="rounded-xl border border-line bg-surface-2 px-3.5 py-3">
            <p className="text-[10px] font-medium tracking-wider text-faint uppercase">
              {t('settings.connection.baseUrl')}
            </p>
            <p className="mt-1.5 truncate font-mono text-xs text-fg-soft" dir="ltr" title={API_BASE_URL}>
              {isApiConfigured ? API_BASE_URL : '—'}
            </p>
          </div>
          <div className="rounded-xl border border-line bg-surface-2 px-3.5 py-3">
            <p className="text-[10px] font-medium tracking-wider text-faint uppercase">
              {t('settings.connection.lastChecked')}
            </p>
            <p className="mt-1.5 text-sm text-fg-soft">
              {query.dataUpdatedAt
                ? formatDate(new Date(query.dataUpdatedAt).toISOString(), locale)
                : '—'}
            </p>
          </div>
        </div>

        {status !== 'online' ? (
          <div className="mt-4 rounded-xl border border-warning/25 bg-warning-soft px-3.5 py-3">
            <p className="text-xs leading-6 text-fg-soft">{t('settings.connection.hint')}</p>
            {query.error instanceof Error ? (
              <p className="mt-1 truncate font-mono text-[11px] text-faint" dir="ltr">
                {query.error.message}
              </p>
            ) : null}
          </div>
        ) : null}
      </Card>

      <Card className="p-5 sm:p-6">
        <CardHeader title={t('settings.about.title')} />
        <div className="mt-3 space-y-2 text-sm leading-7 text-muted">
          <p className="font-medium text-fg">
            {t('app.name')} · <span className="font-normal text-faint">{t('app.version')}</span>
          </p>
          <p>{t('app.description')}</p>
          <p className="font-mono text-[11px] text-faint">React · TypeScript · Vite · Tailwind CSS</p>
        </div>
      </Card>
    </div>
  );
}
