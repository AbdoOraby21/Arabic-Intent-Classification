import {
  ArrowUpRight,
  Gauge,
  History,
  MessagesSquare,
  PieChart,
  RefreshCw,
  Shapes,
  Target,
} from 'lucide-react';
import { Link } from 'react-router-dom';
import { IntentDistributionChart } from '../components/charts/IntentDistributionChart';
import { Button } from '../components/ui/Button';
import { Card, CardHeader } from '../components/ui/Card';
import { EmptyState } from '../components/ui/EmptyState';
import { ErrorState } from '../components/ui/ErrorState';
import { IntentBadge } from '../components/ui/IntentBadge';
import { Meter } from '../components/ui/Meter';
import { PageHeader } from '../components/ui/PageHeader';
import { Skeleton } from '../components/ui/Skeleton';
import { StatCard } from '../components/ui/StatCard';
import { useLanguage } from '../contexts/LanguageContext';
import { useAnalytics, useHistory } from '../hooks/useApi';
import type { TranslationKey } from '../i18n/translations';
import type { HistoryItem, MetricSet } from '../types/api';
import { cn } from '../utils/cn';
import { formatDate, formatNumber, formatPercent, PLACEHOLDER } from '../utils/format';

const PERFORMANCE_ROWS: { key: keyof MetricSet; labelKey: TranslationKey }[] = [
  { key: 'accuracy', labelKey: 'dashboard.performance.accuracy' },
  { key: 'macroPrecision', labelKey: 'dashboard.performance.macroPrecision' },
  { key: 'macroRecall', labelKey: 'dashboard.performance.macroRecall' },
  { key: 'macroF1', labelKey: 'dashboard.performance.macroF1' },
  { key: 'weightedF1', labelKey: 'dashboard.performance.weightedF1' },
];

function RecentRow({ item, locale }: { item: HistoryItem; locale: string }) {
  return (
    <li className="flex items-center gap-3 py-3">
      <IntentBadge intent={item.intent} className="shrink-0" />
      <p className="min-w-0 flex-1 truncate text-sm text-fg-soft" dir="auto" title={item.text}>
        {item.text || PLACEHOLDER}
      </p>
      <time className="hidden shrink-0 text-xs text-faint sm:block">
        {formatDate(item.createdAt, locale)}
      </time>
    </li>
  );
}

export function DashboardPage() {
  const { t, locale } = useLanguage();
  const analytics = useAnalytics();
  const history = useHistory();

  const refresh = () => {
    void analytics.refetch();
    void history.refetch();
  };

  const header = (
    <PageHeader
      title={t('dashboard.title')}
      description={t('dashboard.subtitle')}
      actions={
        <Button
          variant="secondary"
          size="sm"
          onClick={refresh}
          disabled={analytics.isFetching || history.isFetching}
        >
          <RefreshCw
            className={cn('size-3.5', (analytics.isFetching || history.isFetching) && 'animate-spin')}
            aria-hidden
          />
          {t('common.refresh')}
        </Button>
      }
    />
  );

  if (analytics.isPending) {
    return (
      <div className="space-y-6">
        {header}
        <div className="grid gap-4 sm:grid-cols-2 xl:grid-cols-4">
          {[0, 1, 2, 3].map((index) => (
            <Card key={index} className="p-5">
              <Skeleton className="h-3 w-24" />
              <Skeleton className="mt-3 h-7 w-20" />
              <Skeleton className="mt-3 h-3 w-28" />
            </Card>
          ))}
        </div>
        <div className="grid gap-6 xl:grid-cols-3">
          <Card className="p-6 xl:col-span-2">
            <Skeleton className="h-4 w-32" />
            <Skeleton className="mt-6 h-56 w-full" />
          </Card>
          <Card className="p-6">
            <Skeleton className="h-4 w-32" />
            <div className="mt-6 space-y-4">
              {[0, 1, 2, 3].map((index) => (
                <div key={index} className="space-y-2">
                  <Skeleton className="h-3 w-full" />
                  <Skeleton className="h-1.5 w-full" />
                </div>
              ))}
            </div>
          </Card>
        </div>
      </div>
    );
  }

  if (analytics.isError) {
    return (
      <div className="space-y-6">
        {header}
        <ErrorState error={analytics.error} onRetry={refresh} />
      </div>
    );
  }

  const data = analytics.data;
  const recent =
    data.recentActivity.length > 0 ? data.recentActivity : (history.data?.items ?? []).slice(0, 6);
  const topEntry = data.intentDistribution.find((entry) => entry.intent === data.mostCommonIntent);
  const performance = data.modelPerformance;
  const performanceRows = PERFORMANCE_ROWS.filter(
    (row) => performance?.[row.key] !== undefined,
  );

  return (
    <div className="space-y-6">
      {header}

      <div className="grid gap-4 sm:grid-cols-2 xl:grid-cols-4">
        <StatCard
          label={t('dashboard.stat.total')}
          value={formatNumber(data.totalAnalyzed, locale)}
          icon={MessagesSquare}
        />
        <StatCard
          label={t('dashboard.stat.topIntent')}
          value={data.mostCommonIntent ?? PLACEHOLDER}
          hint={
            topEntry && data.totalAnalyzed
              ? formatPercent(topEntry.count / data.totalAnalyzed, locale)
              : undefined
          }
          icon={Target}
          tone="accent"
        />
        <StatCard
          label={t('dashboard.stat.intents')}
          value={formatNumber(data.intentDistribution.length, locale)}
          icon={Shapes}
          tone="success"
        />
        <StatCard
          label={t('dashboard.stat.accuracy')}
          value={formatPercent(performance?.accuracy, locale)}
          hint={performance?.accuracy === undefined ? t('common.notProvided') : undefined}
          icon={Gauge}
          tone="warning"
        />
      </div>

      <div className="grid gap-6 xl:grid-cols-3">
        <Card className="p-5 sm:p-6 xl:col-span-2">
          <CardHeader
            title={t('dashboard.distribution.title')}
            description={t('dashboard.distribution.subtitle')}
          />
          <div className="mt-6">
            {data.intentDistribution.length > 0 ? (
              <IntentDistributionChart data={data.intentDistribution} />
            ) : (
              <EmptyState
                compact
                icon={PieChart}
                title={t('state.empty.title')}
                description={t('dashboard.distribution.empty')}
              />
            )}
          </div>
        </Card>

        <Card className="p-5 sm:p-6">
          <CardHeader title={t('dashboard.performance.title')} />
          <div className="mt-6">
            {performance && performanceRows.length > 0 ? (
              <div className="space-y-4">
                {performanceRows.map((row, index) => (
                  <Meter
                    key={row.key}
                    label={t(row.labelKey)}
                    value={performance[row.key] ?? 0}
                    tone={index === 0 ? 'success' : 'primary'}
                  />
                ))}
              </div>
            ) : (
              <EmptyState
                compact
                icon={Gauge}
                title={t('state.empty.title')}
                description={t('dashboard.performance.empty')}
              />
            )}
          </div>
        </Card>
      </div>

      <Card className="p-5 sm:p-6">
        <CardHeader
          title={t('dashboard.recent.title')}
          action={
            <Link
              to="/history"
              className="inline-flex items-center gap-1 text-xs font-medium text-primary transition hover:text-accent"
            >
              {t('dashboard.recent.viewAll')}
              <ArrowUpRight className="size-3.5" aria-hidden />
            </Link>
          }
        />
        <div className="mt-3">
          {recent.length > 0 ? (
            <ul className="divide-y divide-line">
              {recent.slice(0, 6).map((item, index) => (
                <RecentRow key={`${item.id}-${index}`} item={item} locale={locale} />
              ))}
            </ul>
          ) : history.isPending ? (
            <div className="space-y-4 py-3">
              {[0, 1, 2].map((index) => (
                <div key={index} className="flex items-center gap-3">
                  <Skeleton className="h-6 w-24 rounded-full" />
                  <Skeleton className="h-4 flex-1" />
                </div>
              ))}
            </div>
          ) : history.isError ? (
            <div className="flex flex-wrap items-center justify-between gap-3 rounded-xl border border-danger/20 bg-danger-soft/40 px-3 py-2.5 text-xs text-muted">
              <span>{t('state.connection.title')}</span>
              <Button variant="ghost" size="sm" onClick={() => void history.refetch()}>
                {t('common.retry')}
              </Button>
            </div>
          ) : (
            <EmptyState compact icon={History} title={t('dashboard.recent.empty')} />
          )}
        </div>
      </Card>
    </div>
  );
}
