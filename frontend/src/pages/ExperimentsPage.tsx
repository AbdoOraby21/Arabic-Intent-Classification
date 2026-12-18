import { ArrowUpRight, FlaskConical } from 'lucide-react';
import { Link } from 'react-router-dom';
import { Badge } from '../components/ui/Badge';
import { Card } from '../components/ui/Card';
import { EmptyState } from '../components/ui/EmptyState';
import { ErrorState } from '../components/ui/ErrorState';
import { MethodBadge } from '../components/ui/MethodBadge';
import { PageHeader } from '../components/ui/PageHeader';
import { Skeleton } from '../components/ui/Skeleton';
import { StatusBadge } from '../components/ui/StatusBadge';
import { useLanguage } from '../contexts/LanguageContext';
import { useExperiments } from '../hooks/useApi';
import { formatDate, formatNumber, formatPercent } from '../utils/format';

export function ExperimentsPage() {
  const { t, locale } = useLanguage();
  const query = useExperiments();

  return (
    <div className="space-y-6">
      <PageHeader title={t('experiments.title')} description={t('experiments.subtitle')} />

      {query.isPending ? (
        <div className="grid gap-4 sm:grid-cols-2 xl:grid-cols-3">
          {[0, 1, 2, 3, 4, 5].map((index) => (
            <Card key={index} className="space-y-4 p-5">
              <div className="flex items-center justify-between">
                <Skeleton className="size-9 rounded-xl" />
                <Skeleton className="h-5 w-20 rounded-full" />
              </div>
              <Skeleton className="h-4 w-40" />
              <Skeleton className="h-3 w-full" />
              <Skeleton className="h-10 w-full" />
            </Card>
          ))}
        </div>
      ) : query.isError ? (
        <ErrorState error={query.error} onRetry={() => void query.refetch()} />
      ) : query.data.length === 0 ? (
        <Card>
          <EmptyState
            icon={FlaskConical}
            title={t('experiments.empty.title')}
            description={t('experiments.empty.description')}
          />
        </Card>
      ) : (
        <div className="grid gap-4 sm:grid-cols-2 xl:grid-cols-3">
          {query.data.map((experiment) => (
            <Link
              key={experiment.id}
              to={`/experiments/${encodeURIComponent(experiment.id)}`}
              className="group rounded-2xl"
            >
              <Card className="flex h-full flex-col gap-4 p-5 transition group-hover:border-primary/40 group-hover:bg-surface group-focus-visible:ring-2 group-focus-visible:ring-accent">
                <div className="flex items-start justify-between gap-2">
                  <div className="flex size-9 items-center justify-center rounded-xl border border-primary/20 bg-primary-soft text-primary">
                    <FlaskConical className="size-4" aria-hidden />
                  </div>
                  <StatusBadge status={experiment.status} />
                </div>

                <div className="min-w-0 space-y-2">
                  <h2 className="truncate text-sm font-semibold text-fg" title={experiment.name}>
                    {experiment.name}
                  </h2>
                  <div className="flex flex-wrap items-center gap-1.5">
                    <MethodBadge method={experiment.method} />
                    {experiment.model ? (
                      <Badge tone="neutral" className="max-w-full truncate" title={experiment.model}>
                        {experiment.model}
                      </Badge>
                    ) : null}
                  </div>
                </div>

                <dl className="grid grid-cols-3 gap-2 border-t border-line pt-3.5 text-xs">
                  <div>
                    <dt className="text-faint">{t('experiments.card.accuracy')}</dt>
                    <dd className="mt-0.5 font-medium tabular-nums text-fg-soft">
                      {formatPercent(experiment.metrics?.accuracy, locale)}
                    </dd>
                  </div>
                  <div>
                    <dt className="text-faint">{t('experiments.card.macroF1')}</dt>
                    <dd className="mt-0.5 font-medium tabular-nums text-fg-soft">
                      {formatPercent(experiment.metrics?.macroF1, locale)}
                    </dd>
                  </div>
                  <div>
                    <dt className="text-faint">{t('common.datasetSize')}</dt>
                    <dd className="mt-0.5 font-medium tabular-nums text-fg-soft">
                      {formatNumber(experiment.datasetSize, locale)}
                    </dd>
                  </div>
                </dl>

                <div className="mt-auto flex items-center justify-between gap-2 text-[11px] text-faint">
                  <span>{formatDate(experiment.createdAt, locale)}</span>
                  <span className="inline-flex items-center gap-1 text-primary opacity-80 transition group-hover:opacity-100">
                    {t('common.viewDetails')}
                    <ArrowUpRight className="size-3" aria-hidden />
                  </span>
                </div>
              </Card>
            </Link>
          ))}
        </div>
      )}
    </div>
  );
}
