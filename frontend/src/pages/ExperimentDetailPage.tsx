import { ArrowLeft, ArrowRight, FlaskConical, Grid3x3, SlidersHorizontal } from 'lucide-react';
import type { ReactNode } from 'react';
import { Link, useNavigate, useParams } from 'react-router-dom';
import { ConfusionMatrix } from '../components/charts/ConfusionMatrix';
import { Button } from '../components/ui/Button';
import { Card, CardHeader } from '../components/ui/Card';
import { EmptyState } from '../components/ui/EmptyState';
import { ErrorState } from '../components/ui/ErrorState';
import { Meter } from '../components/ui/Meter';
import { MethodBadge } from '../components/ui/MethodBadge';
import { PageHeader } from '../components/ui/PageHeader';
import { Skeleton } from '../components/ui/Skeleton';
import { StatusBadge } from '../components/ui/StatusBadge';
import { useLanguage } from '../contexts/LanguageContext';
import { useExperiment } from '../hooks/useApi';
import { ApiError } from '../services/errors';
import { formatDate, formatNumber, formatPercent, PLACEHOLDER } from '../utils/format';
import { METRIC_FIELDS } from '../utils/metrics';

function metadataValue(value: unknown): string {
  if (value === null) return 'null';
  if (typeof value === 'string' || typeof value === 'number' || typeof value === 'boolean') {
    return String(value);
  }
  try {
    return JSON.stringify(value);
  } catch {
    return String(value);
  }
}

export function ExperimentDetailPage() {
  const { id } = useParams<{ id: string }>();
  const { t, locale, dir } = useLanguage();
  const navigate = useNavigate();
  const query = useExperiment(id);
  const BackIcon = dir === 'rtl' ? ArrowRight : ArrowLeft;

  const backLink = (
    <Link
      to="/experiments"
      className="inline-flex items-center gap-1.5 text-xs font-medium text-muted transition hover:text-fg"
    >
      <BackIcon className="size-3.5" aria-hidden />
      {t('experiments.backToList')}
    </Link>
  );

  if (query.isPending) {
    return (
      <div className="space-y-6">
        {backLink}
        <div className="space-y-2">
          <Skeleton className="h-7 w-64" />
          <Skeleton className="h-4 w-96 max-w-full" />
        </div>
        <div className="grid gap-4 sm:grid-cols-2 xl:grid-cols-3">
          {[0, 1, 2, 3, 4, 5].map((index) => (
            <Card key={index} className="space-y-3 p-5">
              <Skeleton className="h-3 w-20" />
              <Skeleton className="h-5 w-32" />
            </Card>
          ))}
        </div>
      </div>
    );
  }

  if (query.isError) {
    const notFound = query.error instanceof ApiError && query.error.status === 404;
    return (
      <div className="space-y-6">
        {backLink}
        {notFound ? (
          <Card>
            <EmptyState
              icon={FlaskConical}
              title={t('experiments.notFound.title')}
              description={t('experiments.notFound.description')}
              action={
                <Button size="sm" onClick={() => navigate('/experiments')}>
                  {t('experiments.backToList')}
                </Button>
              }
            />
          </Card>
        ) : (
          <ErrorState error={query.error} onRetry={() => void query.refetch()} />
        )}
      </div>
    );
  }

  const experiment = query.data;
  const metricRows = METRIC_FIELDS.filter(
    (field) => experiment.metrics?.[field.key] !== undefined,
  );
  const metadataEntries = experiment.metadata ? Object.entries(experiment.metadata) : [];

  const metaItems: { label: string; value: ReactNode }[] = [
    { label: t('common.method'), value: <MethodBadge method={experiment.method} /> },
    { label: t('common.model'), value: experiment.model ?? PLACEHOLDER },
    { label: t('common.datasetSize'), value: formatNumber(experiment.datasetSize, locale) },
    { label: t('common.status'), value: <StatusBadge status={experiment.status} /> },
    { label: t('experiments.created'), value: formatDate(experiment.createdAt, locale) },
    { label: t('common.id'), value: <span className="font-mono text-xs">{experiment.id}</span> },
  ];

  return (
    <div className="space-y-6">
      {backLink}
      <PageHeader
        title={experiment.name}
        description={t('experiments.detail.title')}
        actions={
          <div className="flex items-center gap-2">
            <MethodBadge method={experiment.method} />
            <StatusBadge status={experiment.status} />
          </div>
        }
      />

      <Card className="p-5 sm:p-6">
        <CardHeader title={t('experiments.detail.overview')} />
        <dl className="mt-4 grid gap-3 sm:grid-cols-2 lg:grid-cols-3">
          {metaItems.map((item) => (
            <div key={item.label} className="rounded-xl border border-line bg-surface-2 px-3.5 py-2.5">
              <dt className="text-[10px] font-medium tracking-wider text-faint uppercase">{item.label}</dt>
              <dd className="mt-1 truncate text-sm text-fg-soft">{item.value}</dd>
            </div>
          ))}
        </dl>
      </Card>

      <Card className="p-5 sm:p-6">
        <CardHeader title={t('experiments.detail.metrics')} />
        <div className="mt-4">
          {metricRows.length > 0 ? (
            <div className="grid gap-3 sm:grid-cols-2 xl:grid-cols-3">
              {metricRows.map((field) => (
                <div key={field.key} className="rounded-xl border border-line bg-surface-2 p-4">
                  <Meter
                    label={t(field.labelKey)}
                    value={experiment.metrics?.[field.key] ?? 0}
                    display={formatPercent(experiment.metrics?.[field.key], locale)}
                    tone={field.key === 'accuracy' ? 'success' : 'primary'}
                  />
                </div>
              ))}
            </div>
          ) : (
            <EmptyState
              compact
              icon={SlidersHorizontal}
              title={t('state.empty.title')}
              description={t('experiments.detail.noMetrics')}
            />
          )}
        </div>
      </Card>

      {experiment.confusionMatrix ? (
        <Card className="p-5 sm:p-6">
          <CardHeader
            title={t('experiments.detail.confusion')}
            description={`${t('matrix.actual')} ↓ / ${t('matrix.predicted')} →`}
          />
          <div className="mt-4">
            <ConfusionMatrix data={experiment.confusionMatrix} />
          </div>
        </Card>
      ) : (
        <Card className="p-5 sm:p-6">
          <CardHeader title={t('experiments.detail.confusion')} />
          <EmptyState
            compact
            icon={Grid3x3}
            title={t('state.empty.title')}
            description={t('common.notProvided')}
          />
        </Card>
      )}

      {experiment.perClass.length > 0 ? (
        <Card className="p-5 sm:p-6">
          <CardHeader title={t('experiments.detail.perClass')} />
          <div className="mt-4 overflow-x-auto">
            <table className="w-full text-sm">
              <thead>
                <tr className="border-b border-line text-[11px] font-medium tracking-wider text-faint uppercase">
                  <th scope="col" className="py-2.5 pe-3 text-start">{t('comparison.perClass.class')}</th>
                  <th scope="col" className="py-2.5 pe-3 text-start">{t('comparison.perClass.precision')}</th>
                  <th scope="col" className="py-2.5 pe-3 text-start">{t('comparison.perClass.recall')}</th>
                  <th scope="col" className="py-2.5 pe-3 text-start">{t('comparison.perClass.f1')}</th>
                  <th scope="col" className="py-2.5 text-start">{t('comparison.perClass.support')}</th>
                </tr>
              </thead>
              <tbody className="divide-y divide-line">
                {experiment.perClass.map((row) => (
                  <tr key={row.label}>
                    <td className="max-w-48 truncate py-2.5 pe-3 text-fg-soft" title={row.label}>{row.label}</td>
                    <td className="py-2.5 pe-3 tabular-nums text-muted">{formatPercent(row.precision, locale)}</td>
                    <td className="py-2.5 pe-3 tabular-nums text-muted">{formatPercent(row.recall, locale)}</td>
                    <td className="py-2.5 pe-3 tabular-nums text-muted">{formatPercent(row.f1, locale)}</td>
                    <td className="py-2.5 tabular-nums text-muted">{formatNumber(row.support, locale)}</td>
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
        </Card>
      ) : null}

      {metadataEntries.length > 0 ? (
        <Card className="p-5 sm:p-6">
          <CardHeader title={t('experiments.detail.metadata')} />
          <dl className="mt-3 divide-y divide-line">
            {metadataEntries.map(([key, value]) => (
              <div key={key} className="flex items-start justify-between gap-4 py-2.5 text-sm">
                <dt className="text-muted">{key}</dt>
                <dd
                  className="max-w-[60%] text-end font-mono text-xs break-words text-fg-soft"
                  dir="ltr"
                >
                  {metadataValue(value)}
                </dd>
              </div>
            ))}
          </dl>
        </Card>
      ) : null}
    </div>
  );
}
