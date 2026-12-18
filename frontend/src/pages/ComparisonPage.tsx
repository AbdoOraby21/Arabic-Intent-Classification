import { GitCompare } from 'lucide-react';
import { useEffect, useState, type ReactNode } from 'react';
import { ConfusionMatrix } from '../components/charts/ConfusionMatrix';
import { MetricComparisonChart } from '../components/charts/MetricComparisonChart';
import { Card, CardHeader } from '../components/ui/Card';
import { EmptyState } from '../components/ui/EmptyState';
import { ErrorState } from '../components/ui/ErrorState';
import { Select } from '../components/ui/Field';
import { MethodBadge } from '../components/ui/MethodBadge';
import { PageHeader } from '../components/ui/PageHeader';
import { SegmentedControl } from '../components/ui/SegmentedControl';
import { Skeleton } from '../components/ui/Skeleton';
import { useLanguage } from '../contexts/LanguageContext';
import { useExperiment, useExperiments } from '../hooks/useApi';
import type { Experiment } from '../types/api';
import { cn } from '../utils/cn';
import { formatDate, formatNumber, formatPercent, humanizeMethod, PLACEHOLDER } from '../utils/format';
import { METRIC_FIELDS } from '../utils/metrics';

function MetaItem({ label, value }: { label: string; value: ReactNode }) {
  return (
    <div>
      <dt className="text-[10px] font-medium tracking-wider text-faint uppercase">{label}</dt>
      <dd className="mt-0.5 truncate text-sm text-fg-soft">{value}</dd>
    </div>
  );
}

function ExperimentMetaCard({ experiment, label }: { experiment?: Experiment; label: string }) {
  const { t, locale } = useLanguage();

  return (
    <Card className="p-5">
      <CardHeader title={label} description={experiment?.name} />
      {experiment ? (
        <dl className="mt-3 grid grid-cols-2 gap-3">
          <MetaItem label={t('common.method')} value={<MethodBadge method={experiment.method} />} />
          <MetaItem label={t('common.model')} value={experiment.model ?? PLACEHOLDER} />
          <MetaItem
            label={t('common.datasetSize')}
            value={formatNumber(experiment.datasetSize, locale)}
          />
          <MetaItem label={t('common.date')} value={formatDate(experiment.createdAt, locale)} />
        </dl>
      ) : (
        <p className="mt-3 text-sm text-muted">{t('comparison.missingMethod')}</p>
      )}
    </Card>
  );
}

function MetricValue({ value, best }: { value?: number; best: boolean }) {
  return (
    <span
      className={cn(
        'inline-flex w-18 items-center justify-center rounded-lg border px-2 py-1 text-xs font-medium tabular-nums',
        best
          ? 'border-success/30 bg-success-soft text-success'
          : 'border-line bg-surface-2 text-fg-soft',
      )}
    >
      {value === undefined ? PLACEHOLDER : `${(value * 100).toFixed(1)}%`}
    </span>
  );
}

export function ComparisonPage() {
  const { t, locale } = useLanguage();
  const experimentsQuery = useExperiments();
  const experiments = experimentsQuery.data ?? [];

  const [zeroId, setZeroId] = useState('');
  const [fewId, setFewId] = useState('');
  const [perClassSide, setPerClassSide] = useState<'zero' | 'few'>('zero');

  useEffect(() => {
    if (experiments.length === 0) return;
    setZeroId((current) =>
      current && experiments.some((experiment) => experiment.id === current)
        ? current
        : (experiments.find((experiment) => humanizeMethod(experiment.method) === 'zero_shot')?.id ?? ''),
    );
    setFewId((current) =>
      current && experiments.some((experiment) => experiment.id === current)
        ? current
        : (experiments.find((experiment) => humanizeMethod(experiment.method) === 'few_shot')?.id ?? ''),
    );
  }, [experiments]);

  const zeroDetail = useExperiment(zeroId || undefined);
  const fewDetail = useExperiment(fewId || undefined);
  const zero = zeroDetail.data ?? experiments.find((experiment) => experiment.id === zeroId);
  const few = fewDetail.data ?? experiments.find((experiment) => experiment.id === fewId);

  const zeroLabel = t('method.zero_shot.short');
  const fewLabel = t('method.few_shot.short');

  const metricRows = METRIC_FIELDS.map((field) => ({
    key: field.key,
    label: t(field.labelKey),
    zero: zero?.metrics?.[field.key],
    few: few?.metrics?.[field.key],
  }));
  const chartRows = metricRows
    .filter((row) => row.zero !== undefined || row.few !== undefined)
    .map((row) => ({ label: row.label, zero: row.zero, few: row.few }));

  const perClassOptions = [
    ...(zero?.perClass.length ? [{ value: 'zero', label: zeroLabel }] : []),
    ...(few?.perClass.length ? [{ value: 'few', label: fewLabel }] : []),
  ];
  const activePerClass =
    perClassSide === 'zero' ? (zero?.perClass ?? []) : (few?.perClass ?? []);

  useEffect(() => {
    if (perClassOptions.length === 0) return;
    if (!perClassOptions.some((option) => option.value === perClassSide)) {
      setPerClassSide(perClassOptions[0].value as 'zero' | 'few');
    }
  }, [perClassOptions, perClassSide]);

  return (
    <div className="space-y-6">
      <PageHeader title={t('comparison.title')} description={t('comparison.subtitle')} />

      {experimentsQuery.isPending ? (
        <div className="space-y-6">
          <Card className="grid gap-4 p-5 md:grid-cols-2">
            <Skeleton className="h-10 w-full" />
            <Skeleton className="h-10 w-full" />
          </Card>
          <div className="grid gap-4 md:grid-cols-2">
            <Skeleton className="h-56 w-full rounded-2xl" />
            <Skeleton className="h-56 w-full rounded-2xl" />
          </div>
        </div>
      ) : experimentsQuery.isError ? (
        <ErrorState error={experimentsQuery.error} onRetry={() => void experimentsQuery.refetch()} />
      ) : experiments.length === 0 ? (
        <Card>
          <EmptyState
            icon={GitCompare}
            title={t('comparison.noExperiments.title')}
            description={t('comparison.noExperiments.description')}
          />
        </Card>
      ) : (
        <>
          <Card className="grid gap-4 p-5 md:grid-cols-2">
            <label className="space-y-1.5">
              <span className="text-xs font-medium text-muted">{t('comparison.select.zero')}</span>
              <Select value={zeroId} onChange={(event) => setZeroId(event.target.value)}>
                <option value="">{t('comparison.select.none')}</option>
                {experiments.map((experiment) => (
                  <option key={experiment.id} value={experiment.id}>
                    {experiment.name}
                  </option>
                ))}
              </Select>
            </label>
            <label className="space-y-1.5">
              <span className="text-xs font-medium text-muted">{t('comparison.select.few')}</span>
              <Select value={fewId} onChange={(event) => setFewId(event.target.value)}>
                <option value="">{t('comparison.select.none')}</option>
                {experiments.map((experiment) => (
                  <option key={experiment.id} value={experiment.id}>
                    {experiment.name}
                  </option>
                ))}
              </Select>
            </label>
          </Card>

          <div className="grid gap-6 xl:grid-cols-3">
            <Card className="p-5 sm:p-6 xl:col-span-2">
              <CardHeader
                title={t('comparison.metrics.title')}
                description={t('comparison.metrics.subtitle')}
              />
              <div className="mt-5 space-y-2">
                <div className="grid grid-cols-[1fr_auto_auto] items-center gap-3 px-1 text-[10px] font-medium tracking-wider text-faint uppercase">
                  <span />
                  <span className="w-18 text-center">{zeroLabel}</span>
                  <span className="w-18 text-center">{fewLabel}</span>
                </div>
                {metricRows.map((row) => {
                  const both = row.zero !== undefined && row.few !== undefined;
                  return (
                    <div
                      key={row.key}
                      className="grid grid-cols-[1fr_auto_auto] items-center gap-3 rounded-lg px-1 py-1.5 text-sm odd:bg-surface-2/50"
                    >
                      <span className="min-w-0 truncate text-muted">{row.label}</span>
                      <MetricValue value={row.zero} best={both && (row.zero ?? 0) > (row.few ?? 0)} />
                      <MetricValue value={row.few} best={both && (row.few ?? 0) > (row.zero ?? 0)} />
                    </div>
                  );
                })}
              </div>
            </Card>

            <Card className="p-5 sm:p-6">
              <CardHeader title={t('comparison.chart.title')} />
              <div className="mt-4">
                {chartRows.length > 0 ? (
                  <MetricComparisonChart rows={chartRows} zeroLabel={zeroLabel} fewLabel={fewLabel} />
                ) : (
                  <EmptyState
                    compact
                    icon={GitCompare}
                    title={t('state.empty.title')}
                    description={t('comparison.noMetrics')}
                  />
                )}
              </div>
            </Card>
          </div>

          <div className="grid gap-4 md:grid-cols-2">
            <ExperimentMetaCard experiment={zero} label={zeroLabel} />
            <ExperimentMetaCard experiment={few} label={fewLabel} />
          </div>

          <div className="grid gap-6 lg:grid-cols-2">
            {[
              { experiment: zero, label: zeroLabel },
              { experiment: few, label: fewLabel },
            ].map(({ experiment, label }) => (
              <Card key={label} className="p-5 sm:p-6">
                <CardHeader
                  title={`${t('comparison.confusion.title')} · ${label}`}
                  description={experiment?.name}
                />
                <div className="mt-4">
                  {experiment?.confusionMatrix ? (
                    <ConfusionMatrix data={experiment.confusionMatrix} />
                  ) : (
                    <EmptyState
                      compact
                      icon={GitCompare}
                      title={t('state.empty.title')}
                      description={t('common.notProvided')}
                    />
                  )}
                </div>
              </Card>
            ))}
          </div>

          {perClassOptions.length > 0 ? (
            <Card className="p-5 sm:p-6">
              <div className="flex flex-wrap items-center justify-between gap-3">
                <CardHeader title={t('comparison.perClass.title')} />
                <SegmentedControl
                  ariaLabel={t('comparison.perClass.title')}
                  size="sm"
                  className="w-auto"
                  options={perClassOptions}
                  value={perClassSide}
                  onChange={(value) => setPerClassSide(value as 'zero' | 'few')}
                />
              </div>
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
                    {activePerClass.map((row) => (
                      <tr key={row.label}>
                        <td className="max-w-48 truncate py-2.5 pe-3 text-fg-soft" title={row.label}>
                          {row.label}
                        </td>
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
        </>
      )}
    </div>
  );
}
