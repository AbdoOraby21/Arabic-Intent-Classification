import type { TranslationKey } from '../i18n/translations';
import type { MetricSet } from '../types/api';

export const METRIC_FIELDS: { key: keyof MetricSet; labelKey: TranslationKey }[] = [
  { key: 'accuracy', labelKey: 'comparison.metric.accuracy' },
  { key: 'macroPrecision', labelKey: 'comparison.metric.macroPrecision' },
  { key: 'macroRecall', labelKey: 'comparison.metric.macroRecall' },
  { key: 'macroF1', labelKey: 'comparison.metric.macroF1' },
  { key: 'weightedF1', labelKey: 'comparison.metric.weightedF1' },
];
