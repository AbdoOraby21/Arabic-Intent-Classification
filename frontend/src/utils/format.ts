import type { PredictMethod } from '../types/api';

export const PLACEHOLDER = '—';

export function toRatio(value: number | undefined): number | undefined {
  if (value === undefined || Number.isNaN(value)) return undefined;
  const ratio = value > 1.5 ? value / 100 : value;
  return Math.min(1, Math.max(0, ratio));
}

export function formatPercent(value: number | undefined, locale = 'en'): string {
  const ratio = toRatio(value);
  if (ratio === undefined) return PLACEHOLDER;
  return new Intl.NumberFormat(locale, {
    style: 'percent',
    maximumFractionDigits: 1,
  }).format(ratio);
}

export function formatNumber(value: number | undefined, locale = 'en'): string {
  if (value === undefined || Number.isNaN(value)) return PLACEHOLDER;
  return new Intl.NumberFormat(locale).format(value);
}

export function formatDate(value: string | undefined, locale = 'en'): string {
  if (!value) return PLACEHOLDER;
  const date = new Date(value);
  if (Number.isNaN(date.getTime())) return value;
  return new Intl.DateTimeFormat(locale, {
    dateStyle: 'medium',
    timeStyle: 'short',
  }).format(date);
}

export function formatDuration(ms: number | undefined): string {
  if (ms === undefined || Number.isNaN(ms)) return PLACEHOLDER;
  if (ms < 1000) return `${Math.round(ms)} ms`;
  return `${(ms / 1000).toFixed(ms < 10000 ? 2 : 1)} s`;
}

export function humanizeMethod(method: string | undefined): PredictMethod | undefined {
  if (!method) return undefined;
  const value = method.toLowerCase().replace(/[-\s]/g, '_');
  if (/zero|0_?shot/.test(value)) return 'zero_shot';
  if (/few|n_?shot|3_?shot|5_?shot/.test(value)) return 'few_shot';
  return undefined;
}

export function humanizeLabel(value: string | undefined): string {
  if (!value) return PLACEHOLDER;
  return value.replace(/[_-]+/g, ' ').replace(/\b\w/g, (letter) => letter.toUpperCase());
}

export function truncate(value: string, max = 120): string {
  return value.length > max ? `${value.slice(0, max - 1)}…` : value;
}

export function uniqueIntents(items: { intent: string }[]): string[] {
  return [...new Set(items.map((item) => item.intent).filter(Boolean))].sort((a, b) =>
    a.localeCompare(b),
  );
}
