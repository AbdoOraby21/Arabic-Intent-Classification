import type {
  AnalyticsSummary,
  ClassMetrics,
  ConfusionMatrixData,
  Experiment,
  HistoryItem,
  HistoryResult,
  IntentCount,
  MetricSet,
  PredictionResult,
} from '../types/api';
import { toRatio } from '../utils/format';
import { ApiError } from './errors';

type UnknownRecord = Record<string, unknown>;

export function asRecord(value: unknown): UnknownRecord | undefined {
  return value !== null && typeof value === 'object' && !Array.isArray(value)
    ? (value as UnknownRecord)
    : undefined;
}

function pick(record: UnknownRecord, keys: string[]): unknown {
  for (const key of keys) {
    const value = record[key];
    if (value !== undefined && value !== null) return value;
  }
  return undefined;
}

function pickString(record: UnknownRecord, keys: string[]): string | undefined {
  const value = pick(record, keys);
  if (typeof value === 'string' && value.trim()) return value.trim();
  if (typeof value === 'number' && Number.isFinite(value)) return String(value);
  return undefined;
}

function pickNumber(record: UnknownRecord, keys: string[]): number | undefined {
  const value = pick(record, keys);
  if (typeof value === 'number' && Number.isFinite(value)) return value;
  if (typeof value === 'string' && value.trim() !== '') {
    const parsed = Number(value);
    if (Number.isFinite(parsed)) return parsed;
  }
  return undefined;
}

function firstArray(record: UnknownRecord, keys: string[]): unknown[] | undefined {
  for (const key of keys) {
    const value = record[key];
    if (Array.isArray(value)) return value;
  }
  return undefined;
}

function toStringArray(value: unknown): string[] {
  if (!Array.isArray(value)) return [];
  return value
    .map((entry) =>
      typeof entry === 'string' ? entry : typeof entry === 'number' ? String(entry) : '',
    )
    .filter(Boolean);
}

function pickDuration(record: UnknownRecord): number | undefined {
  const milliseconds = pickNumber(record, [
    'processing_time_ms',
    'latency_ms',
    'duration_ms',
    'elapsed_ms',
    'inference_time_ms',
    'response_time_ms',
  ]);
  if (milliseconds !== undefined) return milliseconds;

  const seconds = pickNumber(record, [
    'processing_time_seconds',
    'processing_time_s',
    'latency_seconds',
    'inference_time_seconds',
  ]);
  if (seconds !== undefined) return seconds * 1000;

  const generic = pickNumber(record, [
    'processing_time',
    'processingTime',
    'latency',
    'duration',
    'inference_time',
    'response_time',
  ]);
  if (generic === undefined) return undefined;
  return generic < 60 ? generic * 1000 : generic;
}

export function normalizePrediction(raw: unknown): PredictionResult {
  const root = asRecord(raw);
  if (!root) throw new ApiError('The predict response was not a JSON object.', 'invalid');

  const data =
    asRecord(root.data) ?? asRecord(root.result) ?? asRecord(root.prediction) ?? root;

  const intent =
    pickString(data, [
      'intent',
      'predicted_intent',
      'prediction',
      'label',
      'intent_label',
      'predicted_label',
      'category',
    ]) ??
    pickString(root, ['intent', 'predicted_intent', 'prediction', 'label']);

  if (!intent) throw new ApiError('The predict response did not include an intent.', 'invalid');

  return {
    intent,
    confidence: toRatio(
      pickNumber(data, ['confidence', 'confidence_score', 'score', 'probability', 'prob']),
    ),
    explanation:
      pickString(data, ['explanation', 'reasoning', 'rationale', 'why', 'justification']) ??
      pickString(root, ['explanation', 'reasoning', 'rationale']),
    model:
      pickString(data, ['model', 'model_name', 'model_id', 'llm']) ??
      pickString(root, ['model', 'model_name', 'model_id']),
    processingTimeMs: pickDuration(data) ?? pickDuration(root),
    raw,
  };
}

export function normalizeHistoryItem(raw: unknown, index: number): HistoryItem | undefined {
  const record = asRecord(raw);
  if (!record) return undefined;

  const text = pickString(record, ['text', 'question', 'query', 'input', 'prompt', 'user_input']) ?? '';
  const intent =
    pickString(record, ['intent', 'predicted_intent', 'prediction', 'label', 'intent_label']) ?? '';
  if (!text && !intent) return undefined;

  const idValue = pick(record, ['id', '_id', 'uuid', 'prediction_id', 'history_id']);
  const id =
    typeof idValue === 'string' || typeof idValue === 'number' ? String(idValue) : `item-${index}`;

  return {
    id,
    text,
    intent,
    method: pickString(record, [
      'method',
      'approach',
      'prompting_method',
      'prompt_method',
      'shot',
      'mode',
      'setting',
    ]),
    confidence: toRatio(
      pickNumber(record, ['confidence', 'confidence_score', 'score', 'probability']),
    ),
    model: pickString(record, ['model', 'model_name', 'model_id', 'llm']),
    createdAt: pickString(record, [
      'created_at',
      'timestamp',
      'date',
      'datetime',
      'createdAt',
      'time',
    ]),
  };
}

export function normalizeHistory(raw: unknown): HistoryResult {
  let list: unknown[] | undefined;
  let total: number | undefined;

  if (Array.isArray(raw)) {
    list = raw;
  } else {
    const record = asRecord(raw);
    if (record) {
      const inner = asRecord(record.data) ?? asRecord(record.result) ?? record;
      list =
        firstArray(inner, ['items', 'results', 'history', 'predictions', 'records', 'entries']) ??
        firstArray(record, ['items', 'results', 'history', 'predictions', 'records']) ??
        (Array.isArray(record.data) ? record.data : undefined);
      total = pickNumber(inner, ['total', 'count', 'total_count', 'total_items']) ?? pickNumber(record, ['total', 'count']);
    }
  }

  const items = (list ?? [])
    .map((entry, index) => normalizeHistoryItem(entry, index))
    .filter((entry): entry is HistoryItem => Boolean(entry));

  return { items, total };
}

function normalizeDistribution(raw: unknown): IntentCount[] {
  if (!raw) return [];

  if (Array.isArray(raw)) {
    const entries: IntentCount[] = [];
    for (const item of raw) {
      if (typeof item === 'string') {
        entries.push({ intent: item, count: 1 });
        continue;
      }
      const record = asRecord(item);
      if (!record) continue;
      const intent = pickString(record, ['intent', 'label', 'name', 'class', 'category']);
      const count = pickNumber(record, ['count', 'value', 'total', 'questions', 'n']);
      if (intent && count !== undefined) entries.push({ intent, count });
    }
    return entries;
  }

  const record = asRecord(raw);
  if (record) {
    return Object.entries(record)
      .map(([intent, value]) => ({
        intent,
        count:
          typeof value === 'number'
            ? value
            : (asRecord(value) ? pickNumber(asRecord(value)!, ['count', 'value', 'total']) : Number(value)),
      }))
      .filter((entry): entry is IntentCount => Number.isFinite(entry.count));
  }

  return [];
}

export function normalizeMetrics(raw: unknown): MetricSet | undefined {
  const record = asRecord(raw);
  if (!record) return undefined;

  const macroAvg = asRecord(pick(record, ['macro avg', 'macro_avg', 'macro']));
  const weightedAvg = asRecord(pick(record, ['weighted avg', 'weighted_avg', 'weighted']));

  const metrics: MetricSet = {
    accuracy: toRatio(pickNumber(record, ['accuracy', 'acc', 'accuracy_score'])),
    macroPrecision: toRatio(
      pickNumber(record, ['macro_precision', 'precision_macro', 'macro_avg_precision']) ??
        (macroAvg ? pickNumber(macroAvg, ['precision']) : undefined),
    ),
    macroRecall: toRatio(
      pickNumber(record, ['macro_recall', 'recall_macro', 'macro_avg_recall']) ??
        (macroAvg ? pickNumber(macroAvg, ['recall']) : undefined),
    ),
    macroF1: toRatio(
      pickNumber(record, ['macro_f1', 'f1_macro', 'macro_f1_score']) ??
        (macroAvg ? pickNumber(macroAvg, ['f1-score', 'f1']) : undefined),
    ),
    weightedF1: toRatio(
      pickNumber(record, ['weighted_f1', 'f1_weighted', 'weighted_f1_score']) ??
        (weightedAvg ? pickNumber(weightedAvg, ['f1-score', 'f1']) : undefined),
    ),
  };

  return Object.values(metrics).some((value) => value !== undefined) ? metrics : undefined;
}

export function normalizeAnalytics(raw: unknown): AnalyticsSummary {
  const root = asRecord(raw) ?? {};
  const data = asRecord(root.data) ?? asRecord(root.analytics) ?? asRecord(root.result) ?? root;

  const distribution = normalizeDistribution(
    pick(data, ['intent_distribution', 'intent_counts', 'intents', 'distribution', 'by_intent']),
  ).sort((a, b) => b.count - a.count);

  const totalAnalyzed =
    pickNumber(data, [
      'total_analyzed',
      'total_questions',
      'total_predictions',
      'total_questions_analyzed',
      'total',
    ]) ??
    (distribution.length
      ? distribution.reduce((sum, entry) => sum + entry.count, 0)
      : undefined);

  const performanceSource =
    asRecord(pick(data, ['model_performance', 'performance', 'evaluation', 'metrics'])) ?? data;

  const recentActivity = (
    firstArray(data, ['recent_activity', 'recent', 'latest', 'recent_predictions', 'latest_predictions']) ??
    []
  )
    .map((entry, index) => normalizeHistoryItem(entry, index))
    .filter((entry): entry is HistoryItem => Boolean(entry));

  return {
    totalAnalyzed,
    mostCommonIntent:
      pickString(data, ['most_common_intent', 'top_intent', 'dominant_intent']) ??
      distribution[0]?.intent,
    intentDistribution: distribution,
    modelPerformance: normalizeMetrics(performanceSource),
    recentActivity,
  };
}

export function normalizeConfusionMatrix(
  raw: unknown,
  fallbackLabels?: unknown,
): ConfusionMatrixData | undefined {
  if (!raw) return undefined;

  let matrixRaw: unknown = raw;
  let labelsRaw: unknown = fallbackLabels;

  const record = asRecord(raw);
  if (record) {
    matrixRaw = pick(record, ['matrix', 'values', 'confusion_matrix', 'cm', 'data']);
    labelsRaw = pick(record, ['labels', 'classes', 'class_labels']) ?? fallbackLabels;
  }

  const rows = Array.isArray(matrixRaw) ? matrixRaw : undefined;
  if (!rows) return undefined;

  const matrix = rows
    .map((row) =>
      Array.isArray(row)
        ? row.map((cell) => {
            const value = typeof cell === 'number' ? cell : Number(cell);
            return Number.isFinite(value) ? value : 0;
          })
        : [],
    )
    .filter((row) => row.length > 0);
  if (!matrix.length) return undefined;

  const size = Math.max(...matrix.map((row) => row.length));
  const labels = toStringArray(labelsRaw).slice(0, size);
  while (labels.length < size) labels.push(`C${labels.length + 1}`);

  return {
    labels,
    matrix: matrix.map((row) => Array.from({ length: size }, (_, index) => row[index] ?? 0)),
  };
}

export function normalizePerClass(raw: unknown): ClassMetrics[] {
  if (!raw) return [];

  if (Array.isArray(raw)) {
    return raw
      .map((entry): ClassMetrics | undefined => {
        const record = asRecord(entry);
        if (!record) return undefined;
        const label = pickString(record, ['class', 'label', 'intent', 'name', 'category']);
        if (!label) return undefined;
        return {
          label,
          precision: toRatio(pickNumber(record, ['precision'])),
          recall: toRatio(pickNumber(record, ['recall'])),
          f1: toRatio(pickNumber(record, ['f1', 'f1-score', 'f1_score'])),
          support: pickNumber(record, ['support', 'count', 'samples']),
        };
      })
      .filter((entry): entry is ClassMetrics => Boolean(entry));
  }

  const record = asRecord(raw);
  if (!record) return [];

  const skipped = new Set([
    'accuracy',
    'macro avg',
    'weighted avg',
    'micro avg',
    'macro_avg',
    'weighted_avg',
    'micro_avg',
  ]);

  return Object.entries(record)
    .filter(([label]) => !skipped.has(label.toLowerCase()))
    .map(([label, value]): ClassMetrics | undefined => {
      const metrics = asRecord(value);
      if (!metrics) return undefined;
      return {
        label,
        precision: toRatio(pickNumber(metrics, ['precision'])),
        recall: toRatio(pickNumber(metrics, ['recall'])),
        f1: toRatio(pickNumber(metrics, ['f1-score', 'f1', 'f1_score'])),
        support: pickNumber(metrics, ['support']),
      };
    })
    .filter((entry): entry is ClassMetrics => Boolean(entry));
}

export function normalizeExperiment(raw: unknown, index = 0): Experiment | undefined {
  const record = asRecord(raw);
  if (!record) return undefined;

  const idValue = pick(record, ['id', '_id', 'experiment_id', 'run_id', 'uuid']);
  const id =
    typeof idValue === 'string' || typeof idValue === 'number'
      ? String(idValue)
      : (pickString(record, ['name', 'title']) ?? `experiment-${index + 1}`);

  const metricsSource =
    asRecord(pick(record, ['metrics', 'evaluation', 'scores', 'performance'])) ??
    asRecord(pick(record, ['results'])) ??
    record;

  const metadataSource = asRecord(
    pick(record, ['metadata', 'config', 'params', 'hyperparameters', 'settings']),
  );

  return {
    id,
    name: pickString(record, ['name', 'title', 'experiment_name', 'run_name']) ?? `Experiment ${id}`,
    method:
      pickString(record, ['method', 'approach', 'prompting_method', 'prompt_method', 'shot', 'mode']) ??
      (metadataSource ? pickString(metadataSource, ['method', 'approach', 'prompting_method', 'shot']) : undefined),
    model: pickString(record, ['model', 'model_name', 'model_id', 'llm']),
    datasetSize: pickNumber(record, [
      'dataset_size',
      'num_samples',
      'samples',
      'n_samples',
      'test_size',
      'size',
    ]),
    status: pickString(record, ['status', 'state']),
    metrics: normalizeMetrics(metricsSource),
    confusionMatrix: normalizeConfusionMatrix(
      pick(record, ['confusion_matrix', 'confusionMatrix', 'cm', 'matrix']),
      pick(record, ['labels', 'classes', 'class_labels']),
    ),
    perClass: normalizePerClass(
      pick(record, [
        'per_class',
        'per_class_metrics',
        'class_report',
        'classification_report',
        'classes',
      ]),
    ),
    createdAt: pickString(record, ['created_at', 'createdAt', 'timestamp', 'date', 'started_at']),
    metadata: metadataSource,
  };
}

export function normalizeExperiments(raw: unknown): Experiment[] {
  let list: unknown[] | undefined;

  if (Array.isArray(raw)) {
    list = raw;
  } else {
    const record = asRecord(raw);
    if (record) {
      const inner = asRecord(record.data) ?? record;
      list =
        firstArray(inner, ['experiments', 'items', 'results', 'records']) ??
        (Array.isArray(record.data) ? record.data : undefined) ??
        firstArray(record, ['experiments', 'items']);
    }
  }

  return (list ?? [])
    .map((entry, index) => normalizeExperiment(entry, index))
    .filter((entry): entry is Experiment => Boolean(entry));
}

export function normalizeExperimentDetail(raw: unknown): Experiment | undefined {
  const record = asRecord(raw);
  if (!record) return undefined;
  const inner = asRecord(record.data) ?? asRecord(record.experiment) ?? record;
  return normalizeExperiment(inner);
}
