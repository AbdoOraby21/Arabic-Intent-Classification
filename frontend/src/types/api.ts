export type PredictMethod = 'zero_shot' | 'few_shot';

export interface PredictRequest {
  text: string;
  method: PredictMethod;
}

export interface PredictionResult {
  intent: string;
  confidence?: number;
  explanation?: string;
  model?: string;
  processingTimeMs?: number;
  raw: unknown;
}

export interface HistoryItem {
  id: string;
  text: string;
  intent: string;
  method?: string;
  confidence?: number;
  model?: string;
  createdAt?: string;
}

export interface HistoryResult {
  items: HistoryItem[];
  total?: number;
}

export interface IntentCount {
  intent: string;
  count: number;
}

export interface MetricSet {
  accuracy?: number;
  macroPrecision?: number;
  macroRecall?: number;
  macroF1?: number;
  weightedF1?: number;
}

export interface AnalyticsSummary {
  totalAnalyzed?: number;
  mostCommonIntent?: string;
  intentDistribution: IntentCount[];
  modelPerformance?: MetricSet;
  recentActivity: HistoryItem[];
}

export interface ClassMetrics {
  label: string;
  precision?: number;
  recall?: number;
  f1?: number;
  support?: number;
}

export interface ConfusionMatrixData {
  labels: string[];
  matrix: number[][];
}

export interface Experiment {
  id: string;
  name: string;
  method?: string;
  model?: string;
  datasetSize?: number;
  status?: string;
  metrics?: MetricSet;
  confusionMatrix?: ConfusionMatrixData;
  perClass: ClassMetrics[];
  createdAt?: string;
  metadata?: Record<string, unknown>;
}
