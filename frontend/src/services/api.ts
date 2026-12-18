import type {
  AnalyticsSummary,
  Experiment,
  HistoryResult,
  PredictMethod,
  PredictRequest,
  PredictionResult,
} from '../types/api';
import { ApiError } from './errors';
import {
  normalizeAnalytics,
  normalizeExperimentDetail,
  normalizeExperiments,
  normalizeHistory,
  normalizePrediction,
} from './normalize';

const rawBaseUrl = import.meta.env.VITE_API_BASE_URL ?? '';

export const API_BASE_URL = rawBaseUrl.trim().replace(/\/+$/, '');
export const isApiConfigured = API_BASE_URL.length > 0;

const DEFAULT_TIMEOUT_MS = 30_000;

interface RequestOptions extends RequestInit {
  timeoutMs?: number;
}

async function request<T>(path: string, options: RequestOptions = {}): Promise<T> {
  if (!isApiConfigured) {
    throw new ApiError('VITE_API_BASE_URL is not configured.', 'config');
  }

  const { timeoutMs = DEFAULT_TIMEOUT_MS, headers, ...init } = options;
  const controller = new AbortController();
  const timeout = window.setTimeout(() => controller.abort(), timeoutMs);

  try {
    const response = await fetch(`${API_BASE_URL}${path}`, {
      ...init,
      signal: controller.signal,
      headers: {
        Accept: 'application/json',
        ...(init.body ? { 'Content-Type': 'application/json' } : {}),
        ...headers,
      },
    });

    if (!response.ok) {
      let detail = '';
      try {
        const body: unknown = await response.json();
        if (body && typeof body === 'object') {
          const record = body as Record<string, unknown>;
          if (typeof record.detail === 'string') detail = record.detail;
          else if (typeof record.message === 'string') detail = record.message;
          else if (typeof record.error === 'string') detail = record.error;
        }
      } catch {
        /* response body was not JSON */
      }
      throw new ApiError(
        detail || `Request failed with status ${response.status}.`,
        'http',
        response.status,
      );
    }

    if (response.status === 204) return undefined as T;
    return (await response.json()) as T;
  } catch (error) {
    if (error instanceof ApiError) throw error;
    if (error instanceof DOMException && error.name === 'AbortError') {
      throw new ApiError('The request timed out.', 'timeout');
    }
    throw new ApiError(
      error instanceof Error ? error.message : 'Network request failed.',
      'network',
    );
  } finally {
    window.clearTimeout(timeout);
  }
}

export async function predictIntent(text: string, method: PredictMethod): Promise<PredictionResult> {
  const payload: PredictRequest = { text, method };
  const raw = await request<unknown>('/api/v1/predict', {
    method: 'POST',
    body: JSON.stringify(payload),
    timeoutMs: 90_000,
  });
  return normalizePrediction(raw);
}

export async function fetchHistory(): Promise<HistoryResult> {
  return normalizeHistory(await request<unknown>('/api/v1/history'));
}

export async function fetchAnalytics(): Promise<AnalyticsSummary> {
  return normalizeAnalytics(await request<unknown>('/api/v1/analytics'));
}

export async function fetchExperiments(): Promise<Experiment[]> {
  return normalizeExperiments(await request<unknown>('/api/v1/experiments'));
}

export async function fetchExperiment(id: string): Promise<Experiment> {
  const raw = await request<unknown>(`/api/v1/experiments/${encodeURIComponent(id)}`);
  const experiment = normalizeExperimentDetail(raw);
  if (!experiment) {
    throw new ApiError('The experiment response was empty.', 'invalid');
  }
  return experiment;
}
