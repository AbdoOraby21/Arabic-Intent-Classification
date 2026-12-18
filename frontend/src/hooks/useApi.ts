import { useMutation, useQuery, useQueryClient } from '@tanstack/react-query';
import {
  fetchAnalytics,
  fetchExperiment,
  fetchExperiments,
  fetchHistory,
  isApiConfigured,
  predictIntent,
} from '../services/api';
import type { PredictRequest } from '../types/api';

export const queryKeys = {
  analytics: ['analytics'] as const,
  history: ['history'] as const,
  experiments: ['experiments'] as const,
  experiment: (id: string) => ['experiments', id] as const,
  backendStatus: ['backend-status'] as const,
};

const SHARED_OPTIONS = {
  staleTime: 30_000,
  refetchOnWindowFocus: false,
} as const;

export function useAnalytics() {
  return useQuery({
    queryKey: queryKeys.analytics,
    queryFn: fetchAnalytics,
    ...SHARED_OPTIONS,
  });
}

export function useHistory() {
  return useQuery({
    queryKey: queryKeys.history,
    queryFn: fetchHistory,
    ...SHARED_OPTIONS,
  });
}

export function useExperiments() {
  return useQuery({
    queryKey: queryKeys.experiments,
    queryFn: fetchExperiments,
    ...SHARED_OPTIONS,
  });
}

export function useExperiment(id: string | undefined) {
  return useQuery({
    queryKey: queryKeys.experiment(id ?? ''),
    queryFn: () => fetchExperiment(id as string),
    enabled: Boolean(id),
    staleTime: 60_000,
    refetchOnWindowFocus: false,
  });
}

export type BackendStatus = 'checking' | 'online' | 'offline' | 'not-configured';

export interface BackendStatusResult {
  status: BackendStatus;
  query: ReturnType<typeof useQuery<Awaited<ReturnType<typeof fetchExperiments>>>>;
}

export function useBackendStatus(): BackendStatusResult {
  const query = useQuery({
    queryKey: queryKeys.backendStatus,
    queryFn: fetchExperiments,
    enabled: isApiConfigured,
    retry: 1,
    staleTime: 60_000,
    refetchOnWindowFocus: false,
  });

  const status: BackendStatus = !isApiConfigured
    ? 'not-configured'
    : query.isPending
      ? 'checking'
      : query.isError
        ? 'offline'
        : 'online';

  return { status, query };
}

export function usePredict() {
  const queryClient = useQueryClient();

  return useMutation({
    mutationFn: ({ text, method }: PredictRequest) => predictIntent(text, method),
    onSuccess: () => {
      void queryClient.invalidateQueries({ queryKey: queryKeys.history });
      void queryClient.invalidateQueries({ queryKey: queryKeys.analytics });
    },
  });
}
