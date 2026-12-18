import { useLanguage } from '../../contexts/LanguageContext';
import { Badge, type BadgeTone } from './Badge';

const TONE_BY_STATUS: Record<string, BadgeTone> = {
  completed: 'success',
  success: 'success',
  done: 'success',
  finished: 'success',
  running: 'accent',
  in_progress: 'accent',
  pending: 'warning',
  queued: 'warning',
  failed: 'danger',
  error: 'danger',
  cancelled: 'neutral',
};

const KNOWN = new Set([
  'completed',
  'running',
  'pending',
  'queued',
  'failed',
  'unknown',
]);

export function StatusBadge({ status }: { status?: string }) {
  const { t } = useLanguage();
  const normalized = (status ?? 'unknown').toLowerCase().replace(/[-\s]/g, '_');
  const known = KNOWN.has(normalized) ? normalized : 'unknown';

  return (
    <Badge tone={TONE_BY_STATUS[normalized] ?? 'neutral'}>
      {t(`experiments.status.${known}` as
        | 'experiments.status.completed'
        | 'experiments.status.running'
        | 'experiments.status.pending'
        | 'experiments.status.queued'
        | 'experiments.status.failed'
        | 'experiments.status.unknown')}
    </Badge>
  );
}
