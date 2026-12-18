import { AnimatePresence, motion } from 'framer-motion';
import { BrainCircuit, Layers, Sparkles, Wand2 } from 'lucide-react';
import { useRef, useState } from 'react';
import { Button } from '../components/ui/Button';
import { Card } from '../components/ui/Card';
import { CopyButton } from '../components/ui/CopyButton';
import { EmptyState } from '../components/ui/EmptyState';
import { ErrorState } from '../components/ui/ErrorState';
import { Meter } from '../components/ui/Meter';
import { MethodBadge } from '../components/ui/MethodBadge';
import { PageHeader } from '../components/ui/PageHeader';
import { SegmentedControl, type SegmentedOption } from '../components/ui/SegmentedControl';
import { SkeletonText } from '../components/ui/Skeleton';
import { useLanguage } from '../contexts/LanguageContext';
import { useToast } from '../contexts/ToastContext';
import { usePredict } from '../hooks/useApi';
import type { PredictMethod, PredictionResult } from '../types/api';
import { cn } from '../utils/cn';
import { formatDuration, formatPercent } from '../utils/format';

const MAX_CHARS = 2000;

const EXAMPLES = [
  'ما هي ساعات عمل المتجر يوم الجمعة؟',
  'كيف أستعيد منتجًا اشتريته منذ أسبوع؟',
  'أريد معرفة رصيد باقتي الحالية.',
];

function ResultView({ data, method }: { data: PredictionResult; method?: PredictMethod }) {
  const { t, locale } = useLanguage();

  return (
    <motion.div
      initial={{ opacity: 0, y: 10 }}
      animate={{ opacity: 1, y: 0 }}
      exit={{ opacity: 0, y: -6 }}
      transition={{ duration: 0.22 }}
      className="space-y-5"
    >
      <div className="flex flex-wrap items-center justify-between gap-2">
        <MethodBadge method={method} />
      </div>

      <div className="space-y-1.5">
        <p className="text-[11px] font-medium tracking-wider text-faint uppercase">
          {t('playground.result.intent')}
        </p>
        <p className="text-2xl leading-tight font-semibold break-words text-fg" dir="auto">
          {data.intent}
        </p>
      </div>

      {data.confidence !== undefined ? (
        <Meter
          label={t('playground.result.confidence')}
          value={data.confidence}
          display={formatPercent(data.confidence, locale)}
          tone="success"
        />
      ) : null}

      <div className="space-y-1.5">
        <p className="text-[11px] font-medium tracking-wider text-faint uppercase">
          {t('playground.result.explanation')}
        </p>
        {data.explanation ? (
          <p
            dir="auto"
            className="rounded-xl border border-line bg-surface-2 px-3.5 py-3 text-sm leading-6 text-fg-soft"
          >
            {data.explanation}
          </p>
        ) : (
          <p className="text-sm text-muted">{t('playground.result.noExplanation')}</p>
        )}
      </div>

      <div className="grid gap-3 sm:grid-cols-2">
        <div className="rounded-xl border border-line bg-surface-2 px-3.5 py-2.5">
          <p className="text-[10px] font-medium tracking-wider text-faint uppercase">
            {t('playground.result.model')}
          </p>
          <p className="mt-1 truncate text-sm text-fg-soft" dir="auto">
            {data.model ?? t('common.notProvided')}
          </p>
        </div>
        <div className="rounded-xl border border-line bg-surface-2 px-3.5 py-2.5">
          <p className="text-[10px] font-medium tracking-wider text-faint uppercase">
            {t('playground.result.time')}
          </p>
          <p className="mt-1 text-sm tabular-nums text-fg-soft">
            {data.processingTimeMs !== undefined
              ? formatDuration(data.processingTimeMs)
              : t('common.notProvided')}
          </p>
        </div>
      </div>
    </motion.div>
  );
}

function AnalyzingState() {
  const { t } = useLanguage();
  return (
    <motion.div
      initial={{ opacity: 0 }}
      animate={{ opacity: 1 }}
      exit={{ opacity: 0 }}
      className="flex flex-col items-center gap-5 py-10 text-center"
    >
      <div className="relative flex size-16 items-center justify-center">
        <span className="absolute inset-0 animate-ping rounded-full bg-primary/15" />
        <span className="absolute inset-2 rounded-full bg-primary/20 blur-md" />
        <Sparkles className="relative size-6 text-primary" aria-hidden />
      </div>
      <p className="text-sm font-medium text-fg-soft">{t('playground.analyzing')}</p>
      <div className="w-full max-w-xs">
        <SkeletonText lines={3} />
      </div>
    </motion.div>
  );
}

export function PlaygroundPage() {
  const { t, locale } = useLanguage();
  const { pushToast } = useToast();
  const [text, setText] = useState('');
  const [method, setMethod] = useState<PredictMethod>('zero_shot');
  const textareaRef = useRef<HTMLTextAreaElement>(null);
  const mutation = usePredict();

  const tooLong = text.length > MAX_CHARS;
  const canSubmit = text.trim().length > 0 && !tooLong;

  const analyze = () => {
    if (!canSubmit || mutation.isPending) return;
    mutation.mutate(
      { text: text.trim(), method },
      {
        onSuccess: () => pushToast('success', t('toast.predictSuccess')),
        onError: () => pushToast('error', t('toast.predictError')),
      },
    );
  };

  const methodOptions: SegmentedOption[] = [
    {
      value: 'zero_shot',
      label: t('method.zero_shot.short'),
      icon: Wand2,
      hint: t('playground.method.zeroDesc'),
    },
    {
      value: 'few_shot',
      label: t('method.few_shot.short'),
      icon: Layers,
      hint: t('playground.method.fewDesc'),
    },
  ];

  const copyText = mutation.data
    ? [
        `${t('playground.result.intent')}: ${mutation.data.intent}`,
        mutation.data.confidence !== undefined
          ? `${t('playground.result.confidence')}: ${formatPercent(mutation.data.confidence, locale)}`
          : undefined,
        mutation.data.explanation
          ? `${t('playground.result.explanation')}: ${mutation.data.explanation}`
          : undefined,
      ]
        .filter(Boolean)
        .join('\n')
    : '';

  return (
    <div className="space-y-6">
      <PageHeader title={t('playground.title')} description={t('playground.subtitle')} />

      <div className="grid items-start gap-6 xl:grid-cols-5">
        <Card className="space-y-5 p-5 sm:p-6 xl:col-span-3">
          <div className="space-y-2">
            <p className="text-xs font-medium text-muted">{t('playground.method.label')}</p>
            <SegmentedControl
              ariaLabel={t('playground.method.label')}
              options={methodOptions}
              value={method}
              onChange={(value) => setMethod(value as PredictMethod)}
            />
          </div>

          <div className="space-y-2">
            <div className="flex flex-wrap items-center justify-between gap-2">
              <label htmlFor="playground-input" className="text-xs font-medium text-muted">
                {t('playground.input.label')}
              </label>
              <span
                className={cn(
                  'text-xs tabular-nums',
                  tooLong ? 'text-danger' : text.length > MAX_CHARS * 0.9 ? 'text-warning' : 'text-faint',
                )}
                aria-live="polite"
              >
                {text.length} / {MAX_CHARS}
              </span>
            </div>
            <textarea
              id="playground-input"
              ref={textareaRef}
              value={text}
              onChange={(event) => setText(event.target.value)}
              onKeyDown={(event) => {
                if ((event.ctrlKey || event.metaKey) && event.key === 'Enter') {
                  event.preventDefault();
                  analyze();
                }
              }}
              dir="rtl"
              lang="ar"
              rows={8}
              placeholder={t('playground.input.placeholder')}
              aria-invalid={tooLong}
              aria-describedby="playground-input-hint"
              className="arabic-text min-h-44 w-full resize-y rounded-xl border border-line bg-surface-2 px-4 py-3.5 text-lg leading-8 text-fg placeholder:text-faint transition-colors focus:border-primary/60 focus:bg-surface focus:ring-2 focus:ring-primary/20 focus:outline-none"
            />
            <p
              id="playground-input-hint"
              className={cn('text-xs', tooLong ? 'text-danger' : 'text-faint')}
            >
              {tooLong
                ? t('playground.input.tooLong')
                : t('playground.input.hint', { max: MAX_CHARS })}
            </p>
          </div>

          <div className="space-y-2">
            <p className="text-xs font-medium text-muted">{t('playground.examples.title')}</p>
            <div className="flex flex-wrap gap-2">
              {EXAMPLES.map((example) => (
                <button
                  key={example}
                  type="button"
                  dir="rtl"
                  onClick={() => {
                    setText(example);
                    textareaRef.current?.focus();
                  }}
                  className="arabic-text max-w-full rounded-full border border-line bg-surface-2 px-3 py-1.5 text-xs text-muted transition hover:border-primary/40 hover:text-fg"
                >
                  <span className="block truncate">{example}</span>
                </button>
              ))}
            </div>
          </div>

          <Button size="lg" className="w-full" onClick={analyze} disabled={!canSubmit} loading={mutation.isPending}>
            {mutation.isPending ? (
              t('playground.analyzing')
            ) : (
              <>
                <Sparkles className="size-4" aria-hidden />
                {t('playground.analyze')}
              </>
            )}
          </Button>
        </Card>

        <Card className="flex min-h-105 flex-col p-5 sm:p-6 xl:col-span-2">
          <div className="flex items-center justify-between gap-2">
            <h2 className="text-sm font-semibold text-fg">{t('playground.result.title')}</h2>
            {mutation.data ? (
              <CopyButton text={copyText} label={t('playground.result.copy')} />
            ) : null}
          </div>

          <div className="mt-4 flex-1">
            <AnimatePresence mode="wait" initial={false}>
              {mutation.isPending ? (
                <AnalyzingState key="loading" />
              ) : mutation.isError ? (
                <motion.div
                  key="error"
                  initial={{ opacity: 0 }}
                  animate={{ opacity: 1 }}
                  exit={{ opacity: 0 }}
                >
                  <ErrorState
                    compact
                    error={mutation.error}
                    onRetry={canSubmit ? analyze : undefined}
                  />
                </motion.div>
              ) : mutation.data ? (
                <ResultView
                  key="result"
                  data={mutation.data}
                  method={mutation.variables?.method}
                />
              ) : (
                <motion.div key="idle" initial={{ opacity: 0 }} animate={{ opacity: 1 }}>
                  <EmptyState
                    icon={BrainCircuit}
                    title={t('playground.empty.title')}
                    description={t('playground.empty.description')}
                  />
                </motion.div>
              )}
            </AnimatePresence>
          </div>
        </Card>
      </div>
    </div>
  );
}
