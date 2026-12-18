import { Eye, History, SearchX } from 'lucide-react';
import { useEffect, useMemo, useState, type ReactNode } from 'react';
import { useNavigate } from 'react-router-dom';
import { Badge } from '../components/ui/Badge';
import { Button } from '../components/ui/Button';
import { Card } from '../components/ui/Card';
import { EmptyState } from '../components/ui/EmptyState';
import { ErrorState } from '../components/ui/ErrorState';
import { SearchInput, Select } from '../components/ui/Field';
import { IntentBadge } from '../components/ui/IntentBadge';
import { MethodBadge } from '../components/ui/MethodBadge';
import { Modal } from '../components/ui/Modal';
import { PageHeader } from '../components/ui/PageHeader';
import { Pagination } from '../components/ui/Pagination';
import { Skeleton } from '../components/ui/Skeleton';
import { useLanguage } from '../contexts/LanguageContext';
import { useHistory } from '../hooks/useApi';
import type { HistoryItem } from '../types/api';
import { formatDate, formatPercent, humanizeMethod, PLACEHOLDER, uniqueIntents } from '../utils/format';

const PAGE_SIZE = 10;

function DetailRow({ label, children }: { label: string; children: ReactNode }) {
  return (
    <div className="rounded-xl border border-line bg-surface-2 px-3.5 py-2.5">
      <p className="text-[10px] font-medium tracking-wider text-faint uppercase">{label}</p>
      <div className="mt-1 text-sm break-words text-fg-soft">{children}</div>
    </div>
  );
}

export function HistoryPage() {
  const { t, locale } = useLanguage();
  const navigate = useNavigate();
  const query = useHistory();

  const [search, setSearch] = useState('');
  const [intentFilter, setIntentFilter] = useState('all');
  const [methodFilter, setMethodFilter] = useState('all');
  const [page, setPage] = useState(1);
  const [selected, setSelected] = useState<HistoryItem | null>(null);

  const items = useMemo(() => query.data?.items ?? [], [query.data]);
  const intents = useMemo(() => uniqueIntents(items), [items]);
  const hasFilters = search.trim() !== '' || intentFilter !== 'all' || methodFilter !== 'all';

  const filtered = useMemo(() => {
    const needle = search.trim().toLowerCase();
    return items.filter((item) => {
      if (intentFilter !== 'all' && item.intent !== intentFilter) return false;
      if (methodFilter !== 'all' && humanizeMethod(item.method) !== methodFilter) return false;
      if (needle && !`${item.text} ${item.intent}`.toLowerCase().includes(needle)) return false;
      return true;
    });
  }, [items, intentFilter, methodFilter, search]);

  useEffect(() => {
    setPage(1);
  }, [search, intentFilter, methodFilter]);

  const pageCount = Math.max(1, Math.ceil(filtered.length / PAGE_SIZE));
  useEffect(() => {
    if (page > pageCount) setPage(pageCount);
  }, [page, pageCount]);

  const pageItems = filtered.slice((page - 1) * PAGE_SIZE, page * PAGE_SIZE);
  const from = filtered.length > 0 ? (page - 1) * PAGE_SIZE + 1 : 0;
  const to = Math.min(page * PAGE_SIZE, filtered.length);

  const resetFilters = () => {
    setSearch('');
    setIntentFilter('all');
    setMethodFilter('all');
  };

  return (
    <div className="space-y-6">
      <PageHeader title={t('history.title')} description={t('history.subtitle')} />

      <Card className="overflow-hidden">
        <div className="flex flex-wrap items-center gap-2.5 border-b border-line p-4">
          <SearchInput
            value={search}
            onChange={(event) => setSearch(event.target.value)}
            placeholder={t('history.search.placeholder')}
            aria-label={t('common.search')}
            className="min-w-48 flex-1"
          />
          <Select
            value={intentFilter}
            onChange={(event) => setIntentFilter(event.target.value)}
            aria-label={t('history.filter.intent')}
            className="w-auto min-w-36"
          >
            <option value="all">{t('history.filter.intent')}: {t('common.all')}</option>
            {intents.map((intent) => (
              <option key={intent} value={intent}>
                {intent}
              </option>
            ))}
          </Select>
          <Select
            value={methodFilter}
            onChange={(event) => setMethodFilter(event.target.value)}
            aria-label={t('history.filter.method')}
            className="w-auto min-w-36"
          >
            <option value="all">{t('history.filter.method')}: {t('common.all')}</option>
            <option value="zero_shot">{t('method.zero_shot.short')}</option>
            <option value="few_shot">{t('method.few_shot.short')}</option>
          </Select>
          {hasFilters ? (
            <Button variant="ghost" size="sm" onClick={resetFilters}>
              {t('common.clearFilters')}
            </Button>
          ) : null}
        </div>

        <div className="p-4 sm:p-5">
          {query.isPending ? (
            <div className="space-y-3">
              {[0, 1, 2, 3, 4].map((index) => (
                <div key={index} className="flex items-center gap-3">
                  <Skeleton className="h-4 flex-1" />
                  <Skeleton className="h-6 w-20 rounded-full" />
                  <Skeleton className="hidden h-6 w-24 rounded-full sm:block" />
                </div>
              ))}
            </div>
          ) : query.isError ? (
            <ErrorState error={query.error} onRetry={() => void query.refetch()} />
          ) : items.length === 0 ? (
            <EmptyState
              icon={History}
              title={t('history.empty.title')}
              description={t('history.empty.description')}
              action={
                <Button size="sm" onClick={() => navigate('/playground')}>
                  {t('history.empty.action')}
                </Button>
              }
            />
          ) : filtered.length === 0 ? (
            <EmptyState
              icon={SearchX}
              title={t('history.noMatches.title')}
              description={t('history.noMatches.description')}
              action={
                <Button variant="secondary" size="sm" onClick={resetFilters}>
                  {t('common.clearFilters')}
                </Button>
              }
            />
          ) : (
            <>
              <div className="hidden overflow-x-auto md:block">
                <table className="w-full text-sm">
                  <thead>
                    <tr className="border-b border-line text-start text-[11px] font-medium tracking-wider text-faint uppercase">
                      <th scope="col" className="py-2.5 pe-3 text-start">{t('history.table.question')}</th>
                      <th scope="col" className="py-2.5 pe-3 text-start">{t('history.table.intent')}</th>
                      <th scope="col" className="py-2.5 pe-3 text-start">{t('history.table.method')}</th>
                      <th scope="col" className="py-2.5 pe-3 text-start">{t('history.table.confidence')}</th>
                      <th scope="col" className="py-2.5 pe-3 text-start">{t('history.table.date')}</th>
                      <th scope="col" className="py-2.5 text-end"><span className="sr-only">{t('common.viewDetails')}</span></th>
                    </tr>
                  </thead>
                  <tbody className="divide-y divide-line">
                    {pageItems.map((item) => (
                      <tr
                        key={item.id}
                        onClick={() => setSelected(item)}
                        className="cursor-pointer transition-colors hover:bg-surface-2/60"
                      >
                        <td className="max-w-72 py-3 pe-3">
                          <p className="truncate text-fg-soft" dir="auto" title={item.text}>
                            {item.text || PLACEHOLDER}
                          </p>
                        </td>
                        <td className="py-3 pe-3"><IntentBadge intent={item.intent} /></td>
                        <td className="py-3 pe-3"><MethodBadge method={item.method} /></td>
                        <td className="py-3 pe-3 tabular-nums text-muted">{formatPercent(item.confidence, locale)}</td>
                        <td className="py-3 pe-3 text-xs whitespace-nowrap text-muted">{formatDate(item.createdAt, locale)}</td>
                        <td className="py-3 text-end">
                          <button
                            type="button"
                            onClick={(event) => { event.stopPropagation(); setSelected(item); }}
                            aria-label={t('common.viewDetails')}
                            className="rounded-lg p-1.5 text-faint transition hover:bg-surface-2 hover:text-fg"
                          >
                            <Eye className="size-4" aria-hidden />
                          </button>
                        </td>
                      </tr>
                    ))}
                  </tbody>
                </table>
              </div>

              <ul className="space-y-2.5 md:hidden">
                {pageItems.map((item) => (
                  <li key={item.id}>
                    <button
                      type="button"
                      onClick={() => setSelected(item)}
                      className="w-full rounded-xl border border-line bg-surface-2 p-3.5 text-start transition hover:border-primary/30"
                    >
                      <p className="line-clamp-2 text-sm text-fg-soft" dir="auto">
                        {item.text || PLACEHOLDER}
                      </p>
                      <div className="mt-2.5 flex flex-wrap items-center gap-1.5">
                        <IntentBadge intent={item.intent} />
                        <MethodBadge method={item.method} />
                        <span className="ms-auto text-[11px] text-faint">{formatDate(item.createdAt, locale)}</span>
                      </div>
                    </button>
                  </li>
                ))}
              </ul>

              <Pagination
                page={page}
                pageCount={pageCount}
                onPageChange={setPage}
                summary={t('history.showing', { from, to, total: filtered.length })}
              />
            </>
          )}
        </div>
      </Card>

      <Modal
        open={selected !== null}
        onClose={() => setSelected(null)}
        title={t('history.details.title')}
      >
        {selected ? (
          <div className="space-y-3">
            <div className="rounded-xl border border-line bg-surface-2 p-3.5">
              <p className="text-[10px] font-medium tracking-wider text-faint uppercase">
                {t('common.question')}
              </p>
              <p className="mt-1.5 text-sm leading-7 text-fg" dir="auto">
                {selected.text || PLACEHOLDER}
              </p>
            </div>
            <div className="grid gap-3 sm:grid-cols-2">
              <DetailRow label={t('common.intent')}>
                <IntentBadge intent={selected.intent} />
              </DetailRow>
              <DetailRow label={t('common.method')}>
                <MethodBadge method={selected.method} />
              </DetailRow>
              {selected.confidence !== undefined ? (
                <DetailRow label={t('common.confidence')}>
                  {formatPercent(selected.confidence, locale)}
                </DetailRow>
              ) : null}
              {selected.model ? (
                <DetailRow label={t('common.model')}>{selected.model}</DetailRow>
              ) : null}
              <DetailRow label={t('common.date')}>{formatDate(selected.createdAt, locale)}</DetailRow>
              <DetailRow label={t('common.id')}>
                <Badge tone="neutral" className="font-mono text-[11px]">
                  {selected.id}
                </Badge>
              </DetailRow>
            </div>
          </div>
        ) : null}
      </Modal>
    </div>
  );
}
