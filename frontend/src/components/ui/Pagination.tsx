import { ChevronLeft, ChevronRight } from 'lucide-react';
import { useLanguage } from '../../contexts/LanguageContext';
import { Button } from './Button';

interface PaginationProps {
  page: number;
  pageCount: number;
  onPageChange: (page: number) => void;
  summary?: string;
}

export function Pagination({ page, pageCount, onPageChange, summary }: PaginationProps) {
  const { t, dir } = useLanguage();
  const PreviousIcon = dir === 'rtl' ? ChevronRight : ChevronLeft;
  const NextIcon = dir === 'rtl' ? ChevronLeft : ChevronRight;

  if (pageCount <= 1 && !summary) return null;

  return (
    <nav
      aria-label="Pagination"
      className="flex flex-wrap items-center justify-between gap-3 border-t border-line px-1 pt-4"
    >
      {summary ? <p className="text-xs text-muted">{summary}</p> : <span />}
      <div className="flex items-center gap-2">
        <Button
          variant="outline"
          size="sm"
          onClick={() => onPageChange(page - 1)}
          disabled={page <= 1}
          aria-label={t('common.previous')}
        >
          <PreviousIcon className="size-3.5" aria-hidden />
          <span className="hidden sm:inline">{t('common.previous')}</span>
        </Button>
        <span className="min-w-16 text-center text-xs tabular-nums text-muted">
          {page} {t('common.of')} {pageCount}
        </span>
        <Button
          variant="outline"
          size="sm"
          onClick={() => onPageChange(page + 1)}
          disabled={page >= pageCount}
          aria-label={t('common.next')}
        >
          <span className="hidden sm:inline">{t('common.next')}</span>
          <NextIcon className="size-3.5" aria-hidden />
        </Button>
      </div>
    </nav>
  );
}
