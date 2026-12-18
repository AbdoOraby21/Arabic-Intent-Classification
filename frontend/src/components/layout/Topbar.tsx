import { Menu } from 'lucide-react';
import { useLanguage } from '../../contexts/LanguageContext';
import { BrandMark } from '../Brand';
import { ConnectionPill } from './ConnectionPill';
import { LanguageToggle } from './LanguageToggle';
import { ThemeToggle } from './ThemeToggle';

export function Topbar({ onOpenMenu }: { onOpenMenu: () => void }) {
  const { t } = useLanguage();

  return (
    <header className="sticky top-0 z-30 flex h-16 items-center justify-between gap-3 border-b border-line bg-bg/75 px-4 backdrop-blur-xl sm:px-6 lg:px-8">
      <div className="flex min-w-0 items-center gap-2.5">
        <button
          type="button"
          onClick={onOpenMenu}
          aria-label={t('common.openMenu')}
          className="inline-flex size-9 items-center justify-center rounded-lg border border-line bg-surface-2 text-muted transition hover:text-fg lg:hidden"
        >
          <Menu className="size-4" aria-hidden />
        </button>
        <div className="flex min-w-0 items-center gap-2 lg:hidden">
          <BrandMark className="size-7" />
          <span className="truncate text-sm font-semibold text-fg">{t('app.name')}</span>
        </div>
      </div>

      <div className="flex items-center gap-2">
        <ConnectionPill compact />
        <LanguageToggle />
        <ThemeToggle />
      </div>
    </header>
  );
}
