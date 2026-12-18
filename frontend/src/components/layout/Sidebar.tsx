import { AnimatePresence, motion } from 'framer-motion';
import {
  FlaskConical,
  GitCompare,
  History,
  LayoutDashboard,
  Settings,
  Sparkles,
  X,
  type LucideIcon,
} from 'lucide-react';
import { NavLink } from 'react-router-dom';
import { BrandMark } from '../Brand';
import { useLanguage } from '../../contexts/LanguageContext';
import type { TranslationKey } from '../../i18n/translations';
import { cn } from '../../utils/cn';
import { ConnectionPill } from './ConnectionPill';

interface NavItem {
  to: string;
  labelKey: TranslationKey;
  icon: LucideIcon;
  end?: boolean;
}

const WORKSPACE_ITEMS: NavItem[] = [
  { to: '/', labelKey: 'nav.dashboard', icon: LayoutDashboard, end: true },
  { to: '/playground', labelKey: 'nav.playground', icon: Sparkles },
  { to: '/comparison', labelKey: 'nav.comparison', icon: GitCompare },
  { to: '/history', labelKey: 'nav.history', icon: History },
  { to: '/experiments', labelKey: 'nav.experiments', icon: FlaskConical },
];

const SYSTEM_ITEMS: NavItem[] = [{ to: '/settings', labelKey: 'nav.settings', icon: Settings }];

function SidebarLink({ item, onNavigate }: { item: NavItem; onNavigate?: () => void }) {
  const { t } = useLanguage();
  const Icon = item.icon;

  return (
    <NavLink
      to={item.to}
      end={item.end}
      onClick={onNavigate}
      className={({ isActive }) =>
        cn(
          'group relative flex items-center gap-3 rounded-xl px-3 py-2.5 text-sm font-medium transition-colors',
          isActive
            ? 'bg-primary-soft text-fg'
            : 'text-muted hover:bg-surface-2 hover:text-fg',
        )
      }
    >
      {({ isActive }) => (
        <>
          <span
            aria-hidden
            className={cn(
              'absolute inset-y-2.5 start-0 w-0.5 rounded-full bg-gradient-to-b from-primary to-accent transition-opacity',
              isActive ? 'opacity-100' : 'opacity-0',
            )}
          />
          <Icon
            className={cn('size-4.5 shrink-0', isActive ? 'text-primary' : 'text-faint group-hover:text-muted')}
            aria-hidden
          />
          <span className="truncate">{t(item.labelKey)}</span>
        </>
      )}
    </NavLink>
  );
}

function SidebarContent({ onNavigate }: { onNavigate?: () => void }) {
  const { t } = useLanguage();

  return (
    <div className="flex h-full flex-col">
      <div className="flex items-center gap-3 px-5 pt-6 pb-7">
        <BrandMark />
        <div className="min-w-0">
          <p className="truncate text-sm font-semibold tracking-tight text-fg">{t('app.name')}</p>
          <p className="truncate text-[11px] text-faint">{t('app.tagline')}</p>
        </div>
      </div>

      <nav className="flex-1 space-y-7 overflow-y-auto px-3 pb-4">
        <div className="space-y-1">
          <p className="px-3 pb-1.5 text-[10px] font-semibold tracking-[0.16em] text-faint uppercase">
            {t('nav.section.main')}
          </p>
          {WORKSPACE_ITEMS.map((item) => (
            <SidebarLink key={item.to} item={item} onNavigate={onNavigate} />
          ))}
        </div>
        <div className="space-y-1">
          <p className="px-3 pb-1.5 text-[10px] font-semibold tracking-[0.16em] text-faint uppercase">
            {t('nav.section.system')}
          </p>
          {SYSTEM_ITEMS.map((item) => (
            <SidebarLink key={item.to} item={item} onNavigate={onNavigate} />
          ))}
        </div>
      </nav>

      <div className="space-y-3 border-t border-line px-5 py-5">
        <ConnectionPill />
        <p className="text-[11px] text-faint">{t('app.version')}</p>
      </div>
    </div>
  );
}

export function Sidebar({ open, onClose }: { open: boolean; onClose: () => void }) {
  const { t, dir } = useLanguage();

  return (
    <>
      <aside className="fixed inset-y-0 start-0 z-40 hidden w-[272px] border-e border-line bg-bg-soft/70 backdrop-blur-xl lg:block">
        <SidebarContent />
      </aside>

      <AnimatePresence>
        {open ? (
          <div className="fixed inset-0 z-50 lg:hidden">
            <motion.div
              initial={{ opacity: 0 }}
              animate={{ opacity: 1 }}
              exit={{ opacity: 0 }}
              transition={{ duration: 0.16 }}
              className="absolute inset-0 bg-black/60 backdrop-blur-sm"
              onClick={onClose}
              aria-hidden
            />
            <motion.aside
              role="dialog"
              aria-modal="true"
              aria-label={t('app.name')}
              initial={{ x: dir === 'rtl' ? '100%' : '-100%' }}
              animate={{ x: 0 }}
              exit={{ x: dir === 'rtl' ? '100%' : '-100%' }}
              transition={{ type: 'tween', duration: 0.24, ease: [0.22, 1, 0.36, 1] }}
              className="absolute inset-y-0 start-0 w-[290px] max-w-[85vw] border-e border-line bg-bg-soft shadow-card"
            >
              <button
                type="button"
                onClick={onClose}
                aria-label={t('common.closeMenu')}
                className="absolute end-3 top-5 rounded-lg p-1.5 text-muted transition hover:bg-surface-2 hover:text-fg"
              >
                <X className="size-4" aria-hidden />
              </button>
              <SidebarContent onNavigate={onClose} />
            </motion.aside>
          </div>
        ) : null}
      </AnimatePresence>
    </>
  );
}
