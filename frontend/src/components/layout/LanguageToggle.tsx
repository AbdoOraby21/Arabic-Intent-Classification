import { Languages } from 'lucide-react';
import { useLanguage } from '../../contexts/LanguageContext';

export function LanguageToggle() {
  const { language, toggleLanguage, t } = useLanguage();

  return (
    <button
      type="button"
      onClick={toggleLanguage}
      aria-label={t('common.language')}
      title={t('common.language')}
      className="inline-flex h-9 items-center gap-1.5 rounded-lg border border-line bg-surface-2 px-2.5 text-xs font-medium text-muted transition hover:bg-surface-3 hover:text-fg"
    >
      <Languages className="size-4" aria-hidden />
      <span>{language === 'ar' ? 'EN' : 'عربي'}</span>
    </button>
  );
}
