import { Compass } from 'lucide-react';
import { Link } from 'react-router-dom';
import { buttonClass } from '../components/ui/Button';
import { useLanguage } from '../contexts/LanguageContext';

export function NotFoundPage() {
  const { t } = useLanguage();

  return (
    <div className="flex min-h-[60vh] flex-col items-center justify-center gap-5 text-center">
      <p className="text-gradient text-7xl font-bold tracking-tighter sm:text-8xl">404</p>
      <div className="space-y-1.5">
        <h1 className="text-lg font-semibold text-fg">{t('notFound.title')}</h1>
        <p className="max-w-sm text-sm leading-6 text-muted">{t('notFound.description')}</p>
      </div>
      <Link to="/" className={buttonClass('primary', 'md')}>
        <Compass className="size-4" aria-hidden />
        {t('notFound.back')}
      </Link>
    </div>
  );
}
