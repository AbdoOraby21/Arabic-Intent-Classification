import { Layers, Wand2 } from 'lucide-react';
import { useLanguage } from '../../contexts/LanguageContext';
import { humanizeLabel, humanizeMethod } from '../../utils/format';
import { Badge } from './Badge';

export function MethodBadge({ method }: { method?: string }) {
  const { t } = useLanguage();
  const kind = humanizeMethod(method);

  if (!method) {
    return <Badge tone="neutral">{t('common.notAvailable')}</Badge>;
  }

  if (kind === 'zero_shot') {
    return (
      <Badge tone="primary">
        <Wand2 className="size-3" aria-hidden />
        {t('method.zero_shot.short')}
      </Badge>
    );
  }

  if (kind === 'few_shot') {
    return (
      <Badge tone="accent">
        <Layers className="size-3" aria-hidden />
        {t('method.few_shot.short')}
      </Badge>
    );
  }

  return <Badge tone="neutral">{humanizeLabel(method)}</Badge>;
}
