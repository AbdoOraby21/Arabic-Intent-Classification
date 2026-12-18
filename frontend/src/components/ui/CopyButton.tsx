import { Check, Copy } from 'lucide-react';
import { useEffect, useRef, useState } from 'react';
import { useLanguage } from '../../contexts/LanguageContext';
import { useToast } from '../../contexts/ToastContext';
import { cn } from '../../utils/cn';
import { Button, type ButtonProps } from './Button';

interface CopyButtonProps {
  text: string;
  label?: string;
  size?: ButtonProps['size'];
  variant?: ButtonProps['variant'];
  className?: string;
}

export function CopyButton({
  text,
  label,
  size = 'sm',
  variant = 'secondary',
  className,
}: CopyButtonProps) {
  const { t } = useLanguage();
  const { pushToast } = useToast();
  const [copied, setCopied] = useState(false);
  const timer = useRef<number | undefined>(undefined);

  useEffect(() => () => window.clearTimeout(timer.current), []);

  const onCopy = async () => {
    try {
      await navigator.clipboard.writeText(text);
      setCopied(true);
      pushToast('success', t('toast.copySuccess'));
      window.clearTimeout(timer.current);
      timer.current = window.setTimeout(() => setCopied(false), 2000);
    } catch {
      pushToast('error', t('toast.copyError'));
    }
  };

  return (
    <Button
      type="button"
      size={size}
      variant={variant}
      onClick={() => void onCopy()}
      className={cn(className)}
      aria-label={label ?? t('common.copy')}
    >
      {copied ? <Check className="size-3.5 text-success" aria-hidden /> : <Copy className="size-3.5" aria-hidden />}
      <span>{copied ? t('common.copied') : (label ?? t('common.copy'))}</span>
    </Button>
  );
}
