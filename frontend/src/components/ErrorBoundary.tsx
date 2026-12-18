import { AlertTriangle } from 'lucide-react';
import { Component, type ErrorInfo, type ReactNode } from 'react';
import { useLanguage } from '../contexts/LanguageContext';
import { Button } from './ui/Button';

function ErrorFallback() {
  const { t } = useLanguage();
  return (
    <div className="flex min-h-dvh items-center justify-center px-6">
      <div className="w-full max-w-md space-y-4 rounded-2xl border border-line bg-surface p-6 text-center shadow-card">
        <div className="mx-auto flex size-12 items-center justify-center rounded-2xl border border-danger/25 bg-danger-soft text-danger">
          <AlertTriangle className="size-5" aria-hidden />
        </div>
        <div className="space-y-1.5">
          <h1 className="text-base font-semibold text-fg">{t('errorBoundary.title')}</h1>
          <p className="text-sm leading-6 text-muted">{t('errorBoundary.description')}</p>
        </div>
        <Button onClick={() => window.location.reload()}>{t('errorBoundary.reset')}</Button>
      </div>
    </div>
  );
}

interface ErrorBoundaryState {
  hasError: boolean;
}

export class ErrorBoundary extends Component<{ children: ReactNode }, ErrorBoundaryState> {
  state: ErrorBoundaryState = { hasError: false };

  static getDerivedStateFromError(): ErrorBoundaryState {
    return { hasError: true };
  }

  componentDidCatch(error: Error, info: ErrorInfo) {
    console.error('Unhandled UI error:', error, info.componentStack);
  }

  render() {
    if (this.state.hasError) return <ErrorFallback />;
    return this.props.children;
  }
}
