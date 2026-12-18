import { useLanguage } from '../../contexts/LanguageContext';
import type { ConfusionMatrixData } from '../../types/api';
import { cn } from '../../utils/cn';

export function ConfusionMatrix({
  data,
  className,
}: {
  data: ConfusionMatrixData;
  className?: string;
}) {
  const { t } = useLanguage();
  const max = Math.max(1, ...data.matrix.flat());

  return (
    <div className={cn('overflow-x-auto', className)}>
      <table className="w-full border-separate border-spacing-1 text-xs">
        <caption className="sr-only">{t('comparison.confusion.title')}</caption>
        <thead>
          <tr>
            <th scope="col" className="p-1 text-start text-[10px] font-medium text-faint">
              {t('matrix.actual')} ↓ / {t('matrix.predicted')} →
            </th>
            {data.labels.map((label) => (
              <th
                key={label}
                scope="col"
                className="max-w-24 truncate p-1 text-center text-[10px] font-medium text-muted"
                title={label}
              >
                {label}
              </th>
            ))}
          </tr>
        </thead>
        <tbody>
          {data.matrix.map((row, rowIndex) => {
            const actualLabel = data.labels[rowIndex] ?? `C${rowIndex + 1}`;
            return (
              <tr key={actualLabel}>
                <th
                  scope="row"
                  className="max-w-28 truncate p-1 pe-2 text-start text-[10px] font-medium text-muted"
                  title={actualLabel}
                >
                  {actualLabel}
                </th>
                {row.map((value, columnIndex) => {
                  const predicted = data.labels[columnIndex] ?? `C${columnIndex + 1}`;
                  const ratio = value / max;
                  const diagonal = rowIndex === columnIndex;
                  return (
                    <td key={`${actualLabel}-${predicted}`} className="p-0">
                      <div
                        title={`${actualLabel} → ${predicted}: ${value}`}
                        className={cn(
                          'flex h-10 min-w-10 items-center justify-center rounded-md font-medium tabular-nums transition-colors',
                          diagonal && 'ring-1 ring-primary/50 ring-inset',
                        )}
                        style={{
                          backgroundColor: `rgba(139, 92, 246, ${(0.06 + ratio * 0.66).toFixed(3)})`,
                          color: ratio > 0.62 ? '#ffffff' : 'var(--fg-soft)',
                        }}
                      >
                        {value}
                      </div>
                    </td>
                  );
                })}
              </tr>
            );
          })}
        </tbody>
      </table>
    </div>
  );
}
