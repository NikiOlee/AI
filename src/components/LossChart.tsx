import type { TrainingMetrics } from '../lib/neuralTrainer';

interface LossChartProps {
  history: TrainingMetrics[];
  targetEpochs: number;
}

export function LossChart({ history, targetEpochs }: LossChartProps) {
  const width = 460;
  const height = 168;
  const padLeft = 40;
  const padRight = 38;
  const padTop = 14;
  const padBottom = 26;

  const plotW = width - padLeft - padRight;
  const plotH = height - padTop - padBottom;

  const maxEpoch = Math.max(targetEpochs, history.length > 0 ? history[history.length - 1].epoch : 10);
  const maxLoss = history.length > 0 ? Math.max(4.5, ...history.map((h) => h.loss)) : 4.5;

  const lossPoints = history.map((pt) => {
    const x = padLeft + (pt.epoch / maxEpoch) * plotW;
    const y = padTop + (1 - Math.min(pt.loss, maxLoss) / maxLoss) * plotH;
    return `${x.toFixed(1)},${y.toFixed(1)}`;
  });

  const accPoints = history.map((pt) => {
    const x = padLeft + (pt.epoch / maxEpoch) * plotW;
    const y = padTop + (1 - Math.min(1, Math.max(0, pt.accuracy))) * plotH;
    return `${x.toFixed(1)},${y.toFixed(1)}`;
  });

  const last = history.length > 0 ? history[history.length - 1] : null;
  const lastLossX = last ? padLeft + (last.epoch / maxEpoch) * plotW : 0;
  const lastLossY = last ? padTop + (1 - Math.min(last.loss, maxLoss) / maxLoss) * plotH : 0;

  const yTicks = [0, 0.25, 0.5, 0.75, 1];

  return (
    <div className="w-full">
      <div className="flex items-center justify-between text-xs text-slate-500 mb-2">
        <div className="flex items-center gap-4">
          <span className="inline-flex items-center gap-1.5 font-medium text-slate-700">
            <span className="w-3 h-0.5 bg-sky-600 inline-block" aria-hidden="true" />
            Ошибка (Loss)
          </span>
          <span className="inline-flex items-center gap-1.5 font-medium text-slate-700">
            <span className="w-3 h-0.5 bg-emerald-600 inline-block" aria-hidden="true" />
            Точность (Acc)
          </span>
        </div>
        <span className="font-mono tabular-nums">
          {last ? `Эпоха ${last.epoch}` : 'Ожидание запуска'}
        </span>
      </div>

      <svg
        viewBox={`0 0 ${width} ${height}`}
        className="w-full h-auto bg-slate-50/70 border border-slate-200 rounded-lg overflow-visible"
        role="img"
        aria-label="График снижения ошибки и роста точности по эпохам обучения"
      >
        {yTicks.map((ratio) => {
          const y = padTop + (1 - ratio) * plotH;
          const label = (ratio * maxLoss).toFixed(1);
          const pctLabel = `${Math.round(ratio * 100)}%`;
          return (
            <g key={ratio}>
              <line
                x1={padLeft}
                y1={y}
                x2={width - padRight}
                y2={y}
                stroke="#E2E8F0"
                strokeWidth="1"
              />
              <text
                x={padLeft - 6}
                y={y + 3.5}
                textAnchor="end"
                className="fill-slate-400 text-[10px] font-mono tabular-nums"
              >
                {label}
              </text>
              <text
                x={width - padRight + 6}
                y={y + 3.5}
                textAnchor="start"
                className="fill-emerald-600/80 text-[10px] font-mono tabular-nums"
              >
                {pctLabel}
              </text>
            </g>
          );
        })}

        <line
          x1={padLeft}
          y1={padTop + plotH}
          x2={width - padRight}
          y2={padTop + plotH}
          stroke="#CBD5E1"
          strokeWidth="1"
        />

        {[0, 0.25, 0.5, 0.75, 1].map((ratio) => {
          const x = padLeft + ratio * plotW;
          const epochVal = Math.round(ratio * maxEpoch);
          return (
            <text
              key={ratio}
              x={x}
              y={height - 7}
              textAnchor="middle"
              className="fill-slate-400 text-[10px] font-mono tabular-nums"
            >
              {epochVal}
            </text>
          );
        })}

        {accPoints.length > 1 && (
          <polyline
            fill="none"
            stroke="#059669"
            strokeWidth="1.75"
            strokeDasharray="4 3"
            strokeLinecap="round"
            strokeLinejoin="round"
            points={accPoints.join(' ')}
          />
        )}

        {lossPoints.length > 1 && (
          <polyline
            fill="none"
            stroke="#0284C7"
            strokeWidth="2.25"
            strokeLinecap="round"
            strokeLinejoin="round"
            points={lossPoints.join(' ')}
          />
        )}

        {last && (
          <circle
            cx={lastLossX}
            cy={lastLossY}
            r="3.5"
            fill="#0284C7"
            stroke="#FFFFFF"
            strokeWidth="1.5"
          />
        )}

        {history.length === 0 && (
          <text
            x={padLeft + plotW / 2}
            y={padTop + plotH / 2 + 4}
            textAnchor="middle"
            className="fill-slate-400 text-xs"
          >
            Нажми «Обучить нейросеть», чтобы увидеть кривую ошибки
          </text>
        )}
      </svg>
    </div>
  );
}
