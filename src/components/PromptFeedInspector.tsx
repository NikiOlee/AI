import { SEQ_LEN, type TokenCandidate } from '../lib/neuralTrainer';

interface PromptFeedInspectorProps {
  question: string;
  generatedAnswer: string;
  isGenerating: boolean;
  topCandidates: TokenCandidate[];
  epoch: number;
  temperature: number;
}

export function PromptFeedInspector({
  question,
  generatedAnswer,
  isGenerating,
  topCandidates,
  epoch,
  temperature,
}: PromptFeedInspectorProps) {
  const cleanQ = question.trim() || 'Привет.';
  const prefix = `Пользователь: ${cleanQ}\nНейросеть: `;
  const fullStream = prefix + generatedAnswer;

  // Highlight the active 32-char sliding context window at the end of fullStream
  const windowStart = Math.max(0, fullStream.length - SEQ_LEN);
  const beforeWindow = fullStream.slice(0, windowStart);
  const activeWindow = fullStream.slice(windowStart);

  return (
    <div className="space-y-5">
      {/* Raw Prompt Feed — literally shows "Пользователь: ... Нейросеть: ..." */}
      <div>
        <div className="flex flex-wrap items-center justify-between gap-2 mb-2">
          <h3 className="text-sm font-semibold text-slate-900">
            Сырой текст на входе в нейросеть
          </h3>
          <div className="flex items-center gap-2 text-xs text-slate-500 tabular-nums">
            <span>Окно контекста: {Math.min(fullStream.length, SEQ_LEN)} / {SEQ_LEN} симв.</span>
            <span aria-hidden="true">·</span>
            <span>Эпоха {epoch}</span>
          </div>
        </div>

        <div className="bg-slate-900 text-slate-100 rounded-lg p-4 border border-slate-800 font-mono text-sm leading-relaxed overflow-x-auto">
          <div className="whitespace-pre-wrap break-words">
            {beforeWindow && (
              <span className="text-slate-400">{beforeWindow}</span>
            )}
            <span
              className="bg-sky-500/20 text-sky-100 rounded px-0.5 border-b border-sky-400"
              title="Именно эти последние 32 символа прямо сейчас превращаются в тензор и подаются в модель"
            >
              {activeWindow}
            </span>
            <span
              className={`inline-block w-2 h-4 align-middle ml-0.5 bg-amber-400 ${
                isGenerating ? 'opacity-100' : 'opacity-60'
              }`}
              aria-hidden="true"
            />
          </div>
        </div>

        <p className="mt-2 text-xs text-slate-500 leading-relaxed">
          Подсвеченная часть — последние {SEQ_LEN} символов, которые модель видит прямо сейчас и по ним угадывает следующую букву.
        </p>
      </div>

      {/* Live Next-Character Softmax Probabilities */}
      <div className="pt-4 border-t border-slate-200">
        <div className="flex flex-wrap items-center justify-between gap-2 mb-3">
          <h3 className="text-sm font-semibold text-slate-900">
            Прогноз следующей буквы (Softmax)
          </h3>
          <span className="text-xs text-slate-500 font-mono tabular-nums">
            Температура: {temperature.toFixed(2)}
          </span>
        </div>

        {topCandidates.length > 0 ? (
          <div className="space-y-2">
            {topCandidates.map((cand, index) => {
              const pct = Math.round(cand.probability * 1000) / 10;
              const isTop = index === 0;
              return (
                <div key={`${cand.char}-${index}`} className="grid grid-cols-[130px_1fr_56px] items-center gap-3 text-xs">
                  <div className="font-mono text-slate-800 truncate font-medium">
                    «{cand.displayChar}»
                  </div>
                  <div className="h-2.5 bg-slate-100 rounded overflow-hidden border border-slate-200/80">
                    <div
                      className={`h-full transition-all duration-150 ${
                        isTop ? 'bg-sky-600' : 'bg-slate-400'
                      }`}
                      style={{ width: `${Math.max(2, Math.min(100, pct))}%` }}
                    />
                  </div>
                  <div className="font-mono text-right text-slate-700 tabular-nums font-medium">
                    {pct.toFixed(1)}%
                  </div>
                </div>
              );
            })}
          </div>
        ) : (
          <div className="py-5 px-4 bg-slate-50 border border-slate-200 rounded-lg text-xs text-slate-500 text-center">
            Нажми «Спросить» или «Шаг (+1 буква)», чтобы увидеть, какие буквы нейросеть считает самыми вероятными.
          </div>
        )}
      </div>
    </div>
  );
}
