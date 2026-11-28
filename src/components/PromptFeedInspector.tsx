import { encodeText, formatTokenDisplay, type BpeTokenizer } from '../lib/bpeTokenizer';
import { SEQ_LEN, type TokenCandidate } from '../lib/neuralTrainer';

interface PromptFeedInspectorProps {
  question: string;
  generatedAnswer: string;
  isGenerating: boolean;
  topCandidates: TokenCandidate[];
  epoch: number;
  temperature: number;
  tokenizer: BpeTokenizer | null;
}

const TOKEN_TONES = [
  'bg-sky-50 text-sky-900 border-sky-200',
  'bg-amber-50 text-amber-900 border-amber-200',
  'bg-emerald-50 text-emerald-900 border-emerald-200',
  'bg-slate-100 text-slate-900 border-slate-300',
];

export function PromptFeedInspector({
  question,
  generatedAnswer,
  isGenerating,
  topCandidates,
  epoch,
  temperature,
  tokenizer,
}: PromptFeedInspectorProps) {
  const cleanQ = question.trim() || 'Привет.';
  const prefix = `Пользователь: ${cleanQ}\nНейросеть: `;
  const fullStream = prefix + generatedAnswer;

  const encoded = tokenizer ? encodeText(fullStream, tokenizer) : { ids: [], tokens: [] };
  const totalTokens = encoded.tokens.length;
  const windowStartIdx = Math.max(0, totalTokens - SEQ_LEN);

  return (
    <div className="space-y-5">
      {/* Raw Prompt Feed — literally shows "Пользователь: ... Нейросеть: ..." */}
      <div>
        <div className="flex flex-wrap items-center justify-between gap-2 mb-2">
          <h3 className="text-sm font-semibold text-slate-900">
            Сырой промпт для нейросети
          </h3>
          <div className="flex items-center gap-2 text-xs text-slate-500 tabular-nums">
            <span>Окно: {Math.min(totalTokens, SEQ_LEN)} / {SEQ_LEN} токенов</span>
            <span aria-hidden="true">·</span>
            <span>Эпоха {epoch}</span>
          </div>
        </div>

        <div className="bg-slate-900 text-slate-100 rounded-lg p-4 border border-slate-800 font-mono text-sm leading-relaxed overflow-x-auto">
          <div className="whitespace-pre-wrap break-words">
            <span className="text-slate-400">Пользователь: {cleanQ}{'\n'}Нейросеть: </span>
            <span className="text-sky-200">{generatedAnswer}</span>
            <span
              className={`inline-block w-2 h-4 align-middle ml-0.5 bg-amber-400 ${
                isGenerating ? 'opacity-100' : 'opacity-60'
              }`}
              aria-hidden="true"
            />
          </div>
        </div>
      </div>

      {/* Real BPE Tokenization Breakdown */}
      <div>
        <div className="flex flex-wrap items-center justify-between gap-2 mb-2">
          <h3 className="text-sm font-semibold text-slate-900">
            Как BPE-токенизатор разрезал промпт на токены
          </h3>
          <span className="text-xs text-slate-500 font-mono tabular-nums">
            Всего токенов: {totalTokens}
          </span>
        </div>

        <div className="bg-slate-50 border border-slate-200 rounded-lg p-3 flex flex-wrap gap-1.5 items-center">
          {encoded.tokens.map((tok, idx) => {
            const inWindow = idx >= windowStartIdx;
            const tone = TOKEN_TONES[idx % TOKEN_TONES.length];
            const id = encoded.ids[idx];
            return (
              <span
                key={`${idx}-${id}`}
                title={`Токен #${id}: "${tok === '\n' ? '\\n' : tok}"`}
                className={`inline-flex items-baseline gap-1 px-1.5 py-0.5 rounded border font-mono text-xs transition-opacity ${tone} ${
                  inWindow ? 'opacity-100' : 'opacity-45'
                }`}
              >
                <span>{formatTokenDisplay(tok)}</span>
                <sub className="text-[10px] opacity-60 tabular-nums">{id}</sub>
              </span>
            );
          })}
        </div>
        <p className="mt-1.5 text-xs text-slate-500">
          Светлый знак ␣ обозначает пробел перед словом, число внизу — ID токена в словаре BPE, который получает TensorFlow.
        </p>
      </div>

      {/* Live Next-Token Softmax Probabilities */}
      <div className="pt-4 border-t border-slate-200">
        <div className="flex flex-wrap items-center justify-between gap-2 mb-3">
          <h3 className="text-sm font-semibold text-slate-900">
            Прогноз следующего токена (Softmax)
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
                <div
                  key={`${cand.id}-${index}`}
                  className="grid grid-cols-[170px_1fr_56px] items-center gap-3 text-xs"
                >
                  <div className="font-mono text-slate-800 truncate font-medium">
                    «{cand.displayToken}»{' '}
                    <span className="text-slate-400 text-[11px]">#{cand.id}</span>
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
            Нажми «Спросить» или «+1 токен», чтобы увидеть вероятности следующих слов и подслов.
          </div>
        )}
      </div>
    </div>
  );
}
