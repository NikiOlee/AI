import { useEffect, useRef, useState } from 'react';
import * as tf from '@tensorflow/tfjs';
import {
  Play,
  Square,
  RotateCcw,
  Send,
  StepForward,
  Plus,
  Sparkles,
  Brain,
  SlidersHorizontal,
} from 'lucide-react';
import { DATASET_PRESETS } from './data/presets';
import { trainBpeTokenizer, type BpeTokenizer } from './lib/bpeTokenizer';
import {
  buildInferencePrompt,
  createLanguageModel,
  hasSpeakerLeakPrefix,
  predictNextToken,
  prepareTrainingTensors,
  sanitizeGeneratedReply,
  type ModelArchitecture,
  type TokenCandidate,
  type TrainingMetrics,
} from './lib/neuralTrainer';
import { LossChart } from './components/LossChart';
import { PromptFeedInspector } from './components/PromptFeedInspector';

interface ChatLogEntry {
  id: string;
  question: string;
  answer: string;
  epoch: number;
  temperature: number;
  arch: ModelArchitecture;
}

export default function App() {
  const [activePresetId, setActivePresetId] = useState<string>(DATASET_PRESETS[0].id);
  const [corpus, setCorpus] = useState<string>(DATASET_PRESETS[0].corpus);
  const [arch, setArch] = useState<ModelArchitecture>('conv1d');
  const [targetEpochs, setTargetEpochs] = useState<number>(60);
  const [learningRate, setLearningRate] = useState<number>(0.008);
  const [bpeMergesLimit, setBpeMergesLimit] = useState<number>(140);
  const [temperature, setTemperature] = useState<number>(0.35);

  const [isTraining, setIsTraining] = useState<boolean>(false);
  const [history, setHistory] = useState<TrainingMetrics[]>([]);
  const [paramCount, setParamCount] = useState<number>(0);
  const [vocabSize, setVocabSize] = useState<number>(0);
  const [mergeCount, setMergeCount] = useState<number>(0);
  const [backendName, setBackendName] = useState<string>('webgl');
  const [trainError, setTrainError] = useState<string | null>(null);
  const [activeTokenizer, setActiveTokenizer] = useState<BpeTokenizer | null>(null);

  const [question, setQuestion] = useState<string>('Привет.');
  const [generatedAnswer, setGeneratedAnswer] = useState<string>('');
  const [isGenerating, setIsGenerating] = useState<boolean>(false);
  const [topCandidates, setTopCandidates] = useState<TokenCandidate[]>([]);
  const [chatHistory, setChatHistory] = useState<ChatLogEntry[]>([]);

  // TensorFlow model & BPE tokenizer refs
  const modelRef = useRef<tf.Sequential | null>(null);
  const tokenizerRef = useRef<BpeTokenizer | null>(null);
  const modelCorpusRef = useRef<string>('');
  const modelArchRef = useRef<ModelArchitecture>('conv1d');
  const modelMergesRef = useRef<number>(140);
  const stopTrainingRef = useRef<boolean>(false);
  const stopGeneratingRef = useRef<boolean>(false);

  const initFreshModel = (
    sourceCorpus: string,
    selectedArch: ModelArchitecture,
    lr: number,
    mergesLimit: number
  ) => {
    if (modelRef.current) {
      modelRef.current.dispose();
      modelRef.current = null;
    }

    const tokenizer = trainBpeTokenizer(sourceCorpus, mergesLimit);
    const model = createLanguageModel(tokenizer.modelVocab.length, selectedArch, lr);

    tokenizerRef.current = tokenizer;
    modelRef.current = model;
    modelCorpusRef.current = sourceCorpus;
    modelArchRef.current = selectedArch;
    modelMergesRef.current = mergesLimit;

    setActiveTokenizer(tokenizer);
    setVocabSize(tokenizer.modelVocab.length);
    setMergeCount(tokenizer.merges.length);
    setParamCount(model.countParams());
    setHistory([]);
    setGeneratedAnswer('');
    setTopCandidates([]);
    setTrainError(null);
  };

  useEffect(() => {
    let mounted = true;
    tf.ready().then(() => {
      if (!mounted) return;
      setBackendName(tf.getBackend() || 'cpu');
      initFreshModel(corpus, arch, learningRate, bpeMergesLimit);
    });

    return () => {
      mounted = false;
      stopTrainingRef.current = true;
      stopGeneratingRef.current = true;
      if (modelRef.current) {
        modelRef.current.dispose();
        modelRef.current = null;
      }
    };
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, []);

  const currentEpoch = history.length > 0 ? history[history.length - 1].epoch : 0;
  const latestMetrics = history.length > 0 ? history[history.length - 1] : null;

  const ensureModelSynced = () => {
    if (
      !modelRef.current ||
      !tokenizerRef.current ||
      modelCorpusRef.current !== corpus ||
      modelArchRef.current !== arch ||
      modelMergesRef.current !== bpeMergesLimit
    ) {
      initFreshModel(corpus, arch, learningRate, bpeMergesLimit);
    }
  };

  const runTrainingEpochs = async (epochsToRun: number, resetFirst: boolean) => {
    const cleanText = corpus.trim();
    if (cleanText.length < 20) {
      setTrainError('Добавь хотя бы пару строчек диалога для обучения (минимум 20 символов).');
      return;
    }
    setTrainError(null);

    if (resetFirst) {
      initFreshModel(cleanText, arch, learningRate, bpeMergesLimit);
    } else {
      ensureModelSynced();
    }

    const model = modelRef.current;
    const tokenizer = tokenizerRef.current;
    if (!model || !tokenizer) return;

    model.compile({
      optimizer: tf.train.adam(learningRate),
      loss: 'categoricalCrossentropy',
      metrics: ['accuracy'],
    });

    setIsTraining(true);
    stopTrainingRef.current = false;

    const { xs, ys } = prepareTrainingTensors(cleanText, tokenizer);
    const startEpoch = resetFirst ? 0 : currentEpoch;

    try {
      await model.fit(xs, ys, {
        epochs: epochsToRun,
        batchSize: 32,
        shuffle: true,
        callbacks: {
          onEpochEnd: async (epochIdx, logs) => {
            const absEpoch = startEpoch + epochIdx + 1;
            const lossVal = typeof logs?.loss === 'number' ? logs.loss : 0;
            const accVal =
              typeof logs?.acc === 'number'
                ? logs.acc
                : typeof logs?.accuracy === 'number'
                ? logs.accuracy
                : 0;

            setHistory((prev) => [
              ...prev,
              { epoch: absEpoch, loss: lossVal, accuracy: accVal },
            ]);

            if (stopTrainingRef.current) {
              model.stopTraining = true;
            }
            await tf.nextFrame();
          },
        },
      });
    } catch (err) {
      setTrainError(
        err instanceof Error ? `Ошибка TensorFlow: ${err.message}` : 'Сбой при обучении модели.'
      );
    } finally {
      xs.dispose();
      ys.dispose();
      setIsTraining(false);
    }
  };

  const handleStopTraining = () => {
    stopTrainingRef.current = true;
  };

  const handleResetModel = () => {
    if (isTraining) {
      stopTrainingRef.current = true;
    }
    stopGeneratingRef.current = true;
    initFreshModel(corpus, arch, learningRate, bpeMergesLimit);
  };

  const handleSelectPreset = (presetId: string) => {
    const found = DATASET_PRESETS.find((p) => p.id === presetId);
    if (!found) return;
    if (isTraining) stopTrainingRef.current = true;
    stopGeneratingRef.current = true;

    setActivePresetId(found.id);
    setCorpus(found.corpus);
    setQuestion(found.quickPrompts[0]);
    initFreshModel(found.corpus, arch, learningRate, bpeMergesLimit);
  };

  const handleAppendTemplate = () => {
    const template =
      '\nПользователь: Твоё любимое число?\nНейросеть: 42! Или 0.0001, если это ошибка на тесте.';
    setCorpus((prev) => prev.trimEnd() + template);
  };

  const handleAskFull = async (customQuestion?: string) => {
    if (isGenerating) {
      stopGeneratingRef.current = true;
      return;
    }

    ensureModelSynced();
    const model = modelRef.current;
    const tokenizer = tokenizerRef.current;
    if (!model || !tokenizer) return;

    const qText = (customQuestion ?? question).trim() || 'Привет.';
    if (customQuestion !== undefined) {
      setQuestion(customQuestion);
    }

    setIsGenerating(true);
    stopGeneratingRef.current = false;
    setGeneratedAnswer('');

    const promptBase = buildInferencePrompt(qText);
    let accumulated = '';
    const maxTokens = 48;

    try {
      for (let i = 0; i < maxTokens; i++) {
        if (stopGeneratingRef.current) break;

        const step = await predictNextToken(
          model,
          promptBase + accumulated,
          tokenizer,
          temperature,
          i > 0
        );

        setTopCandidates(step.topCandidates);

        if (step.chosenToken === '\n') {
          break;
        }

        const candidateText = accumulated + step.chosenToken;
        if (hasSpeakerLeakPrefix(candidateText)) {
          accumulated = sanitizeGeneratedReply(candidateText);
          setGeneratedAnswer(accumulated);
          break;
        }

        accumulated = candidateText;
        setGeneratedAnswer(accumulated);

        // Smooth visible token-by-token streaming
        await new Promise((resolve) => setTimeout(resolve, 45));
      }

      const finalAnswer = sanitizeGeneratedReply(accumulated);
      setGeneratedAnswer(finalAnswer);

      if (finalAnswer.length > 0) {
        setChatHistory((prev) => [
          {
            id: `${Date.now()}-${Math.random().toString(36).slice(2, 6)}`,
            question: qText,
            answer: finalAnswer,
            epoch: currentEpoch,
            temperature,
            arch,
          },
          ...prev.slice(0, 9),
        ]);
      }
    } finally {
      setIsGenerating(false);
    }
  };

  const handleStepOneToken = async () => {
    if (isGenerating) return;
    ensureModelSynced();
    const model = modelRef.current;
    const tokenizer = tokenizerRef.current;
    if (!model || !tokenizer) return;

    const promptBase = buildInferencePrompt(question);
    const step = await predictNextToken(
      model,
      promptBase + generatedAnswer,
      tokenizer,
      temperature,
      generatedAnswer.length > 0
    );

    setTopCandidates(step.topCandidates);
    if (step.chosenToken !== '\n') {
      const nextText = generatedAnswer + step.chosenToken;
      if (!hasSpeakerLeakPrefix(nextText)) {
        setGeneratedAnswer(nextText);
      }
    }
  };

  const activePreset = DATASET_PRESETS.find((p) => p.id === activePresetId) ?? DATASET_PRESETS[0];

  const temperatureLabel =
    temperature <= 0.25
      ? 'Точно по примерам'
      : temperature <= 0.65
      ? 'Баланс и юмор'
      : 'Свободный бред';

  const epochReadinessLabel =
    currentEpoch === 0
      ? 'Веса случайные (будет каша)'
      : currentEpoch < 25
      ? 'Ранняя стадия (учит токены)'
      : 'Обучена (готова отвечать)';

  return (
    <div className="min-h-screen bg-[#F8FAFC] text-[#0F172A] flex flex-col">
      {/* Top Bar Contract: 3 zones separated by gap-8 */}
      <header className="bg-white border-b border-slate-200 sticky top-0 z-30">
        <div className="max-w-[1380px] mx-auto px-6 py-3.5 flex items-center justify-between gap-8">
          <a
            href="#top"
            className="font-display text-lg font-bold tracking-tight text-slate-900 whitespace-nowrap shrink-0"
          >
            НейроУгадайка
          </a>

          <nav className="hidden md:flex items-center gap-6 text-sm font-medium text-slate-600">
            <a
              href="#training"
              className="hover:text-slate-900 transition-colors whitespace-nowrap shrink-0"
            >
              Обучение
            </a>
            <a
              href="#inference"
              className="hover:text-slate-900 transition-colors whitespace-nowrap shrink-0"
            >
              BPE-токены
            </a>
            <a
              href="#history"
              className="hover:text-slate-900 transition-colors whitespace-nowrap shrink-0"
            >
              История ответов
            </a>
            <a
              href="#how-it-works"
              className="hover:text-slate-900 transition-colors whitespace-nowrap shrink-0"
            >
              Как это работает
            </a>
          </nav>

          <div className="flex items-center gap-3 shrink-0">
            <button
              type="button"
              onClick={handleResetModel}
              className="inline-flex items-center gap-2 px-4 py-2 text-xs font-semibold text-slate-700 bg-slate-100 hover:bg-slate-200 rounded-lg transition-colors whitespace-nowrap shrink-0 cursor-pointer"
            >
              <RotateCcw className="w-3.5 h-3.5" aria-hidden="true" />
              Сбросить веса
            </button>
          </div>
        </div>
      </header>

      <main id="top" className="flex-1 max-w-[1380px] w-full mx-auto px-6 py-8 space-y-8">
        {/* Intro Strip */}
        <section className="max-w-3xl space-y-3">
          <h1 className="font-display text-2xl sm:text-3xl lg:text-[34px] font-bold tracking-tight text-slate-900 leading-tight [text-wrap:balance]">
            Обучалка нейросети на TensorFlow с настоящей BPE-токенизацией
          </h1>
          <p className="text-base text-slate-600 leading-relaxed">
            Токенизатор сам находит частые слова и подслова, обучает модель на диалогах <span className="font-mono text-sm text-slate-800">Пользователь / Нейросеть</span>, а при ответе угадывает продолжение по токенам и останавливается ровно в конце реплики.
          </p>
          <div className="flex flex-wrap items-center gap-2 text-xs text-slate-500 pt-1 tabular-nums">
            <span>TensorFlow.js ({backendName})</span>
            <span aria-hidden="true">·</span>
            <span>BPE-словарь: {vocabSize || '—'} токенов ({mergeCount} слияний)</span>
            <span aria-hidden="true">·</span>
            <span>Параметры: {paramCount ? paramCount.toLocaleString('ru-RU') : '—'}</span>
            <span aria-hidden="true">·</span>
            <span className={currentEpoch >= 25 ? 'text-emerald-700 font-semibold' : 'text-amber-700 font-semibold'}>
              {epochReadinessLabel}
            </span>
          </div>
        </section>

        {/* Two-Zone Educational Sandbox */}
        <div className="grid grid-cols-1 lg:grid-cols-12 gap-6 items-start">
          {/* LEFT ZONE: Dataset + Training Controls + Loss Chart (5 cols) */}
          <section
            id="training"
            className="lg:col-span-5 bg-white border border-slate-200 rounded-xl p-6 space-y-6"
          >
            <div className="flex items-center justify-between gap-4">
              <div>
                <h2 className="font-display text-lg font-semibold text-slate-900">
                  01. Тренировочные диалоги
                </h2>
                <p className="text-xs text-slate-500 mt-0.5">
                  Из них автоматически строится словарь BPE-токенов
                </p>
              </div>
              <button
                type="button"
                onClick={handleAppendTemplate}
                disabled={isTraining}
                className="inline-flex items-center gap-1.5 px-3 py-1.5 text-xs font-medium text-sky-700 bg-sky-50 hover:bg-sky-100 rounded-lg transition-colors whitespace-nowrap shrink-0 cursor-pointer disabled:opacity-50"
              >
                <Plus className="w-3.5 h-3.5" aria-hidden="true" />
                Добавить пару
              </button>
            </div>

            {/* Preset Tabs */}
            <div className="flex flex-wrap items-center gap-1 p-1 bg-slate-100 rounded-lg">
              {DATASET_PRESETS.map((preset) => {
                const active = preset.id === activePresetId;
                return (
                  <button
                    key={preset.id}
                    type="button"
                    onClick={() => handleSelectPreset(preset.id)}
                    disabled={isTraining}
                    className={`flex-1 px-3 py-1.5 text-xs font-medium rounded-md transition-colors whitespace-nowrap shrink-0 cursor-pointer disabled:opacity-60 ${
                      active
                        ? 'bg-white text-slate-900 shadow-sm'
                        : 'text-slate-600 hover:text-slate-900'
                    }`}
                  >
                    {preset.label}
                  </button>
                );
              })}
            </div>

            <div>
              <label htmlFor="corpus-editor" className="sr-only">
                Текст диалогов для обучения
              </label>
              <textarea
                id="corpus-editor"
                value={corpus}
                onChange={(e) => setCorpus(e.target.value)}
                disabled={isTraining}
                rows={9}
                spellCheck={false}
                className="w-full font-mono text-xs leading-relaxed text-slate-800 bg-slate-50 border border-slate-200 rounded-lg p-3.5 focus:outline-none focus:ring-2 focus:ring-sky-500 focus:border-sky-500 disabled:opacity-70"
              />
              <div className="flex items-center justify-between text-xs text-slate-500 mt-1.5 tabular-nums">
                <span>{activePreset.description}</span>
                <span className="shrink-0 ml-2">{corpus.length} симв.</span>
              </div>
            </div>

            {/* Hyperparameters */}
            <div className="pt-4 border-t border-slate-200 space-y-4">
              <div className="flex items-center justify-between gap-2">
                <span className="inline-flex items-center gap-1.5 text-sm font-semibold text-slate-900">
                  <SlidersHorizontal className="w-4 h-4 text-slate-500" aria-hidden="true" />
                  Архитектура и BPE
                </span>
                <div className="flex items-center gap-1 p-0.5 bg-slate-100 rounded-lg">
                  <button
                    type="button"
                    disabled={isTraining}
                    onClick={() => {
                      setArch('conv1d');
                      initFreshModel(corpus, 'conv1d', learningRate, bpeMergesLimit);
                    }}
                    className={`px-2.5 py-1 text-xs font-medium rounded-md transition-colors whitespace-nowrap shrink-0 cursor-pointer ${
                      arch === 'conv1d'
                        ? 'bg-white text-slate-900 shadow-sm'
                        : 'text-slate-600 hover:text-slate-900'
                    }`}
                  >
                    Conv1D (Быстрая)
                  </button>
                  <button
                    type="button"
                    disabled={isTraining}
                    onClick={() => {
                      setArch('gru');
                      initFreshModel(corpus, 'gru', learningRate, bpeMergesLimit);
                    }}
                    className={`px-2.5 py-1 text-xs font-medium rounded-md transition-colors whitespace-nowrap shrink-0 cursor-pointer ${
                      arch === 'gru'
                        ? 'bg-white text-slate-900 shadow-sm'
                        : 'text-slate-600 hover:text-slate-900'
                    }`}
                  >
                    GRU (RNN)
                  </button>
                </div>
              </div>

              <div className="grid grid-cols-1 sm:grid-cols-3 gap-3.5">
                <div>
                  <div className="flex items-center justify-between text-xs mb-1.5">
                    <label htmlFor="epochs-slider" className="font-medium text-slate-700">
                      Эпохи
                    </label>
                    <span className="font-mono text-slate-900 font-semibold tabular-nums">
                      {targetEpochs}
                    </span>
                  </div>
                  <input
                    id="epochs-slider"
                    type="range"
                    min={15}
                    max={120}
                    step={5}
                    value={targetEpochs}
                    disabled={isTraining}
                    onChange={(e) => setTargetEpochs(Number(e.target.value))}
                    className="w-full accent-sky-600 cursor-pointer"
                  />
                </div>

                <div>
                  <div className="flex items-center justify-between text-xs mb-1.5">
                    <label htmlFor="lr-slider" className="font-medium text-slate-700">
                      Скорость (LR)
                    </label>
                    <span className="font-mono text-slate-900 font-semibold tabular-nums">
                      {learningRate.toFixed(3)}
                    </span>
                  </div>
                  <input
                    id="lr-slider"
                    type="range"
                    min={0.002}
                    max={0.02}
                    step={0.002}
                    value={learningRate}
                    disabled={isTraining}
                    onChange={(e) => setLearningRate(Number(e.target.value))}
                    className="w-full accent-sky-600 cursor-pointer"
                  />
                </div>

                <div>
                  <div className="flex items-center justify-between text-xs mb-1.5">
                    <label htmlFor="bpe-slider" className="font-medium text-slate-700">
                      Слияния BPE
                    </label>
                    <span className="font-mono text-slate-900 font-semibold tabular-nums">
                      {bpeMergesLimit}
                    </span>
                  </div>
                  <input
                    id="bpe-slider"
                    type="range"
                    min={40}
                    max={250}
                    step={10}
                    value={bpeMergesLimit}
                    disabled={isTraining}
                    onChange={(e) => {
                      const next = Number(e.target.value);
                      setBpeMergesLimit(next);
                      initFreshModel(corpus, arch, learningRate, next);
                    }}
                    className="w-full accent-sky-600 cursor-pointer"
                  />
                </div>
              </div>

              {trainError && (
                <div className="p-3 bg-red-50 border border-red-200 rounded-lg text-xs text-red-700">
                  {trainError}
                </div>
              )}

              <div className="flex flex-wrap items-center gap-2.5">
                {!isTraining ? (
                  <button
                    type="button"
                    onClick={() => runTrainingEpochs(targetEpochs, true)}
                    className="flex-1 inline-flex items-center justify-center gap-2 px-4 py-2.5 text-sm font-semibold text-white bg-sky-600 hover:bg-sky-700 rounded-lg transition-colors whitespace-nowrap shrink-0 cursor-pointer"
                  >
                    <Play className="w-4 h-4" aria-hidden="true" />
                    Обучить нейросеть
                  </button>
                ) : (
                  <button
                    type="button"
                    onClick={handleStopTraining}
                    className="flex-1 inline-flex items-center justify-center gap-2 px-4 py-2.5 text-sm font-semibold text-white bg-amber-600 hover:bg-amber-700 rounded-lg transition-colors whitespace-nowrap shrink-0 cursor-pointer"
                  >
                    <Square className="w-4 h-4" aria-hidden="true" />
                    Остановить ({currentEpoch} эп.)
                  </button>
                )}

                <button
                  type="button"
                  disabled={isTraining}
                  onClick={() => runTrainingEpochs(5, false)}
                  className="inline-flex items-center gap-1.5 px-3.5 py-2.5 text-xs font-semibold text-slate-700 bg-slate-100 hover:bg-slate-200 rounded-lg transition-colors whitespace-nowrap shrink-0 cursor-pointer disabled:opacity-50"
                  title="Доучить текущие веса ещё на 5 эпох"
                >
                  +5 эпох
                </button>
              </div>
            </div>

            {/* Live Metrics & Loss Chart */}
            <div className="pt-4 border-t border-slate-200 space-y-4">
              <div className="grid grid-cols-3 gap-3">
                <div className="bg-slate-50 border border-slate-200 rounded-lg p-3">
                  <div className="text-xs text-slate-500">Эпоха</div>
                  <div className="font-mono text-lg font-semibold text-slate-900 tabular-nums mt-0.5">
                    {currentEpoch}
                  </div>
                </div>
                <div className="bg-slate-50 border border-slate-200 rounded-lg p-3">
                  <div className="text-xs text-slate-500">Ошибка (Loss)</div>
                  <div className="font-mono text-lg font-semibold text-sky-700 tabular-nums mt-0.5">
                    {latestMetrics ? latestMetrics.loss.toFixed(3) : '—'}
                  </div>
                </div>
                <div className="bg-slate-50 border border-slate-200 rounded-lg p-3">
                  <div className="text-xs text-slate-500">Точность</div>
                  <div className="font-mono text-lg font-semibold text-emerald-700 tabular-nums mt-0.5">
                    {latestMetrics ? `${(latestMetrics.accuracy * 100).toFixed(1)}%` : '—'}
                  </div>
                </div>
              </div>

              <LossChart history={history} targetEpochs={targetEpochs} />
            </div>
          </section>

          {/* RIGHT ZONE: Question Input + Prompt Feed + Softmax Probabilities + Chat History (7 cols) */}
          <section id="inference" className="lg:col-span-7 space-y-6">
            {/* Ask & Generate Card */}
            <div className="bg-white border border-slate-200 rounded-xl p-6 space-y-5">
              <div className="flex flex-wrap items-center justify-between gap-3">
                <div>
                  <h2 className="font-display text-lg font-semibold text-slate-900">
                    02. Проверка ответа (по BPE-токенам)
                  </h2>
                  <p className="text-xs text-slate-500 mt-0.5">
                    Вопрос заворачивается в «Пользователь: … / Нейросеть: » и предсказывается по словам и подсловам
                  </p>
                </div>

                {currentEpoch === 0 && (
                  <button
                    type="button"
                    onClick={() => handleAskFull()}
                    className="inline-flex items-center gap-1.5 text-xs font-medium text-amber-700 hover:text-amber-800 underline underline-offset-4 cursor-pointer whitespace-nowrap shrink-0"
                  >
                    <Sparkles className="w-3.5 h-3.5" aria-hidden="true" />
                    Послушать бред до обучения
                  </button>
                )}
              </div>

              {/* Quick Test Buttons */}
              <div className="flex flex-wrap items-center gap-2">
                {activePreset.quickPrompts.map((promptText) => (
                  <button
                    key={promptText}
                    type="button"
                    onClick={() => handleAskFull(promptText)}
                    className={`px-3 py-1.5 text-xs font-medium rounded-lg border transition-colors whitespace-nowrap shrink-0 cursor-pointer ${
                      question === promptText
                        ? 'bg-sky-50 border-sky-300 text-sky-900'
                        : 'bg-white border-slate-200 text-slate-700 hover:bg-slate-50'
                    }`}
                  >
                    {promptText}
                  </button>
                ))}
              </div>

              {/* Question Form */}
              <form
                onSubmit={(e) => {
                  e.preventDefault();
                  handleAskFull();
                }}
                className="flex flex-col sm:flex-row gap-2.5"
              >
                <label htmlFor="question-input" className="sr-only">
                  Ваш вопрос нейросети
                </label>
                <input
                  id="question-input"
                  type="text"
                  value={question}
                  onChange={(e) => {
                    setQuestion(e.target.value);
                    setGeneratedAnswer('');
                  }}
                  placeholder="Напиши вопрос, например: Привет."
                  className="flex-1 px-4 py-2.5 text-sm bg-slate-50 border border-slate-200 rounded-lg text-slate-900 placeholder:text-slate-400 focus:outline-none focus:ring-2 focus:ring-sky-500 focus:border-sky-500"
                />
                <div className="flex items-center gap-2 shrink-0">
                  <button
                    type="submit"
                    className="inline-flex items-center justify-center gap-2 px-5 py-2.5 text-sm font-semibold text-white bg-slate-900 hover:bg-slate-800 rounded-lg transition-colors whitespace-nowrap shrink-0 cursor-pointer"
                  >
                    <Send className="w-4 h-4" aria-hidden="true" />
                    {isGenerating ? 'Стоп' : 'Спросить'}
                  </button>
                  <button
                    type="button"
                    onClick={handleStepOneToken}
                    disabled={isGenerating}
                    title="Угадать ровно один следующий BPE-токен"
                    className="inline-flex items-center justify-center gap-1.5 px-3.5 py-2.5 text-xs font-semibold text-slate-700 bg-slate-100 hover:bg-slate-200 rounded-lg transition-colors whitespace-nowrap shrink-0 cursor-pointer disabled:opacity-50"
                  >
                    <StepForward className="w-3.5 h-3.5" aria-hidden="true" />
                    +1 токен
                  </button>
                </div>
              </form>

              {/* Temperature Slider */}
              <div className="p-3.5 bg-slate-50 border border-slate-200 rounded-lg">
                <div className="flex flex-wrap items-center justify-between gap-2 text-xs mb-1.5">
                  <label htmlFor="temp-slider" className="font-semibold text-slate-800">
                    Температура генерации (креативность)
                  </label>
                  <span className="font-mono text-slate-700 tabular-nums">
                    {temperature.toFixed(2)} · {temperatureLabel}
                  </span>
                </div>
                <input
                  id="temp-slider"
                  type="range"
                  min={0.1}
                  max={1.5}
                  step={0.05}
                  value={temperature}
                  onChange={(e) => setTemperature(Number(e.target.value))}
                  className="w-full accent-sky-600 cursor-pointer"
                />
              </div>

              {/* Raw Prompt Feed + BPE Tokens + Top-5 Softmax Inspector */}
              <PromptFeedInspector
                question={question}
                generatedAnswer={generatedAnswer}
                isGenerating={isGenerating}
                topCandidates={topCandidates}
                epoch={currentEpoch}
                temperature={temperature}
                tokenizer={activeTokenizer}
              />
            </div>

            {/* Session Dialogue History */}
            <div id="history" className="bg-white border border-slate-200 rounded-xl p-6 space-y-4">
              <div className="flex items-center justify-between gap-4">
                <div>
                  <h2 className="font-display text-lg font-semibold text-slate-900">
                    03. Дневник эволюции ответов
                  </h2>
                  <p className="text-xs text-slate-500 mt-0.5">
                    Сравни, как менялись ответы одной и той же модели от нулевой эпохи к финальной
                  </p>
                </div>
                {chatHistory.length > 0 && (
                  <button
                    type="button"
                    onClick={() => setChatHistory([])}
                    className="text-xs font-medium text-slate-500 hover:text-slate-900 whitespace-nowrap shrink-0 cursor-pointer"
                  >
                    Очистить
                  </button>
                )}
              </div>

              {chatHistory.length > 0 ? (
                <div className="divide-y divide-slate-200">
                  {chatHistory.map((item) => (
                    <div key={item.id} className="py-3.5 first:pt-0 last:pb-0 space-y-1.5">
                      <div className="flex items-center justify-between gap-2 text-xs text-slate-500 tabular-nums">
                        <span>
                          Эпоха {item.epoch} · Температура {item.temperature.toFixed(2)} ·{' '}
                          {item.arch === 'conv1d' ? 'Conv1D' : 'GRU'}
                        </span>
                      </div>
                      <div className="text-sm text-slate-700">
                        <span className="font-semibold text-slate-900">Пользователь:</span>{' '}
                        {item.question}
                      </div>
                      <div className="text-sm text-sky-900 bg-sky-50/60 border border-sky-100 rounded-lg px-3 py-2">
                        <span className="font-semibold text-sky-700">Нейросеть:</span>{' '}
                        {item.answer}
                      </div>
                    </div>
                  ))}
                </div>
              ) : (
                <div className="py-6 px-4 bg-slate-50 border border-slate-200 rounded-lg text-xs text-slate-500 text-center">
                  Задай первый вопрос на 0-й эпохе, потом нажми «Обучить нейросеть» и задай тот же вопрос снова — разница будет видна сразу.
                </div>
              )}
            </div>
          </section>
        </div>

        {/* Educational Explainer Footer Section */}
        <section
          id="how-it-works"
          className="bg-white border border-slate-200 rounded-xl p-6 space-y-5"
        >
          <div className="flex items-center gap-2.5">
            <Brain className="w-5 h-5 text-sky-600" aria-hidden="true" />
            <h2 className="font-display text-lg font-semibold text-slate-900">
              Как устроена BPE-токенизация и угадывание ответа?
            </h2>
          </div>

          <div className="grid grid-cols-1 md:grid-cols-3 gap-6">
            <div className="space-y-1.5">
              <h3 className="text-sm font-semibold text-slate-900">
                1. Сборка BPE-словаря
              </h3>
              <p className="text-sm text-slate-600 leading-relaxed">
                Алгоритм Byte-Pair Encoding находит самые частые пары символов и склеивает их в целые слова и корни (<span className="font-mono text-xs text-slate-800">Привет</span>, <span className="font-mono text-xs text-slate-800">дела</span>). Редкие слова разбиваются на знакомые кусочки без потери смысла.
              </p>
            </div>

            <div className="space-y-1.5">
              <h3 className="text-sm font-semibold text-slate-900">
                2. Трюк с подстановкой промпта
              </h3>
              <p className="text-sm text-slate-600 leading-relaxed">
                Когда ты вводишь вопрос, он превращается в последовательность ID токенов для строки <span className="font-mono text-xs text-slate-800">Пользователь: …\nНейросеть: </span> — модель учится продолжать именно реплику бота.
              </p>
            </div>

            <div className="space-y-1.5">
              <h3 className="text-sm font-semibold text-slate-900">
                3. Контроль границ реплики
              </h3>
              <p className="text-sm text-slate-600 leading-relaxed">
                Символ переноса строки <span className="font-mono text-xs text-slate-800">↵</span> работает как стоп-сигнал, а токены с ролью «Пользователь» заблокированы при генерации, чтобы нейросеть не отвечала сама себе.
              </p>
            </div>
          </div>
        </section>
      </main>

      <footer className="border-t border-slate-200 bg-white mt-8">
        <div className="max-w-[1380px] mx-auto px-6 py-4 flex flex-wrap items-center justify-between gap-4 text-xs text-slate-500">
          <span>НейроУгадайка · Интерактивная лаборатория TensorFlow.js</span>
          <span>Все вычисления выполняются локально в вашем браузере</span>
        </div>
      </footer>
    </div>
  );
}
