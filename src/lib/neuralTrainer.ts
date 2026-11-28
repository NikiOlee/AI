import * as tf from '@tensorflow/tfjs';

export type ModelArchitecture = 'conv1d' | 'gru';

export interface Vocab {
  chars: string[];
  charToIdx: Record<string, number>;
  idxToChar: Record<number, string>;
  padToken: string;
}

export interface TrainingMetrics {
  epoch: number;
  loss: number;
  accuracy: number;
}

export interface TokenCandidate {
  char: string;
  displayChar: string;
  probability: number;
}

export interface StepPrediction {
  chosenChar: string;
  topCandidates: TokenCandidate[];
  contextWindow: string;
}

export const SEQ_LEN = 32;
export const PAD_TOKEN = '\0';

export function formatDisplayChar(ch: string): string {
  if (ch === '\n') return '↵ (новая строка)';
  if (ch === ' ') return '␣ (пробел)';
  if (ch === '\t') return '⇥ (таб)';
  return ch;
}

export function buildVocab(corpus: string): Vocab {
  const unique = Array.from(new Set(corpus.split(''))).filter((c) => c !== PAD_TOKEN);
  // Ensure newline and space exist so dialogue turn boundaries work
  if (!unique.includes('\n')) unique.push('\n');
  if (!unique.includes(' ')) unique.push(' ');

  const chars = [PAD_TOKEN, ...unique];
  const charToIdx: Record<string, number> = {};
  const idxToChar: Record<number, string> = {};

  chars.forEach((ch, idx) => {
    charToIdx[ch] = idx;
    idxToChar[idx] = ch;
  });

  return { chars, charToIdx, idxToChar, padToken: PAD_TOKEN };
}

export function encodeContextWindow(
  text: string,
  vocab: Vocab,
  seqLen: number = SEQ_LEN
): { indices: number[]; windowText: string } {
  const sliced = text.slice(-seqLen);
  const padCount = Math.max(0, seqLen - sliced.length);
  const indices: number[] = [];

  for (let i = 0; i < padCount; i++) {
    indices.push(0);
  }
  for (let i = 0; i < sliced.length; i++) {
    const ch = sliced[i];
    if (vocab.charToIdx[ch] !== undefined) {
      indices.push(vocab.charToIdx[ch]);
    } else {
      // Fallback unknown characters to space or pad
      indices.push(vocab.charToIdx[' '] ?? 0);
    }
  }

  return { indices, windowText: sliced };
}

export function prepareTrainingTensors(
  corpus: string,
  vocab: Vocab,
  seqLen: number = SEQ_LEN
): { xs: tf.Tensor2D; ys: tf.Tensor2D; sampleCount: number } {
  const cleanCorpus = corpus.trim();
  const numSamples = Math.max(1, cleanCorpus.length - 1);
  const xFlat = new Int32Array(numSamples * seqLen);
  const yIndices = new Int32Array(numSamples);

  for (let i = 1; i < cleanCorpus.length; i++) {
    const start = Math.max(0, i - seqLen);
    const prefix = cleanCorpus.slice(start, i);
    const padCount = seqLen - prefix.length;
    const rowOffset = (i - 1) * seqLen;

    for (let p = 0; p < padCount; p++) {
      xFlat[rowOffset + p] = 0;
    }
    for (let j = 0; j < prefix.length; j++) {
      xFlat[rowOffset + padCount + j] = vocab.charToIdx[prefix[j]] ?? 0;
    }

    const targetChar = cleanCorpus[i];
    yIndices[i - 1] = vocab.charToIdx[targetChar] ?? 0;
  }

  const xs = tf.tensor2d(Array.from(xFlat), [numSamples, seqLen], 'int32');
  const ys = tf.tidy(() => {
    const idxTensor = tf.tensor1d(Array.from(yIndices), 'int32');
    return tf.oneHot(idxTensor, vocab.chars.length) as tf.Tensor2D;
  });

  return { xs, ys, sampleCount: numSamples };
}

export function createLanguageModel(
  vocabSize: number,
  arch: ModelArchitecture,
  learningRate: number,
  seqLen: number = SEQ_LEN
): tf.Sequential {
  const model = tf.sequential();

  if (arch === 'conv1d') {
    model.add(
      tf.layers.embedding({
        inputDim: vocabSize,
        outputDim: 20,
        inputLength: seqLen,
      })
    );
    model.add(
      tf.layers.conv1d({
        filters: 64,
        kernelSize: 3,
        strides: 1,
        padding: 'valid',
        activation: 'relu',
      })
    );
    model.add(
      tf.layers.conv1d({
        filters: 32,
        kernelSize: 3,
        strides: 1,
        padding: 'valid',
        activation: 'relu',
      })
    );
    model.add(tf.layers.flatten());
    model.add(tf.layers.dense({ units: 128, activation: 'relu' }));
    model.add(tf.layers.dense({ units: vocabSize, activation: 'softmax' }));
  } else {
    model.add(
      tf.layers.embedding({
        inputDim: vocabSize,
        outputDim: 24,
        inputLength: seqLen,
      })
    );
    model.add(
      tf.layers.gru({
        units: 96,
        returnSequences: false,
      })
    );
    model.add(tf.layers.dense({ units: vocabSize, activation: 'softmax' }));
  }

  model.compile({
    optimizer: tf.train.adam(learningRate),
    loss: 'categoricalCrossentropy',
    metrics: ['accuracy'],
  });

  return model;
}

export async function predictNextCharacter(
  model: tf.LayersModel,
  fullContext: string,
  vocab: Vocab,
  temperature: number,
  seqLen: number = SEQ_LEN
): Promise<StepPrediction> {
  const { indices, windowText } = encodeContextWindow(fullContext, vocab, seqLen);

  const inputTensor = tf.tensor2d([indices], [1, seqLen], 'int32');
  const predictionTensor = model.predict(inputTensor) as tf.Tensor;
  const rawProbs = await predictionTensor.data();

  inputTensor.dispose();
  predictionTensor.dispose();

  const vocabSize = vocab.chars.length;
  const temp = Math.max(0.05, temperature);

  // Compute temperature-scaled softmax probabilities (skipping PAD index 0)
  const scaled = new Float64Array(vocabSize);
  let sum = 0;

  if (temp <= 0.08) {
    let bestIdx = 1;
    let bestVal = -1;
    for (let i = 1; i < vocabSize; i++) {
      if (rawProbs[i] > bestVal) {
        bestVal = rawProbs[i];
        bestIdx = i;
      }
    }
    for (let i = 1; i < vocabSize; i++) {
      scaled[i] = rawProbs[i];
      sum += rawProbs[i];
    }
    const chosenChar = vocab.idxToChar[bestIdx] ?? ' ';
    const topCandidates = extractTopCandidates(scaled, sum, vocab, 5);
    return { chosenChar, topCandidates, contextWindow: windowText };
  }

  // Numerical stability with max logit subtraction
  let maxLogit = -Infinity;
  const logits = new Float64Array(vocabSize);
  for (let i = 1; i < vocabSize; i++) {
    const logit = Math.log(Math.max(rawProbs[i], 1e-9)) / temp;
    logits[i] = logit;
    if (logit > maxLogit) maxLogit = logit;
  }

  for (let i = 1; i < vocabSize; i++) {
    const val = Math.exp(logits[i] - maxLogit);
    scaled[i] = val;
    sum += val;
  }

  // Sample from scaled distribution
  let r = Math.random() * sum;
  let chosenIdx = 1;
  for (let i = 1; i < vocabSize; i++) {
    r -= scaled[i];
    if (r <= 0) {
      chosenIdx = i;
      break;
    }
  }

  const chosenChar = vocab.idxToChar[chosenIdx] ?? ' ';
  const topCandidates = extractTopCandidates(scaled, sum, vocab, 5);

  return { chosenChar, topCandidates, contextWindow: windowText };
}

function extractTopCandidates(
  scaled: Float64Array,
  sum: number,
  vocab: Vocab,
  limit: number
): TokenCandidate[] {
  const list: TokenCandidate[] = [];
  const safeSum = sum > 0 ? sum : 1;

  for (let i = 1; i < vocab.chars.length; i++) {
    const ch = vocab.idxToChar[i];
    list.push({
      char: ch,
      displayChar: formatDisplayChar(ch),
      probability: scaled[i] / safeSum,
    });
  }

  list.sort((a, b) => b.probability - a.probability);
  return list.slice(0, limit);
}

export function buildInferencePrompt(question: string): string {
  const cleaned = question.trim() || 'Привет.';
  return `Пользователь: ${cleaned}\nНейросеть: `;
}
