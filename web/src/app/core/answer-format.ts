/**
 * Turns the API answer text into a small structure the template renders safely
 * (no innerHTML): paragraphs and lists of inline segments, with [n] citations as buttons.
 */
import { AskResult, LabelReading } from './api.models';

export type Inline =
  | { kind: 'text'; text: string }
  | { kind: 'bold'; text: string }
  | { kind: 'cite'; n: number };

export type Block =
  | { kind: 'paragraph'; inlines: Inline[] }
  | { kind: 'list'; items: Inline[][] };

const SOURCE_HEADERS = ['\n\nSources :', '\n\nSources:'];
const PROVIDER_HEADERS = [
  '\n\nPrestataires suggérés (données fictives de démonstration) :',
  '\n\nSuggested providers (fictional demo data):',
];

/**
 * The answer without the appended source list and provider block (both shown as cards).
 * Same rule as `caremind.demo.answer_body`: what follows the source list (a city hint) stays.
 */
export function answerBody(answer: string): string {
  let text = answer;
  for (const header of PROVIDER_HEADERS) {
    text = text.split(header)[0];
  }
  for (const header of SOURCE_HEADERS) {
    const at = text.indexOf(header);
    if (at >= 0) {
      const after = text.slice(at + header.length);
      const gap = after.indexOf('\n\n');
      const tail = gap >= 0 ? after.slice(gap + 2) : '';
      return `${text.slice(0, at)}\n\n${tail}`.trim();
    }
  }
  return text.trim();
}

/** `**bold**` and `[1]`, `[1][2]`, `[1, 2]` citations; everything else is plain text. */
export function parseInline(line: string): Inline[] {
  const out: Inline[] = [];
  const pattern = /\*\*(.+?)\*\*|\[(\d+(?:\s*,\s*\d+)*)\]/g;
  let last = 0;
  for (const match of line.matchAll(pattern)) {
    const index = match.index ?? 0;
    if (index > last) out.push({ kind: 'text', text: line.slice(last, index) });
    if (match[1] !== undefined) {
      out.push({ kind: 'bold', text: match[1] });
    } else {
      for (const n of match[2].split(',')) out.push({ kind: 'cite', n: Number(n.trim()) });
    }
    last = index + match[0].length;
  }
  if (last < line.length) out.push({ kind: 'text', text: line.slice(last) });
  return out;
}

const LIST_ITEM = /^\s*(?:[-*•]|\d+[.)])\s+/;

export function parseAnswer(text: string): Block[] {
  const blocks: Block[] = [];
  for (const chunk of text.split(/\n{2,}/)) {
    const lines = chunk.split('\n').filter((l) => l.trim() !== '');
    if (lines.length === 0) continue;
    let paragraph: string[] = [];
    let items: Inline[][] = [];
    const flushParagraph = () => {
      if (paragraph.length) blocks.push({ kind: 'paragraph', inlines: parseInline(paragraph.join(' ')) });
      paragraph = [];
    };
    const flushList = () => {
      if (items.length) blocks.push({ kind: 'list', items });
      items = [];
    };
    for (const line of lines) {
      if (LIST_ITEM.test(line)) {
        flushParagraph();
        items.push(parseInline(line.replace(LIST_ITEM, '')));
      } else {
        flushList();
        paragraph.push(line.trim());
      }
    }
    flushParagraph();
    flushList();
  }
  return blocks;
}

/** The label reading traced by `read_label`, if the question came with a photo. */
export function labelReading(result: AskResult): LabelReading | null {
  const step = result.trace.find((s) => s.name === 'tool:read_label');
  if (!step) return null;
  const d = step.details as Partial<LabelReading>;
  return { composition: d.composition ?? [], symbols: d.symbols ?? [] };
}

export function totalLatencyMs(result: AskResult): number {
  return result.trace.reduce((sum, s) => sum + s.latency_ms, 0);
}

export function totalTokens(result: AskResult): number {
  return result.trace.reduce((sum, s) => sum + (s.input_tokens ?? 0) + (s.output_tokens ?? 0), 0);
}
