import { AskResult } from './api.models';
import { answerBody, labelReading, parseAnswer, parseInline } from './answer-format';

describe('answerBody', () => {
  it('drops the source list and keeps a hint that follows it', () => {
    const answer = 'Lavez à 30 °C [1].\n\nSources :\n[1] Laine — Lavage\n\nIndiquez votre ville.';
    expect(answerBody(answer)).toBe('Lavez à 30 °C [1].\n\nIndiquez votre ville.');
  });

  it('drops the provider block (shown as cards)', () => {
    const answer =
      'Confiez-la à un cordonnier [1].\n\nSources :\n[1] Cuir\n\n' +
      'Prestataires suggérés (données fictives de démonstration) :\n- Atelier (Paris)';
    expect(answerBody(answer)).toBe('Confiez-la à un cordonnier [1].');
  });

  it('leaves an answer without sources unchanged', () => {
    expect(answerBody('Je ne peux pas répondre.')).toBe('Je ne peux pas répondre.');
  });
});

describe('parseInline', () => {
  it('splits bold text and citations', () => {
    expect(parseInline('**Lavage** : 30 °C [1][2].')).toEqual([
      { kind: 'bold', text: 'Lavage' },
      { kind: 'text', text: ' : 30 °C ' },
      { kind: 'cite', n: 1 },
      { kind: 'cite', n: 2 },
      { kind: 'text', text: '.' },
    ]);
  });

  it('reads grouped citations', () => {
    expect(parseInline('ok [1, 3]')).toEqual([
      { kind: 'text', text: 'ok ' },
      { kind: 'cite', n: 1 },
      { kind: 'cite', n: 3 },
    ]);
  });
});

describe('parseAnswer', () => {
  it('builds paragraphs and lists', () => {
    const blocks = parseAnswer('Suivez ces étapes :\n- Lavez [1]\n- Séchez à plat\n\nFin.');
    expect(blocks.map((b) => b.kind)).toEqual(['paragraph', 'list', 'paragraph']);
    const list = blocks[1];
    expect(list.kind === 'list' && list.items.length).toBe(2);
  });
});

describe('labelReading', () => {
  it('reads the read_label trace step', () => {
    const result: AskResult = {
      answer: '',
      citations: [],
      providers: [],
      route: 'label',
      refused: false,
      trace: [
        {
          name: 'tool:read_label',
          latency_ms: 1,
          input_tokens: null,
          output_tokens: null,
          details: { composition: [{ material: 'cotton', percent: 100 }], symbols: ['wash_30'] },
        },
      ],
    };
    expect(labelReading(result)).toEqual({
      composition: [{ material: 'cotton', percent: 100 }],
      symbols: ['wash_30'],
    });
    expect(labelReading({ ...result, trace: [] })).toBeNull();
  });
});
