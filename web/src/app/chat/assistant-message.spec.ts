import { TestBed } from '@angular/core/testing';

import { AskResult } from '../core/api.models';
import { answerBody, labelReading, parseAnswer } from '../core/answer-format';
import { AssistantMessage } from '../core/chat.store';
import { AssistantMessageView } from './assistant-message';

function message(result: Partial<AskResult>): AssistantMessage {
  const full: AskResult = {
    answer: '',
    citations: [],
    providers: [],
    route: 'care',
    refused: false,
    trace: [],
    ...result,
  };
  return {
    kind: 'assistant',
    id: 1,
    result: full,
    blocks: parseAnswer(answerBody(full.answer)),
    reading: labelReading(full),
  };
}

async function render(m: AssistantMessage) {
  const fixture = TestBed.createComponent(AssistantMessageView);
  fixture.componentRef.setInput('message', m);
  fixture.componentRef.setInput('symbols', new Map());
  await fixture.whenStable();
  return { fixture, el: fixture.nativeElement as HTMLElement };
}

describe('AssistantMessageView', () => {
  it('renders citations as buttons without a space before punctuation', async () => {
    const { fixture, el } = await render(
      message({
        answer: 'Lavez à 30 °C [1].\n\nSources :\n[1] Laine — Lavage',
        citations: [
          {
            number: 1,
            chunk_id: 'c1',
            doc_id: 'd',
            title: 'Laine',
            section: 'Lavage',
            source: 'laine.md',
            excerpt: 'Laver à froid.',
          },
        ],
      }),
    );
    expect(el.querySelector('.body p')?.textContent).toBe('Lavez à 30 °C 1.');
    const cite = el.querySelector<HTMLButtonElement>('.cite')!;
    expect(el.querySelector('blockquote')).toBeNull();
    expect(cite.getAttribute('aria-expanded')).toBe('false');
    cite.click();
    await fixture.whenStable();
    expect(cite.getAttribute('aria-expanded')).toBe('true');
    expect(el.querySelector('blockquote')?.textContent).toBe('Laver à froid.');
  });

  it('marks providers as fictional and refusals as information', async () => {
    const { el } = await render(
      message({
        refused: true,
        answer: 'Je ne sais pas.',
        providers: [
          {
            name: 'Atelier Test',
            service_type: 'cobbler',
            city: 'Lyon',
            price_min_eur: '10.00',
            price_max_eur: '25.00',
            lead_time_days: 3,
            materials: [],
            is_fictional: true,
          },
        ],
      }),
    );
    expect(el.querySelector('.answer.refused')).not.toBeNull();
    expect(el.querySelector('.providers .badge')?.textContent).toContain('fictives');
    expect(el.querySelector('.provider .name')?.textContent).toBe('Atelier Test');
  });

  it('credits OpenStreetMap and never shows an unknown price', async () => {
    const { el } = await render(
      message({
        providers: [
          {
            name: 'Cordonnerie A',
            service_type: 'cobbler',
            city: 'Paris',
            price_min_eur: null,
            price_max_eur: null,
            lead_time_days: null,
            materials: ['leather'],
            is_fictional: false,
            address: '3 rue X, 75001',
            source: 'OpenStreetMap',
          },
        ],
      }),
    );
    expect(el.querySelector('.providers .badge')?.textContent).toContain('OpenStreetMap');
    expect(el.querySelector('.provider .address')?.textContent).toBe('3 rue X, 75001');
    expect(el.querySelector('.provider .facts')?.textContent).not.toContain('€');
  });
});
