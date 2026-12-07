import { DecimalPipe, NgTemplateOutlet } from '@angular/common';
import { Component, computed, inject, input, signal } from '@angular/core';

import { Citation, SymbolInfo } from '../core/api.models';
import { totalLatencyMs, totalTokens } from '../core/answer-format';
import { materialName } from '../core/garment';
import { AssistantMessage } from '../core/chat.store';
import { I18n } from '../core/i18n';

const SERVICE_LABELS: Record<string, { fr: string; en: string }> = {
  dry_cleaning: { fr: 'Pressing', en: 'Dry cleaning' },
  alterations: { fr: 'Retouches', en: 'Alterations' },
  cobbler: { fr: 'Cordonnerie', en: 'Cobbler' },
  repair: { fr: 'Réparation', en: 'Repair' },
};

/** One answer: text with clickable citations, source cards, label reading, providers, trace. */
@Component({
  selector: 'app-assistant-message',
  imports: [DecimalPipe, NgTemplateOutlet],
  templateUrl: './assistant-message.html',
  styleUrl: './assistant-message.scss',
})
export class AssistantMessageView {
  readonly message = input.required<AssistantMessage>();
  readonly symbols = input.required<Map<string, SymbolInfo>>();
  readonly expert = input(false);
  readonly symbolsUsed = input(false);

  protected readonly i18n = inject(I18n);
  protected readonly openSource = signal<number | null>(null);
  protected readonly serviceLabels = SERVICE_LABELS;

  protected readonly result = computed(() => this.message().result);
  protected readonly citations = computed(() => this.result().citations);
  protected readonly latency = computed(() => totalLatencyMs(this.result()));
  protected readonly tokens = computed(() => totalTokens(this.result()));
  protected readonly routeLabel = computed(() => {
    const route = this.result().route;
    return route ? (this.i18n.t().routes[route] ?? route) : '—';
  });
  protected readonly readSymbols = computed(() =>
    (this.message().reading?.symbols ?? []).map(
      (code) => this.symbols().get(code) ?? { code, category: '', name: code, meaning: '' },
    ),
  );

  protected toggle(n: number): void {
    this.openSource.update((open) => (open === n ? null : n));
    if (this.openSource() !== null) {
      queueMicrotask(() =>
        document
          .getElementById(this.sourceId(n))
          ?.scrollIntoView?.({ behavior: 'smooth', block: 'nearest' }),
      );
    }
  }

  protected sourceId(n: number): string {
    return `src-${this.message().id}-${n}`;
  }

  protected citation(n: number): Citation | undefined {
    return this.citations().find((c) => c.number === n);
  }

  protected price(value: string | number): number {
    return Number(value);
  }

  protected anyFictional(): boolean {
    return this.result().providers.some((p) => p.is_fictional);
  }

  protected material(code: string): string {
    return materialName(code, this.i18n.lang());
  }

  protected stepLabel(name: string): string {
    return this.i18n.t().steps[name] ?? name;
  }
}
