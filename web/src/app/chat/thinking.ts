import { DecimalPipe } from '@angular/common';
import { Component, DestroyRef, computed, inject, input, signal } from '@angular/core';

import { I18n } from '../core/i18n';

/** Typical duration of each stage (s) on the local setup: the progress is an estimate. */
const STAGE_SECONDS = { text: [4, 5], photo: [15, 5] };

/** Pipeline progress while /ask runs (the API is not streamed: stages advance on time). */
@Component({
  selector: 'app-thinking',
  imports: [DecimalPipe],
  template: `
    <div class="thinking" role="status" aria-live="polite">
      <ol>
        @for (label of steps(); track $index) {
          <li [class.done]="$index < current()" [class.active]="$index === current()">
            <span class="mark" aria-hidden="true">
              @if ($index < current()) {
                ✓
              }
            </span>
            {{ label }}
          </li>
        }
      </ol>
      <span class="clock">{{ elapsed() | number: '1.0-0' }} s</span>
    </div>
  `,
  styles: `
    .thinking {
      display: flex;
      align-items: flex-start;
      justify-content: space-between;
      gap: 12px;
      padding: 12px 14px;
      border-radius: var(--radius);
      background: var(--surface-2);
    }
    ol {
      display: grid;
      gap: 6px;
      margin: 0;
      padding: 0;
      list-style: none;
      font-size: 0.9rem;
      color: var(--ink-soft);
    }
    li {
      display: flex;
      align-items: center;
      gap: 8px;
    }
    li.active {
      color: var(--ink);
      font-weight: 600;
    }
    .mark {
      display: grid;
      place-items: center;
      width: 18px;
      height: 18px;
      border-radius: 50%;
      border: 2px solid var(--line);
      font-size: 0.7rem;
      color: var(--on-accent);
    }
    .done .mark {
      background: var(--ok);
      border-color: var(--ok);
    }
    .active .mark {
      border-color: var(--accent);
      border-top-color: transparent;
      animation: spin 0.9s linear infinite;
    }
    .clock {
      font-variant-numeric: tabular-nums;
      font-size: 0.8rem;
      color: var(--ink-soft);
    }
    @keyframes spin {
      to {
        transform: rotate(360deg);
      }
    }
    @media (prefers-reduced-motion: reduce) {
      .active .mark {
        animation: none;
        border-top-color: var(--accent);
      }
    }
  `,
})
export class Thinking {
  readonly withPhoto = input(false);
  protected readonly i18n = inject(I18n);
  protected readonly elapsed = signal(0);

  protected readonly steps = computed(() =>
    this.withPhoto() ? this.i18n.t().thinkingPhoto : this.i18n.t().thinking,
  );
  protected readonly current = computed(() => {
    const stages = STAGE_SECONDS[this.withPhoto() ? 'photo' : 'text'];
    let t = this.elapsed();
    for (let i = 0; i < stages.length; i++) {
      if (t < stages[i]) return i;
      t -= stages[i];
    }
    return stages.length;
  });

  constructor() {
    const start = performance.now();
    const timer = setInterval(() => this.elapsed.set((performance.now() - start) / 1000), 250);
    inject(DestroyRef).onDestroy(() => clearInterval(timer));
  }
}
