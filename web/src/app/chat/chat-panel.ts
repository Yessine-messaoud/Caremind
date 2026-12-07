import {
  Component,
  ElementRef,
  computed,
  effect,
  inject,
  input,
  signal,
  viewChild,
} from '@angular/core';

import { ChatStore, loadPhoto } from '../core/chat.store';
import { I18n } from '../core/i18n';
import { AssistantMessageView } from './assistant-message';
import { Thinking } from './thinking';

@Component({
  selector: 'app-chat-panel',
  imports: [AssistantMessageView, Thinking],
  templateUrl: './chat-panel.html',
  styleUrl: './chat-panel.scss',
})
export class ChatPanel {
  readonly expert = input(false);

  protected readonly store = inject(ChatStore);
  protected readonly i18n = inject(I18n);
  protected readonly draft = signal('');
  protected readonly photoError = signal(false);
  protected readonly canSend = computed(() => this.draft().trim().length > 0 && !this.store.busy());

  private readonly log = viewChild<ElementRef<HTMLElement>>('log');
  private readonly field = viewChild<ElementRef<HTMLTextAreaElement>>('field');

  constructor() {
    // Follow the conversation: scroll to the newest message or progress block.
    effect(() => {
      this.store.messages();
      this.store.busy();
      queueMicrotask(() => {
        const el = this.log()?.nativeElement;
        el?.scrollTo({ top: el.scrollHeight, behavior: 'smooth' });
      });
    });
  }

  /** Put a question in the field (from the 3D view or an example) and send it. */
  send(text = this.draft(), city: string | null = this.store.city()): void {
    if (!text.trim() || this.store.busy()) return;
    if (city !== this.store.city()) this.store.city.set(city);
    void this.store.ask(text, city);
    this.draft.set('');
    this.resize();
  }

  focusPhoto(): void {
    document.getElementById('photo-input')?.click();
  }

  protected onKey(event: KeyboardEvent): void {
    if (event.key === 'Enter' && !event.shiftKey && !event.isComposing) {
      event.preventDefault();
      this.send();
    }
  }

  protected onInput(value: string): void {
    this.draft.set(value);
    this.resize();
  }

  protected async onPhoto(input: HTMLInputElement): Promise<void> {
    const file = input.files?.[0];
    input.value = '';
    if (!file) return;
    try {
      this.store.photo.set(await loadPhoto(file));
      this.photoError.set(false);
      this.field()?.nativeElement.focus();
    } catch {
      this.photoError.set(true);
    }
  }

  protected onCity(value: string): void {
    this.store.city.set(value || null);
  }

  private resize(): void {
    const el = this.field()?.nativeElement;
    if (!el) return;
    el.style.height = 'auto';
    el.style.height = `${Math.min(el.scrollHeight, 160)}px`;
    el.style.overflowY = el.scrollHeight > 160 ? 'auto' : 'hidden';
  }
}
