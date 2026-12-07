import { Injectable, computed, inject, signal } from '@angular/core';
import { firstValueFrom } from 'rxjs';

import { AskResult, LabelReading, Meta } from './api.models';
import { ApiError, ApiErrorKind, ApiService } from './api.service';
import { Block, answerBody, labelReading, parseAnswer } from './answer-format';

export interface UserMessage {
  kind: 'user';
  id: number;
  text: string;
  imageUrl: string | null;
}

export interface AssistantMessage {
  kind: 'assistant';
  id: number;
  result: AskResult;
  blocks: Block[];
  reading: LabelReading | null;
}

export interface ErrorMessage {
  kind: 'error';
  id: number;
  error: ApiErrorKind;
  detail: string;
}

export type Message = UserMessage | AssistantMessage | ErrorMessage;

export interface Photo {
  /** data URL, downscaled: sent to the API and shown as a thumbnail. */
  dataUrl: string;
  name: string;
}

const MAX_PHOTO_SIDE = 1600;

/** Downscale a photo in the browser (phone photos exceed the API's 8 MB limit). */
export async function loadPhoto(file: File): Promise<Photo> {
  const url = URL.createObjectURL(file);
  try {
    const image = new Image();
    image.src = url;
    await image.decode();
    const scale = Math.min(1, MAX_PHOTO_SIDE / Math.max(image.naturalWidth, image.naturalHeight));
    const canvas = document.createElement('canvas');
    canvas.width = Math.round(image.naturalWidth * scale);
    canvas.height = Math.round(image.naturalHeight * scale);
    canvas.getContext('2d')!.drawImage(image, 0, 0, canvas.width, canvas.height);
    return { dataUrl: canvas.toDataURL('image/jpeg', 0.9), name: file.name };
  } finally {
    URL.revokeObjectURL(url);
  }
}

@Injectable({ providedIn: 'root' })
export class ChatStore {
  private readonly api = inject(ApiService);
  private nextId = 1;

  readonly meta = signal<Meta | null>(null);
  readonly metaError = signal<ApiErrorKind | null>(null);
  readonly messages = signal<Message[]>([]);
  readonly busy = signal(false);
  /** Whether the pending question carries a photo (changes the progress steps). */
  readonly busyWithPhoto = signal(false);
  readonly city = signal<string | null>(null);
  readonly photo = signal<Photo | null>(null);
  readonly empty = computed(() => this.messages().length === 0);
  readonly symbols = computed(
    () => new Map((this.meta()?.symbols ?? []).map((s) => [s.code, s] as const)),
  );

  async loadMeta(): Promise<void> {
    try {
      this.meta.set(await firstValueFrom(this.api.meta()));
      this.metaError.set(null);
    } catch (error) {
      this.metaError.set(error instanceof ApiError ? error.kind : 'server');
    }
  }

  reset(): void {
    this.messages.set([]);
    this.photo.set(null);
  }

  async ask(question: string, city: string | null = this.city()): Promise<void> {
    const text = question.trim();
    if (!text || this.busy()) return;
    const photo = this.photo();
    this.push({ kind: 'user', id: this.nextId++, text, imageUrl: photo?.dataUrl ?? null });
    this.photo.set(null);
    this.busy.set(true);
    this.busyWithPhoto.set(photo !== null);
    try {
      const result = await firstValueFrom(
        this.api.ask({ question: text, city, image: photo?.dataUrl ?? null }),
      );
      this.push({
        kind: 'assistant',
        id: this.nextId++,
        result,
        blocks: parseAnswer(answerBody(result.answer)),
        reading: labelReading(result),
      });
    } catch (error) {
      const e = error instanceof ApiError ? error : new ApiError('server', String(error));
      this.push({ kind: 'error', id: this.nextId++, error: e.kind, detail: e.detail });
    } finally {
      this.busy.set(false);
    }
  }

  private push(message: Message): void {
    this.messages.update((list) => [...list, message]);
  }
}
