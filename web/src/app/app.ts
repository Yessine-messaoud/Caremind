import { Component, computed, inject, signal, viewChild } from '@angular/core';

import { ChatPanel } from './chat/chat-panel';
import { ChatStore } from './core/chat.store';
import { MATERIALS, MaterialLook, ZoneId, careQuestion, zoneQuestion } from './core/garment';
import { I18n, Lang } from './core/i18n';
import { GarmentViewer } from './scene/garment-viewer';

function readFlag(key: string): boolean {
  try {
    return localStorage.getItem(key) === '1';
  } catch {
    return false;
  }
}

function writeFlag(key: string, value: boolean): void {
  try {
    localStorage.setItem(key, value ? '1' : '0');
  } catch {
    /* not persisted */
  }
}

@Component({
  selector: 'app-root',
  imports: [ChatPanel, GarmentViewer],
  templateUrl: './app.html',
  styleUrl: './app.scss',
})
export class App {
  protected readonly i18n = inject(I18n);
  protected readonly store = inject(ChatStore);
  protected readonly materials = MATERIALS;
  protected readonly material = signal<MaterialLook>(MATERIALS[0]);
  protected readonly expert = signal(readFlag('caremind.expert'));
  protected readonly langs: Lang[] = ['fr', 'en'];
  protected readonly offline = computed(() => this.store.metaError() === 'offline');

  private readonly chat = viewChild.required(ChatPanel);

  constructor() {
    document.documentElement.lang = this.i18n.lang();
    void this.store.loadMeta();
  }

  protected toggleExpert(): void {
    this.expert.update((v) => !v);
    writeFlag('caremind.expert', this.expert());
  }

  protected askCare(): void {
    this.chat().send(careQuestion(this.material(), this.i18n.lang()));
  }

  protected onZone(zone: ZoneId): void {
    // The label spot opens the photo picker when the server can read label photos.
    if (zone === 'label' && this.store.meta()?.vision_enabled) {
      this.chat().focusPhoto();
      return;
    }
    this.chat().send(zoneQuestion(zone, this.material(), this.i18n.lang()));
  }

  protected retry(): void {
    void this.store.loadMeta();
  }
}
