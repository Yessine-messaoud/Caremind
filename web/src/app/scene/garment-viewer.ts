import {
  Component,
  DestroyRef,
  ElementRef,
  afterNextRender,
  effect,
  inject,
  input,
  output,
  signal,
  viewChild,
  viewChildren,
} from '@angular/core';

import { MaterialLook, ZONES, ZoneId } from '../core/garment';
import { I18n } from '../core/i18n';
import type { GarmentScene, ScreenPoint } from './garment-scene';

/**
 * Hosts the 3D garment. Three.js is loaded lazily (separate chunk); hotspots are real
 * buttons positioned over the canvas, so they stay keyboard- and screen-reader-friendly.
 */
@Component({
  selector: 'app-garment-viewer',
  template: `
    <div class="viewer" [class.no-webgl]="failed()">
      <canvas #canvas aria-hidden="true"></canvas>
      @for (zone of zones; track zone.id) {
        <button
          #hotspot
          type="button"
          class="hotspot"
          [attr.data-zone]="zone.id"
          [disabled]="busy()"
          (click)="zone$.emit(zone.id)"
        >
          <span class="dot" aria-hidden="true"></span>
          <span class="tip">{{ zone.label[i18n.lang()] }}</span>
        </button>
      }
      <p class="hint">{{ i18n.t().hint3d }}</p>
    </div>
  `,
  styleUrl: './garment-viewer.scss',
})
export class GarmentViewer {
  readonly material = input.required<MaterialLook>();
  readonly busy = input(false);
  readonly zone$ = output<ZoneId>({ alias: 'zone' });

  protected readonly i18n = inject(I18n);
  protected readonly zones = ZONES;
  protected readonly failed = signal(false);

  private readonly canvas = viewChild.required<ElementRef<HTMLCanvasElement>>('canvas');
  private readonly hotspots = viewChildren<ElementRef<HTMLButtonElement>>('hotspot');
  private scene: GarmentScene | null = null;

  constructor() {
    const destroyRef = inject(DestroyRef);
    const host = inject(ElementRef<HTMLElement>);

    afterNextRender(async () => {
      const canvas = this.canvas().nativeElement;
      const reduced = window.matchMedia('(prefers-reduced-motion: reduce)').matches;
      try {
        const { GarmentScene } = await import('./garment-scene');
        this.scene = new GarmentScene(canvas, (points) => this.place(points), reduced);
      } catch (error) {
        console.warn('3D view unavailable', error);
        this.failed.set(true);
        return;
      }
      this.scene.setMaterial(this.material());
      this.scene.setBusy(this.busy());
      const observer = new ResizeObserver(() =>
        this.scene?.resize(host.nativeElement.clientWidth, host.nativeElement.clientHeight),
      );
      observer.observe(host.nativeElement);
      destroyRef.onDestroy(() => observer.disconnect());
    });

    destroyRef.onDestroy(() => this.scene?.dispose());

    effect(() => {
      const look = this.material();
      this.scene?.setMaterial(look);
    });
    effect(() => {
      const busy = this.busy();
      this.scene?.setBusy(busy);
    });
  }

  /** Called every frame by the scene: moves the hotspot buttons, no change detection. */
  private place(points: ScreenPoint[]): void {
    for (const ref of this.hotspots()) {
      const el = ref.nativeElement;
      const point = points.find((p) => p.id === el.dataset['zone']);
      if (!point) continue;
      el.style.transform = `translate(${point.x}px, ${point.y}px)`;
      el.classList.toggle('hidden', !point.visible);
      el.tabIndex = point.visible ? 0 : -1;
    }
  }
}
