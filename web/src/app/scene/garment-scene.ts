/**
 * Three.js scene: a procedurally modelled sweater (no external 3D asset), a fabric material
 * per textile (sheen + procedural bump map), a care label at the side seam, and "threads"
 * that swirl around the garment while an answer is being prepared.
 *
 * Framework-agnostic: the Angular component owns the canvas and the HTML hotspots; this
 * class reports where each hotspot is on screen every frame.
 */
import * as THREE from 'three';
import { OrbitControls } from 'three/examples/jsm/controls/OrbitControls.js';
import { RoomEnvironment } from 'three/examples/jsm/environments/RoomEnvironment.js';

import type { MaterialLook, Weave } from '../core/garment';

export interface Anchor {
  id: string;
  position: THREE.Vector3;
  /** Outward surface normal: the hotspot hides when it faces away from the camera. */
  normal: THREE.Vector3;
}

export interface ScreenPoint {
  id: string;
  x: number;
  y: number;
  visible: boolean;
}

export const ANCHORS: Anchor[] = [
  { id: 'label', position: new THREE.Vector3(1.12, -0.62, 0.05), normal: new THREE.Vector3(1, 0, 0.3) },
  { id: 'elbow', position: new THREE.Vector3(-1.4, 0.12, 0.27), normal: new THREE.Vector3(-0.3, 0, 1) },
  { id: 'stain', position: new THREE.Vector3(0.38, 0.52, 0.4), normal: new THREE.Vector3(0, 0, 1) },
  { id: 'hem', position: new THREE.Vector3(-0.35, -1.08, 0.38), normal: new THREE.Vector3(0, -0.2, 1) },
];

/** Grey-scale weave pattern drawn on a canvas, used as a bump map. */
function weaveTexture(weave: Weave): THREE.CanvasTexture {
  const size = 256;
  const canvas = document.createElement('canvas');
  canvas.width = canvas.height = size;
  const g = canvas.getContext('2d')!;
  g.fillStyle = '#808080';
  g.fillRect(0, 0, size, size);
  g.lineCap = 'round';
  if (weave === 'knit') {
    // Rows of V stitches.
    g.strokeStyle = '#e0e0e0';
    g.lineWidth = 7;
    for (let y = 0; y < size; y += 21) {
      for (let x = 0; x < size; x += 21) {
        g.beginPath();
        g.moveTo(x + 2, y + 2);
        g.lineTo(x + 10.5, y + 19);
        g.lineTo(x + 19, y + 2);
        g.stroke();
      }
    }
  } else if (weave === 'twill') {
    g.strokeStyle = '#d8d8d8';
    g.lineWidth = 5;
    for (let i = -size; i < size * 2; i += 12) {
      g.beginPath();
      g.moveTo(i, 0);
      g.lineTo(i + size, size);
      g.stroke();
    }
  } else if (weave === 'plain') {
    g.strokeStyle = '#b8b8b8';
    g.lineWidth = 3;
    for (let i = 0; i < size; i += 8) {
      g.beginPath();
      g.moveTo(0, i);
      g.lineTo(size, i);
      g.moveTo(i, 0);
      g.lineTo(i, size);
      g.stroke();
    }
  } else if (weave === 'satin') {
    g.strokeStyle = '#8c8c8c';
    g.lineWidth = 1;
    for (let i = 0; i < size; i += 4) {
      g.beginPath();
      g.moveTo(0, i);
      g.lineTo(size, i);
      g.stroke();
    }
  } else {
    // Leather grain: soft random pores.
    let seed = 7;
    const rand = () => ((seed = (seed * 16807) % 2147483647) / 2147483647);
    for (let i = 0; i < 1400; i++) {
      const shade = 90 + Math.floor(rand() * 80);
      g.fillStyle = `rgb(${shade},${shade},${shade})`;
      g.beginPath();
      g.arc(rand() * size, rand() * size, 1 + rand() * 3, 0, Math.PI * 2);
      g.fill();
    }
  }
  const texture = new THREE.CanvasTexture(canvas);
  texture.wrapS = texture.wrapT = THREE.RepeatWrapping;
  texture.repeat.set(weave === 'grain' ? 1.5 : 3, weave === 'grain' ? 1.5 : 3);
  texture.colorSpace = THREE.NoColorSpace;
  return texture;
}

/** A small woven care label with a few pictograms, drawn on a canvas. */
function labelTexture(): THREE.CanvasTexture {
  const canvas = document.createElement('canvas');
  canvas.width = 128;
  canvas.height = 192;
  const g = canvas.getContext('2d')!;
  g.fillStyle = '#f7f4ee';
  g.fillRect(0, 0, 128, 192);
  g.strokeStyle = '#2b2b2b';
  g.fillStyle = '#2b2b2b';
  g.lineWidth = 4;
  // Wash tub with 30.
  g.beginPath();
  g.moveTo(22, 30);
  g.lineTo(30, 62);
  g.lineTo(98, 62);
  g.lineTo(106, 30);
  g.stroke();
  g.font = 'bold 22px sans-serif';
  g.textAlign = 'center';
  g.fillText('30', 64, 55);
  // Crossed triangle (do not bleach).
  g.beginPath();
  g.moveTo(64, 80);
  g.lineTo(96, 126);
  g.lineTo(32, 126);
  g.closePath();
  g.moveTo(30, 82);
  g.lineTo(98, 128);
  g.moveTo(98, 82);
  g.lineTo(30, 128);
  g.stroke();
  // Iron with one dot.
  g.beginPath();
  g.moveTo(30, 178);
  g.lineTo(98, 178);
  g.lineTo(92, 150);
  g.lineTo(48, 150);
  g.quadraticCurveTo(32, 156, 30, 178);
  g.stroke();
  g.beginPath();
  g.arc(64, 166, 4, 0, Math.PI * 2);
  g.fill();
  const texture = new THREE.CanvasTexture(canvas);
  texture.colorSpace = THREE.SRGBColorSpace;
  return texture;
}

function torsoGeometry(): THREE.ExtrudeGeometry {
  // Front silhouette of the body (sleeves are separate), centred on the origin.
  const s = new THREE.Shape();
  s.moveTo(-0.82, -1.05);
  s.lineTo(0.82, -1.05);
  s.bezierCurveTo(0.86, -0.3, 0.84, 0.5, 0.92, 0.95);
  s.quadraticCurveTo(0.7, 1.18, 0.34, 1.2);
  s.quadraticCurveTo(0, 0.98, -0.34, 1.2);
  s.quadraticCurveTo(-0.7, 1.18, -0.92, 0.95);
  s.bezierCurveTo(-0.84, 0.5, -0.86, -0.3, -0.82, -1.05);
  const geometry = new THREE.ExtrudeGeometry(s, {
    depth: 0.3,
    bevelEnabled: true,
    bevelThickness: 0.16,
    bevelSize: 0.14,
    bevelSegments: 10,
    curveSegments: 32,
  });
  geometry.translate(0, 0, -0.15);
  geometry.computeVertexNormals();
  return geometry;
}

export class GarmentScene {
  private readonly renderer: THREE.WebGLRenderer;
  private readonly scene = new THREE.Scene();
  private readonly camera = new THREE.PerspectiveCamera(35, 1, 0.1, 100);
  private readonly controls: OrbitControls;
  private readonly garment = new THREE.Group();
  private readonly fabric: THREE.MeshPhysicalMaterial;
  private readonly rib: THREE.MeshPhysicalMaterial;
  private readonly threads: THREE.Points;
  private readonly clock = new THREE.Clock();
  private readonly targetColor = new THREE.Color();
  private readonly targetSheen = new THREE.Color();
  private frame = 0;
  private busy = false;
  private busyLevel = 0;
  private pulseAt = -10;
  private disposed = false;
  private readonly tmp = new THREE.Vector3();
  private readonly toCamera = new THREE.Vector3();
  private readonly normalWorld = new THREE.Vector3();

  constructor(
    private readonly canvas: HTMLCanvasElement,
    private readonly onFrame: (points: ScreenPoint[]) => void,
    private readonly reducedMotion: boolean,
  ) {
    this.renderer = new THREE.WebGLRenderer({ canvas, antialias: true, alpha: true });
    this.renderer.setPixelRatio(Math.min(window.devicePixelRatio, 2));
    this.renderer.outputColorSpace = THREE.SRGBColorSpace;
    this.renderer.toneMapping = THREE.ACESFilmicToneMapping;
    this.renderer.shadowMap.enabled = true;
    this.renderer.shadowMap.type = THREE.PCFSoftShadowMap;

    const pmrem = new THREE.PMREMGenerator(this.renderer);
    this.scene.environment = pmrem.fromScene(new RoomEnvironment(), 0.04).texture;
    this.scene.environmentIntensity = 0.55;
    this.renderer.toneMappingExposure = 0.9;
    pmrem.dispose();

    this.camera.position.set(2.2, 0.6, 6.4);
    this.controls = new OrbitControls(this.camera, canvas);
    this.controls.enableDamping = true;
    this.controls.enablePan = false;
    this.controls.minDistance = 4;
    this.controls.maxDistance = 10;
    this.controls.minPolarAngle = Math.PI * 0.25;
    this.controls.maxPolarAngle = Math.PI * 0.7;
    this.controls.autoRotate = !reducedMotion;
    this.controls.autoRotateSpeed = 0.6;
    this.controls.target.set(0, 0.05, 0);

    this.fabric = new THREE.MeshPhysicalMaterial({
      color: '#b9a48c',
      roughness: 0.9,
      sheen: 0.5,
      sheenRoughness: 0.7,
      sheenColor: new THREE.Color('#d8cbb8'),
      bumpScale: 1.2,
    });
    this.rib = this.fabric.clone();
    this.buildGarment();
    this.threads = this.buildThreads();
    this.buildLights();
    this.scene.add(this.garment, this.threads);
    this.loop();
  }

  private buildGarment(): void {
    const torso = new THREE.Mesh(torsoGeometry(), this.fabric);
    torso.castShadow = true;
    this.garment.add(torso);

    for (const side of [-1, 1]) {
      const sleeve = new THREE.Mesh(new THREE.CapsuleGeometry(0.27, 1.25, 12, 24), this.fabric);
      sleeve.position.set(side * 1.28, 0.32, 0);
      sleeve.rotation.z = side * 0.42;
      sleeve.castShadow = true;
      const cuff = new THREE.Mesh(new THREE.CylinderGeometry(0.24, 0.24, 0.22, 24), this.rib);
      cuff.position.set(0, -0.78, 0);
      sleeve.add(cuff);
      this.garment.add(sleeve);
    }

    const collar = new THREE.Mesh(new THREE.TorusGeometry(0.36, 0.07, 16, 48), this.rib);
    collar.position.set(0, 1.12, 0);
    collar.rotation.x = Math.PI / 2;
    collar.scale.set(1, 0.62, 1);
    this.garment.add(collar);

    const hem = new THREE.Mesh(new THREE.BoxGeometry(1.92, 0.2, 0.62), this.rib);
    hem.position.set(0, -1.06, 0);
    this.garment.add(hem);

    // Care label sewn into the left side seam.
    const tag = new THREE.Mesh(
      new THREE.PlaneGeometry(0.22, 0.33),
      new THREE.MeshStandardMaterial({ map: labelTexture(), roughness: 0.8, side: THREE.DoubleSide }),
    );
    tag.position.set(1.09, -0.62, 0.05);
    tag.rotation.set(0, Math.PI / 2 - 0.35, 0.12);
    this.garment.add(tag);

    // Damage marks matching the hotspots: a darker stain and a hole on the elbow.
    const stain = new THREE.Mesh(
      new THREE.CircleGeometry(0.11, 24),
      new THREE.MeshStandardMaterial({ color: '#5b2a2a', transparent: true, opacity: 0.45, roughness: 1 }),
    );
    stain.position.set(0.38, 0.52, 0.315);
    stain.scale.set(1, 0.8, 1);
    this.garment.add(stain);
    const hole = new THREE.Mesh(
      new THREE.CircleGeometry(0.06, 16),
      new THREE.MeshBasicMaterial({ color: '#1a1410' }),
    );
    hole.position.set(-1.4, 0.12, 0.28);
    hole.rotation.y = -0.3;
    this.garment.add(hole);

    const ground = new THREE.Mesh(
      new THREE.CircleGeometry(3, 48),
      new THREE.ShadowMaterial({ opacity: 0.18 }),
    );
    ground.rotation.x = -Math.PI / 2;
    ground.position.y = -1.6;
    ground.receiveShadow = true;
    this.scene.add(ground);
  }

  private buildThreads(): THREE.Points {
    const count = 420;
    const positions = new Float32Array(count * 3);
    for (let i = 0; i < count; i++) {
      const a = (i / count) * Math.PI * 14;
      const r = 1.9 + 0.25 * Math.sin(i * 0.7);
      positions[i * 3] = Math.cos(a) * r;
      positions[i * 3 + 1] = -1.2 + (i / count) * 2.6;
      positions[i * 3 + 2] = Math.sin(a) * r;
    }
    const geometry = new THREE.BufferGeometry();
    geometry.setAttribute('position', new THREE.BufferAttribute(positions, 3));
    const material = new THREE.PointsMaterial({
      color: '#c8643c',
      size: 0.045,
      transparent: true,
      opacity: 0,
      depthWrite: false,
      blending: THREE.AdditiveBlending,
    });
    return new THREE.Points(geometry, material);
  }

  private buildLights(): void {
    this.scene.add(new THREE.HemisphereLight('#fff6ea', '#3a3030', 0.6));
    const key = new THREE.DirectionalLight('#fff1dd', 1.8);
    key.position.set(3, 5, 4);
    key.castShadow = true;
    key.shadow.mapSize.set(1024, 1024);
    key.shadow.radius = 6;
    this.scene.add(key);
    const rim = new THREE.DirectionalLight('#c9d8ff', 1.2);
    rim.position.set(-4, 2, -3);
    this.scene.add(rim);
  }

  setMaterial(look: MaterialLook): void {
    this.targetColor.set(look.color);
    // Sheen tinted by the fabric itself: a white sheen washes every colour out.
    this.targetSheen.set(look.color).offsetHSL(0, -0.1, 0.18);
    for (const m of [this.fabric, this.rib]) {
      m.roughness = look.roughness;
      m.sheen = look.sheen * 0.6;
      m.bumpMap?.dispose();
      m.bumpMap = weaveTexture(look.weave);
      m.bumpScale = look.weave === 'satin' ? 0.3 : 1.2;
      m.needsUpdate = true;
    }
    this.rib.bumpMap = weaveTexture(look.weave === 'grain' ? 'grain' : 'twill');
  }

  setBusy(busy: boolean): void {
    if (this.busy && !busy) this.pulseAt = this.clock.getElapsedTime();
    this.busy = busy;
  }

  resize(width: number, height: number): void {
    if (width === 0 || height === 0) return;
    this.renderer.setSize(width, height, false);
    this.camera.aspect = width / height;
    // Keep the whole garment in view on narrow screens.
    this.camera.fov = width / height < 0.8 ? 48 : 35;
    this.camera.updateProjectionMatrix();
  }

  private loop = (): void => {
    if (this.disposed) return;
    this.frame = requestAnimationFrame(this.loop);
    const t = this.clock.getElapsedTime();
    const motion = this.reducedMotion ? 0 : 1;

    this.busyLevel += ((this.busy ? 1 : 0) - this.busyLevel) * 0.05;
    this.controls.autoRotateSpeed = 0.6 + this.busyLevel * 3 * motion;
    this.garment.position.y = Math.sin(t * 1.1) * 0.05 * motion;

    const sincePulse = t - this.pulseAt;
    const pulse = sincePulse < 0.8 ? Math.sin((sincePulse / 0.8) * Math.PI) * 0.04 : 0;
    this.garment.scale.setScalar(1 + pulse * motion);

    this.fabric.color.lerp(this.targetColor, 0.08);
    this.fabric.sheenColor.lerp(this.targetSheen, 0.08);
    this.rib.sheenColor.copy(this.fabric.sheenColor);
    this.rib.color.copy(this.fabric.color).multiplyScalar(0.88);

    const threads = this.threads.material as THREE.PointsMaterial;
    threads.opacity = this.busyLevel * 0.9;
    this.threads.visible = threads.opacity > 0.01;
    this.threads.rotation.y = t * 1.4 * motion;

    this.controls.update();
    this.renderer.render(this.scene, this.camera);
    this.onFrame(this.project());
  };

  private project(): ScreenPoint[] {
    const width = this.canvas.clientWidth;
    const height = this.canvas.clientHeight;
    return ANCHORS.map((anchor) => {
      this.tmp.copy(anchor.position).applyMatrix4(this.garment.matrixWorld);
      this.normalWorld.copy(anchor.normal).normalize().transformDirection(this.garment.matrixWorld);
      this.toCamera.copy(this.camera.position).sub(this.tmp).normalize();
      const facing = this.normalWorld.dot(this.toCamera) > 0.15;
      this.tmp.project(this.camera);
      return {
        id: anchor.id,
        x: (this.tmp.x * 0.5 + 0.5) * width,
        y: (-this.tmp.y * 0.5 + 0.5) * height,
        visible: facing,
      };
    });
  }

  dispose(): void {
    this.disposed = true;
    cancelAnimationFrame(this.frame);
    this.controls.dispose();
    this.scene.traverse((object) => {
      const mesh = object as THREE.Mesh;
      mesh.geometry?.dispose();
      const materials = Array.isArray(mesh.material) ? mesh.material : mesh.material ? [mesh.material] : [];
      for (const m of materials) {
        for (const value of Object.values(m)) {
          if (value instanceof THREE.Texture) value.dispose();
        }
        m.dispose();
      }
    });
    this.scene.environment?.dispose();
    this.renderer.dispose();
  }
}
