/**
 * Materials and garment zones of the 3D view, and the question each one asks.
 * Material ids are the API vocabulary (caremind.ingestion.vocabulary).
 */
import { Lang } from './i18n';

export type Weave = 'knit' | 'plain' | 'twill' | 'grain' | 'satin';

export interface MaterialLook {
  id: string;
  label: Record<Lang, string>;
  /** Name used inside questions ("un pull en laine mérinos"). */
  inQuestion: Record<Lang, string>;
  color: string;
  roughness: number;
  sheen: number;
  weave: Weave;
}

export const MATERIALS: MaterialLook[] = [
  {
    id: 'merino',
    label: { fr: 'Mérinos', en: 'Merino' },
    inQuestion: { fr: 'laine mérinos', en: 'merino wool' },
    color: '#b9a48c',
    roughness: 0.95,
    sheen: 1,
    weave: 'knit',
  },
  {
    id: 'cashmere',
    label: { fr: 'Cachemire', en: 'Cashmere' },
    inQuestion: { fr: 'cachemire', en: 'cashmere' },
    color: '#8c6f5a',
    roughness: 0.9,
    sheen: 1,
    weave: 'knit',
  },
  {
    id: 'cotton',
    label: { fr: 'Coton', en: 'Cotton' },
    inQuestion: { fr: 'coton', en: 'cotton' },
    color: '#e9e4da',
    roughness: 0.85,
    sheen: 0.4,
    weave: 'plain',
  },
  {
    id: 'linen',
    label: { fr: 'Lin', en: 'Linen' },
    inQuestion: { fr: 'lin', en: 'linen' },
    color: '#cdbf9f',
    roughness: 0.9,
    sheen: 0.3,
    weave: 'plain',
  },
  {
    id: 'denim',
    label: { fr: 'Denim', en: 'Denim' },
    inQuestion: { fr: 'jean', en: 'denim' },
    color: '#34507a',
    roughness: 0.8,
    sheen: 0.2,
    weave: 'twill',
  },
  {
    id: 'silk',
    label: { fr: 'Soie', en: 'Silk' },
    inQuestion: { fr: 'soie', en: 'silk' },
    color: '#a83c4a',
    roughness: 0.35,
    sheen: 1,
    weave: 'satin',
  },
  {
    id: 'leather',
    label: { fr: 'Cuir', en: 'Leather' },
    inQuestion: { fr: 'cuir', en: 'leather' },
    color: '#5a3424',
    roughness: 0.55,
    sheen: 0,
    weave: 'grain',
  },
];

export type ZoneId = 'label' | 'elbow' | 'stain' | 'hem';

/** Hotspots of the 3D view; their 3D anchors live in scene/garment-scene.ts (ANCHORS). */
export interface Zone {
  id: ZoneId;
  label: Record<Lang, string>;
}

export const ZONES: Zone[] = [
  { id: 'label', label: { fr: 'Étiquette', en: 'Label' } },
  { id: 'elbow', label: { fr: 'Trou au coude', en: 'Elbow hole' } },
  { id: 'stain', label: { fr: 'Tache', en: 'Stain' } },
  { id: 'hem', label: { fr: 'Ourlet décousu', en: 'Loose hem' } },
];

export function careQuestion(material: MaterialLook, lang: Lang): string {
  const m = material.inQuestion[lang];
  return lang === 'fr' ? `Comment entretenir un vêtement en ${m} ?` : `How do I care for a ${m} garment?`;
}

export function zoneQuestion(zone: ZoneId, material: MaterialLook, lang: Lang): string {
  const m = material.inQuestion[lang];
  const fr: Record<ZoneId, string> = {
    label: 'Que signifient les symboles d’une étiquette d’entretien ?',
    elbow: `Mon pull en ${m} a un trou au coude, comment le réparer ?`,
    stain: `Comment enlever une tache sur un vêtement en ${m} ?`,
    hem: `L’ourlet de mon vêtement en ${m} est décousu, que faire ?`,
  };
  const en: Record<ZoneId, string> = {
    label: 'What do the symbols on a care label mean?',
    elbow: `My ${m} sweater has a hole at the elbow, how do I repair it?`,
    stain: `How do I remove a stain from a ${m} garment?`,
    hem: `The hem of my ${m} garment has come undone, what should I do?`,
  };
  return (lang === 'fr' ? fr : en)[zone];
}

/** Display names of the API material codes (caremind.ingestion.vocabulary). */
const MATERIAL_NAMES: Record<string, Record<Lang, string>> = {
  wool: { fr: 'laine', en: 'wool' },
  merino: { fr: 'laine mérinos', en: 'merino' },
  cashmere: { fr: 'cachemire', en: 'cashmere' },
  silk: { fr: 'soie', en: 'silk' },
  cotton: { fr: 'coton', en: 'cotton' },
  linen: { fr: 'lin', en: 'linen' },
  denim: { fr: 'denim', en: 'denim' },
  leather: { fr: 'cuir', en: 'leather' },
  suede: { fr: 'daim', en: 'suede' },
  polyester: { fr: 'polyester', en: 'polyester' },
  viscose: { fr: 'viscose', en: 'viscose' },
  nylon: { fr: 'nylon', en: 'nylon' },
  elastane: { fr: 'élasthanne', en: 'elastane' },
};

export function materialName(code: string, lang: Lang): string {
  return MATERIAL_NAMES[code]?.[lang] ?? code;
}
