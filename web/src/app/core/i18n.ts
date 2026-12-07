import { Injectable, computed, signal } from '@angular/core';

export type Lang = 'fr' | 'en';

const TEXT = {
  fr: {
    tagline: 'Entretien et réparation de vêtements, réponses sourcées',
    city: 'Ville',
    noCity: 'Aucune ville',
    placeholder: 'Votre question d’entretien ou de réparation…',
    send: 'Envoyer',
    attach: 'Joindre une photo d’étiquette',
    removePhoto: 'Retirer la photo',
    examples: 'Essayez',
    emptyTitle: 'Que voulez-vous faire durer ?',
    emptyText:
      'Choisissez une matière et touchez une zone du vêtement, ou posez votre question. ' +
      'Chaque réponse cite ses sources.',
    sources: 'Sources',
    providers: 'Prestataires suggérés',
    fictional: 'données fictives',
    osm: '© contributeurs OpenStreetMap',
    priceUnknown: 'tarif non communiqué',
    days: 'j',
    labelRead: 'Lu sur l’étiquette',
    labelCheck: 'Symboles détectés automatiquement : vérifiez-les sur l’étiquette.',
    refusedTitle: 'Hors de ce que je sais',
    details: 'Détails techniques',
    expert: 'Mode expert',
    route: 'Route',
    total: 'Total',
    tokens: 'tokens',
    steps: {
      'tool:read_label': 'Lecture de l’étiquette',
      'tool:rag_search': 'Recherche dans les fiches',
      'tool:find_provider': 'Recherche de prestataires',
      route: 'Analyse de la question',
      generate: 'Rédaction',
    } as Record<string, string>,
    thinking: ['Analyse de la question', 'Recherche dans les fiches', 'Rédaction de la réponse'],
    thinkingPhoto: [
      'Lecture de l’étiquette',
      'Recherche dans les fiches',
      'Rédaction de la réponse',
    ],
    errors: {
      offline:
        'Le serveur CareMind ne répond pas. Lancez l’API (uvicorn) et Ollama, puis réessayez.',
      photo_unavailable: 'La lecture de photo n’est pas disponible sur ce serveur.',
      bad_photo: 'Cette image n’est pas lisible (format PNG, JPEG ou WEBP, 8 Mo maximum).',
      server: 'Une erreur est survenue côté serveur. Réessayez dans un instant.',
    },
    material: 'Matière',
    careFor: 'Comment l’entretenir ?',
    hint3d: 'Faites tourner le vêtement · touchez un point pour poser la question',
    routes: {
      care: 'Entretien',
      repair: 'Réparation',
      label: 'Étiquette',
      off_topic: 'Hors sujet',
    } as Record<string, string>,
    newChat: 'Nouvelle conversation',
    you: 'Vous',
  },
  en: {
    tagline: 'Garment care and repair, sourced answers',
    city: 'City',
    noCity: 'No city',
    placeholder: 'Your care or repair question…',
    send: 'Send',
    attach: 'Attach a care label photo',
    removePhoto: 'Remove photo',
    examples: 'Try',
    emptyTitle: 'What do you want to keep longer?',
    emptyText:
      'Pick a material and tap a spot on the garment, or ask your question. ' +
      'Every answer cites its sources.',
    sources: 'Sources',
    providers: 'Suggested providers',
    fictional: 'fictional data',
    osm: '© OpenStreetMap contributors',
    priceUnknown: 'price not listed',
    days: 'd',
    labelRead: 'Read on the label',
    labelCheck: 'Symbols are detected automatically: check them on the label.',
    refusedTitle: 'Outside what I know',
    details: 'Technical details',
    expert: 'Expert mode',
    route: 'Route',
    total: 'Total',
    tokens: 'tokens',
    steps: {
      'tool:read_label': 'Reading the label',
      'tool:rag_search': 'Searching the care sheets',
      'tool:find_provider': 'Finding providers',
      route: 'Understanding the question',
      generate: 'Writing',
    } as Record<string, string>,
    thinking: ['Understanding the question', 'Searching the care sheets', 'Writing the answer'],
    thinkingPhoto: ['Reading the label', 'Searching the care sheets', 'Writing the answer'],
    errors: {
      offline:
        'The CareMind server is not answering. Start the API (uvicorn) and Ollama, then retry.',
      photo_unavailable: 'Photo reading is not available on this server.',
      bad_photo: 'This image cannot be read (PNG, JPEG or WEBP, 8 MB max).',
      server: 'Something went wrong on the server. Please retry in a moment.',
    },
    material: 'Material',
    careFor: 'How do I care for it?',
    hint3d: 'Drag to turn the garment · tap a spot to ask about it',
    routes: {
      care: 'Care',
      repair: 'Repair',
      label: 'Label',
      off_topic: 'Off topic',
    } as Record<string, string>,
    newChat: 'New conversation',
    you: 'You',
  },
};

export type Texts = (typeof TEXT)['fr'];

function initialLang(): Lang {
  try {
    const saved = localStorage.getItem('caremind.lang');
    if (saved === 'fr' || saved === 'en') return saved;
  } catch {
    /* storage blocked: fall back to French */
  }
  return 'fr';
}

@Injectable({ providedIn: 'root' })
export class I18n {
  readonly lang = signal<Lang>(initialLang());
  readonly t = computed<Texts>(() => TEXT[this.lang()]);

  set(lang: Lang): void {
    this.lang.set(lang);
    document.documentElement.lang = lang;
    try {
      localStorage.setItem('caremind.lang', lang);
    } catch {
      /* not persisted */
    }
  }
}
