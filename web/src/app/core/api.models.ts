/** Mirrors of the FastAPI models (src/caremind/api, pipeline.AskResult). */

export interface Citation {
  number: number;
  chunk_id: string;
  doc_id: string;
  title: string;
  section: string;
  source: string;
  excerpt: string;
}

export interface Provider {
  name: string;
  service_type: 'dry_cleaning' | 'alterations' | 'cobbler' | 'repair';
  city: string;
  price_min_eur: string | number | null;
  price_max_eur: string | number | null;
  lead_time_days: number | null;
  materials: string[];
  is_fictional: boolean;
  address?: string | null;
  website?: string | null;
  opening_hours?: string | null;
  source?: string;
}

export interface TraceStep {
  name: string;
  latency_ms: number;
  input_tokens: number | null;
  output_tokens: number | null;
  details: Record<string, unknown>;
}

export type Route = 'care' | 'repair' | 'label' | 'off_topic';

export interface AskResult {
  answer: string;
  citations: Citation[];
  providers: Provider[];
  route: Route | null;
  refused: boolean;
  trace: TraceStep[];
}

export interface AskRequest {
  question: string;
  city?: string | null;
  image?: string | null;
}

export interface SymbolInfo {
  code: string;
  category: string;
  name: string;
  meaning: string;
}

export interface Meta {
  vision_enabled: boolean;
  vision_symbols_used: boolean;
  cities: string[];
  examples: { question: string; city: string | null }[];
  symbols: SymbolInfo[];
}

/** What `read_label` put in the trace, when the question came with a photo. */
export interface LabelReading {
  composition: { material: string; percent: number | null }[];
  symbols: string[];
}
