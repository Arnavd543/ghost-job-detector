export type SupportedPlatform = 'linkedin' | 'greenhouse' | 'lever' | 'ashby' | 'manual';

export type RiskTier = 'low' | 'medium' | 'high';

export type ExecutionBackend = 'webgpu' | 'wasm' | 'heuristic';

export interface ExtractedJob {
  platform: SupportedPlatform;
  url: string;
  title: string;
  company: string;
  location?: string;
  description: string;
  postedAt?: string;
  daysOpen?: number;
  reposted?: boolean;
  hasCompensation?: boolean;
  compensationText?: string;
  hasCompanyLogo?: boolean;
  remoteFlag?: boolean;
  atsBoardToken?: string;
  atsJobId?: string;
  extractedAt: number;
}

export interface AtsVerification {
  status: 'active' | 'missing' | 'unknown' | 'error' | 'skipped';
  platform?: 'greenhouse' | 'lever' | 'ashby';
  url?: string;
  postedAt?: string;
  hasCompensation?: boolean;
  checkedAt: number;
  message?: string;
}

export interface FeatureVector {
  days_open_log: number;
  has_compensation: number;
  description_len_log: number;
  has_company_logo: number;
  remote_flag: number;
  urgent_language_score: number;
  free_email_domain: number;
  boilerplate_ratio: number;
  repost_signal: number;
  ats_missing: number;
  [key: string]: number;
}

export interface ReasonAttribution {
  feature: string;
  head: 'ghost' | 'scam';
  label: string;
  detail: string;
  contribution: number;
  direction: 'increases_risk' | 'decreases_risk';
  rawValue: number;
}

export interface MetaModelHead {
  intercept: number;
  weights: Record<string, number>;
  platt_a: number;
  platt_b: number;
}

export interface FeatureStat {
  mean: number;
  std: number;
}

export interface MetaModelSpec {
  version: string;
  model_name: string;
  is_placeholder?: boolean;
  max_length: number;
  head_tokens: number;
  tail_tokens: number;
  temperature: {
    scam: number;
    ghost: number;
  };
  scam_head: MetaModelHead;
  ghost_head: MetaModelHead;
  feature_stats: Record<string, FeatureStat>;
  thresholds: {
    low: number;
    high: number;
  };
}

export interface ScoreResult {
  ghostScore: number;
  scamScore: number;
  overallScore: number;
  ghostTier: RiskTier;
  scamTier: RiskTier;
  overallTier: RiskTier;
  rawLogits?: {
    scam: number;
    ghost: number;
  };
  backend: ExecutionBackend;
  modelMode: 'onnx' | 'heuristic_fallback';
  isPlaceholderModel: boolean;
  modelVersion: string;
  latencyMs: number;
  coldLoadMs?: number;
  cacheHit: boolean;
  reasons: ReasonAttribution[];
  atsVerification?: AtsVerification;
  notice?: string;
  contentHash: string;
  scoredAt: number;
  jobMeta?: {
    platform: SupportedPlatform;
    title: string;
    company: string;
    url: string;
  };
}

export interface RuntimeStatus {
  initialized: boolean;
  backend: ExecutionBackend;
  modelMode: 'onnx' | 'heuristic_fallback';
  isPlaceholderModel: boolean;
  modelVersion: string;
  webgpuAvailable: boolean;
  coldLoadMs?: number;
  onnxPresent: boolean;
  notice?: string;
}

export interface ScoreJobMessage {
  type: 'SCORE_JOB';
  job: ExtractedJob;
  skipCache?: boolean;
  skipAts?: boolean;
}

export interface ScoreManualTextMessage {
  type: 'SCORE_MANUAL_TEXT';
  text: string;
  title?: string;
  company?: string;
}

export interface GetLastScoreMessage {
  type: 'GET_LAST_SCORE';
  tabId?: number;
}

export interface GetRuntimeStatusMessage {
  type: 'GET_RUNTIME_STATUS';
}

export interface OffscreenScoreRequestMessage {
  type: 'OFFSCREEN_SCORE_REQUEST';
  job: ExtractedJob;
  atsVerification?: AtsVerification;
  contentHash: string;
}

export interface OffscreenStatusRequestMessage {
  type: 'OFFSCREEN_STATUS_REQUEST';
}

export interface CacheClearMessage {
  type: 'CACHE_CLEAR';
}

export interface ClearTabScoreMessage {
  type: 'CLEAR_TAB_SCORE';
}

export type ExtensionMessage =
  | ScoreJobMessage
  | ScoreManualTextMessage
  | GetLastScoreMessage
  | GetRuntimeStatusMessage
  | OffscreenScoreRequestMessage
  | OffscreenStatusRequestMessage
  | CacheClearMessage
  | ClearTabScoreMessage;

export interface OkResponse<T> {
  ok: true;
  data: T;
}

export interface ErrorResponse {
  ok: false;
  error: string;
}

export type ExtensionResponse<T> = OkResponse<T> | ErrorResponse;
