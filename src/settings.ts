export type AiModelId =
  | 'UVR_MDXNET_KARA_2'
  | 'UVR-MDX-NET-Inst_HQ_4'
  | 'UVR-MDX-NET-Inst_HQ_3'
  | 'UVR-MDX-NET-Voc_FT'
  | 'Kim_Vocal_2'
  | 'UVR_MDXNET_Main'
  | 'HTDemucs';

export type ExportFormat = 'wav24' | 'wav32f' | 'wav16' | 'mp3';
export type SeparationQuality = 'balanced' | 'high' | 'studio';
export type LivePitchSource = 'vocals' | 'mix';

export type AiModelArchitecture = 'mdx' | 'htdemucs';

export interface AiModelInfo {
  id: AiModelId;
  shortLabel: string;
  optionLabel: string;
  summary: string;
  tier: 'fast' | 'hq' | 'studio';
  architecture: AiModelArchitecture;
  sizeMb: number;
  downloadUrl: string;
  primaryStem: 'Instrumental' | 'Vocals';
  isKaraoke?: boolean;
  mdxParams?: {
    compensate: number;
    mdx_dim_f_set: number;
    mdx_dim_t_set: number;
    mdx_n_fft_scale_set: number;
  };
}

export const AI_MODEL_IDS: readonly AiModelId[] = [
  'UVR_MDXNET_KARA_2',
  'UVR-MDX-NET-Inst_HQ_4',
  'UVR-MDX-NET-Inst_HQ_3',
  'UVR-MDX-NET-Voc_FT',
  'Kim_Vocal_2',
  'UVR_MDXNET_Main',
  'HTDemucs',
];

export const AI_MODEL_CATALOG: Record<AiModelId, AiModelInfo> = {
  UVR_MDXNET_KARA_2: {
    id: 'UVR_MDXNET_KARA_2',
    shortLabel: 'Karaoke (backing kept)',
    optionLabel: 'Karaoke — Keep Backing Harmonies (~50 MB, Fastest)',
    summary: 'Strips lead vocals while keeping backing harmonies intact. Fastest on phones.',
    tier: 'fast',
    architecture: 'mdx',
    sizeMb: 50,
    downloadUrl: 'https://huggingface.co/AI4future/RVC/resolve/main/UVR_MDXNET_KARA_2.onnx',
    primaryStem: 'Instrumental',
    isKaraoke: true,
    mdxParams: {
      compensate: 1.065,
      mdx_dim_f_set: 2048,
      mdx_dim_t_set: 8,
      mdx_n_fft_scale_set: 5120,
    },
  },
  'UVR-MDX-NET-Inst_HQ_4': {
    id: 'UVR-MDX-NET-Inst_HQ_4',
    shortLabel: 'Inst HQ 4 (clean backing)',
    optionLabel: 'Inst HQ 4 — Cleanest Backing Track (~56 MB, Fast HQ)',
    summary: 'Latest UVR HQ instrumental specialist — crisp backing tracks & minimal bleed.',
    tier: 'hq',
    architecture: 'mdx',
    sizeMb: 56,
    downloadUrl: 'https://huggingface.co/aaatmy/uvr-mdx-net-onnx/resolve/main/UVR-MDX-NET-Inst_HQ_4.onnx',
    primaryStem: 'Instrumental',
    mdxParams: {
      compensate: 1.019,
      mdx_dim_f_set: 2560,
      mdx_dim_t_set: 8,
      mdx_n_fft_scale_set: 5120,
    },
  },
  'UVR-MDX-NET-Inst_HQ_3': {
    id: 'UVR-MDX-NET-Inst_HQ_3',
    shortLabel: 'Inst HQ 3 (natural backing)',
    optionLabel: 'Inst HQ 3 — Natural Instrumentals (~64 MB)',
    summary: '6144-FFT instrumental specialist tuned for warm, natural instrument tone.',
    tier: 'hq',
    architecture: 'mdx',
    sizeMb: 64,
    downloadUrl: 'https://huggingface.co/Blane187/all_public_uvr_models/resolve/main/UVR-MDX-NET-Inst_HQ_3.onnx',
    primaryStem: 'Instrumental',
    mdxParams: {
      compensate: 1.022,
      mdx_dim_f_set: 3072,
      mdx_dim_t_set: 8,
      mdx_n_fft_scale_set: 6144,
    },
  },
  'UVR-MDX-NET-Voc_FT': {
    id: 'UVR-MDX-NET-Voc_FT',
    shortLabel: 'Voc FT (all vocals)',
    optionLabel: 'Voc FT — Strip All Vocals, Lead + Backing (~64 MB)',
    summary: 'Fine-tuned 7680-FFT vocal specialist removing both lead and backing vocals.',
    tier: 'hq',
    architecture: 'mdx',
    sizeMb: 64,
    downloadUrl: 'https://huggingface.co/Blane187/all_public_uvr_models/resolve/main/UVR-MDX-NET-Voc_FT.onnx',
    primaryStem: 'Vocals',
    mdxParams: {
      compensate: 1.021,
      mdx_dim_f_set: 3072,
      mdx_dim_t_set: 8,
      mdx_n_fft_scale_set: 7680,
    },
  },
  Kim_Vocal_2: {
    id: 'Kim_Vocal_2',
    shortLabel: 'Kim Vocal 2',
    optionLabel: 'Kim Vocal 2 — High-Accuracy Vocals (~64 MB)',
    summary: 'High-accuracy 7680-FFT vocal model for dense mixes and clean acapellas.',
    tier: 'hq',
    architecture: 'mdx',
    sizeMb: 64,
    downloadUrl: 'https://huggingface.co/Blane187/all_public_uvr_models/resolve/main/Kim_Vocal_2.onnx',
    primaryStem: 'Vocals',
    mdxParams: {
      compensate: 1.009,
      mdx_dim_f_set: 3072,
      mdx_dim_t_set: 8,
      mdx_n_fft_scale_set: 7680,
    },
  },
  UVR_MDXNET_Main: {
    id: 'UVR_MDXNET_Main',
    shortLabel: 'MDX-Net Main',
    optionLabel: 'MDX-Net Main — Classic All-Rounder (~64 MB)',
    summary: 'Classic general-purpose full vocal-removal model.',
    tier: 'hq',
    architecture: 'mdx',
    sizeMb: 64,
    downloadUrl: 'https://huggingface.co/Blane187/all_public_uvr_models/resolve/main/UVR_MDXNET_Main.onnx',
    primaryStem: 'Vocals',
    mdxParams: {
      compensate: 1.043,
      mdx_dim_f_set: 3072,
      mdx_dim_t_set: 8,
      mdx_n_fft_scale_set: 7680,
    },
  },
  HTDemucs: {
    id: 'HTDemucs',
    shortLabel: 'HT-Demucs (Studio)',
    optionLabel: 'HT-Demucs — Hybrid Transformer Studio Flagship (~172 MB, Slower on Phones)',
    summary: 'Meta Hybrid Transformer (waveform + spectrogram) — studio quality, slower on phones.',
    tier: 'studio',
    architecture: 'htdemucs',
    sizeMb: 172,
    downloadUrl:
      'https://huggingface.co/timcsy/demucs-web-onnx/resolve/main/htdemucs_embedded.onnx',
    primaryStem: 'Vocals',
  },
};

export function isValidAiModelId(value: unknown): value is AiModelId {
  return typeof value === 'string' && Object.prototype.hasOwnProperty.call(AI_MODEL_CATALOG, value);
}

export function getAiModelInfo(modelId: AiModelId | null | undefined): AiModelInfo {
  if (modelId && isValidAiModelId(modelId)) {
    return AI_MODEL_CATALOG[modelId];
  }
  return AI_MODEL_CATALOG.UVR_MDXNET_KARA_2;
}

export interface AppSettings {
  showKey: boolean;
  showLivePitch: boolean;
  livePitchSource: LivePitchSource;
  showFineTune: boolean;
  showSpeed: boolean;
  showLoop: boolean;
  aiModel: AiModelId;
  separationQuality: SeparationQuality;
  autoSeparate: boolean;
  formantCompensation: boolean;
  autoLevelVocals: boolean;
  exportFormat: ExportFormat;
}

export type ProjectSettingKey = Exclude<keyof AppSettings, 'autoSeparate'>;
export type ProjectSettingsOverrides = Partial<Pick<AppSettings, ProjectSettingKey>>;

export function resolveProjectSettings(
  globalSettings: AppSettings,
  overrides?: ProjectSettingsOverrides | null
): AppSettings {
  if (!overrides) return { ...globalSettings };
  return {
    ...globalSettings,
    ...overrides,
  };
}

export const DEFAULT_SETTINGS: AppSettings = {
  showKey: true,
  showLivePitch: true,
  livePitchSource: 'vocals',
  showFineTune: false,
  showSpeed: true,
  showLoop: true,
  aiModel: 'UVR_MDXNET_KARA_2',
  separationQuality: 'balanced',
  autoSeparate: true,
  formantCompensation: true,
  autoLevelVocals: true,
  exportFormat: 'wav24',
};

const STORAGE_KEY = 'track_studio_settings_v1';

export function loadSettings(): AppSettings {
  try {
    const raw = window.localStorage.getItem(STORAGE_KEY);
    if (!raw) return { ...DEFAULT_SETTINGS };
    const parsed = JSON.parse(raw) as Partial<AppSettings> & { exportFormat?: string };
    // Migrate legacy 'wav' setting seamlessly to studio-grade 24-bit lossless WAV
    let exportFormat: ExportFormat = DEFAULT_SETTINGS.exportFormat;
    if (
      parsed.exportFormat === 'wav24' ||
      parsed.exportFormat === 'wav32f' ||
      parsed.exportFormat === 'wav16' ||
      parsed.exportFormat === 'mp3'
    ) {
      exportFormat = parsed.exportFormat;
    } else if (parsed.exportFormat === 'wav') {
      exportFormat = 'wav24';
    }
    const aiModel: AiModelId = isValidAiModelId(parsed.aiModel)
      ? parsed.aiModel
      : DEFAULT_SETTINGS.aiModel;
    const separationQuality: SeparationQuality =
      parsed.separationQuality === 'balanced' ||
      parsed.separationQuality === 'high' ||
      parsed.separationQuality === 'studio'
        ? parsed.separationQuality
        : DEFAULT_SETTINGS.separationQuality;
    return {
      ...DEFAULT_SETTINGS,
      ...parsed,
      aiModel,
      separationQuality,
      exportFormat,
    };
  } catch {
    return { ...DEFAULT_SETTINGS };
  }
}

export function saveSettings(settings: AppSettings): void {
  try {
    window.localStorage.setItem(STORAGE_KEY, JSON.stringify(settings));
  } catch {
    // Ignore storage quota / private-browsing errors
  }
}

export function resetSettings(): AppSettings {
  const fresh = { ...DEFAULT_SETTINGS };
  saveSettings(fresh);
  return fresh;
}
