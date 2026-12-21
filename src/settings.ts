export type AiModelId = 'UVR_MDXNET_KARA_2' | 'UVR-MDX-NET-Voc_FT' | 'Kim_Vocal_2';
export type ExportFormat = 'wav24' | 'wav32f' | 'wav16' | 'mp3';
export type SeparationQuality = 'balanced' | 'high';
export type LivePitchSource = 'vocals' | 'mix';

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
    return {
      ...DEFAULT_SETTINGS,
      ...parsed,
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
