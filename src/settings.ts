export type AiModelId = 'UVR_MDXNET_KARA_2' | 'UVR-MDX-NET-Voc_FT' | 'Kim_Vocal_2';
export type ExportFormat = 'wav' | 'mp3';
export type LivePitchSource = 'vocals' | 'mix';

export interface AppSettings {
  showKey: boolean;
  showLivePitch: boolean;
  livePitchSource: LivePitchSource;
  showFineTune: boolean;
  showSpeed: boolean;
  showLoop: boolean;
  aiModel: AiModelId;
  autoSeparate: boolean;
  formantCompensation: boolean;
  autoLevelVocals: boolean;
  exportFormat: ExportFormat;
}

export const DEFAULT_SETTINGS: AppSettings = {
  showKey: true,
  showLivePitch: true,
  livePitchSource: 'vocals',
  showFineTune: false,
  showSpeed: true,
  showLoop: true,
  aiModel: 'UVR_MDXNET_KARA_2',
  autoSeparate: true,
  formantCompensation: true,
  autoLevelVocals: true,
  exportFormat: 'wav',
};

const STORAGE_KEY = 'track_studio_settings_v1';

export function loadSettings(): AppSettings {
  try {
    const raw = window.localStorage.getItem(STORAGE_KEY);
    if (!raw) return { ...DEFAULT_SETTINGS };
    const parsed = JSON.parse(raw) as Partial<AppSettings>;
    return {
      ...DEFAULT_SETTINGS,
      ...parsed,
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
