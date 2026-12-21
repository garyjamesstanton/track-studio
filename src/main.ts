import { TrackAudioEngine, type PlaybackSnapshot } from './audioEngine';
import { buildExportFilename, exportFinalTrack, formatExportBadgeLabel } from './exporter';
import { detectMusicalKey, transposeKey, type KeyDetectionResult } from './pitch';
import {
  clearModelCache,
  getHardwareCapabilitySummary,
  inspectModelCache,
  separateAudioLocally,
  SeparationAbortedError,
} from './separator';
import {
  AI_MODEL_CATALOG,
  AI_MODEL_IDS,
  getAiModelInfo,
  loadSettings,
  resetSettings,
  resolveProjectSettings,
  saveSettings,
  type AiModelId,
  type AppSettings,
  type ExportFormat,
  type LivePitchSource,
  type ProjectSettingKey,
  type ProjectSettingsOverrides,
  type SeparationQuality,
} from './settings';
import {
  clearSeparationCheckpoint,
  createFolder,
  createProjectFromFile,
  deleteFolder,
  deleteProject,
  deleteProjectStemVersion,
  formatBytes,
  getLibraryStorageStats,
  getProject,
  getProjectActiveStemModelId,
  getProjectCheckpoints,
  getProjectStemVersions,
  listFolders,
  listProjects,
  loadProjectAudio,
  loadProjectOriginalBuffer,
  loadProjectOriginalFile,
  loadProjectStemBuffers,
  renameFolder,
  saveProjectStems,
  setProjectActiveStem,
  updateProjectMeta,
  type FolderRecord,
  type ProjectRecord,
} from './storage';

const engine = new TrackAudioEngine();
let globalSettings: AppSettings = loadSettings();
let settingsModalMode: 'global' | 'project' = 'global';

// Library state
let allFolders: FolderRecord[] = [];
let allProjects: ProjectRecord[] = [];
let currentFolderId: string | null = null;
let searchQuery = '';

// Active Studio project state
type StudioTab = 'mixer' | 'stems';
let activeStudioTab: StudioTab = 'mixer';
let activeProject: ProjectRecord | null = null;
let currentFile: File | null = null;
let detectedKey: KeyDetectionResult | null = null;
let waveformPeaks: Float32Array | null = null;
let semitones = 0;
let cents = 0;
let speedCoarse = 100; // 50..150 in 5% steps
let speedFine = 0; // -5..+5 in 1% steps
let isExporting = false;
let metaSaveTimer: number | null = null;
let isSwitchingStems = false;

// Stem Manager selection & sequential batch queue state
const selectedStemModelsForQueue = new Set<AiModelId>();

interface QueuedSeparationTask {
  id: string;
  projectId: string;
  projectName: string;
  modelId: AiModelId;
  separationQuality: SeparationQuality;
  resumeFromCheckpoint: boolean;
  activateOnFinish: boolean;
}

let separationQueue: QueuedSeparationTask[] = [];
let queuePaused = false;
let queueTaskSeq = 0;

interface ActiveSeparationJob {
  projectId: string | null;
  projectName: string;
  modelId: AiModelId;
  separationQuality: SeparationQuality;
  activateOnFinish: boolean;
  startedAtMs: number;
  percent: number | null;
  message: string;
  detail: string;
  completedChunks?: number;
  totalChunks?: number;
  abortController: AbortController;
  pendingAction: 'pause' | 'cancel' | 'restart' | null;
  donePromise: Promise<void>;
}

let activeJob: ActiveSeparationJob | null = null;
let jobElapsedTimer: number | null = null;
// Projects explicitly paused by the user in this session (suppresses immediate auto-resume)
const userPausedProjectIds = new Set<string>();

let lastSnapshot: PlaybackSnapshot = {
  currentTime: 0,
  duration: 0,
  isPlaying: false,
  loopStart: null,
  loopEnd: null,
  livePitch: null,
  vocalAutoGainDb: 0,
};

// DOM references
const $ = <T extends HTMLElement>(id: string) => document.getElementById(id) as T;

// Top bar & views
const backToLibraryBtn = $<HTMLButtonElement>('backToLibraryBtn');
const brandHeader = $<HTMLElement>('brandHeader');
const homeView = $<HTMLElement>('homeView');
const studioView = $<HTMLElement>('studioView');

// Background separation banner DOM
const bgJobBanner = $<HTMLElement>('bgJobBanner');
const bgJobBadge = $<HTMLElement>('bgJobBadge');
const bgJobTitle = $<HTMLElement>('bgJobTitle');
const bgJobPauseBtn = $<HTMLButtonElement>('bgJobPauseBtn');
const bgJobStopBtn = $<HTMLButtonElement>('bgJobStopBtn');
const bgJobViewBtn = $<HTMLButtonElement>('bgJobViewBtn');
const bgJobDetail = $<HTMLElement>('bgJobDetail');
const bgJobMeta = $<HTMLElement>('bgJobMeta');
const bgJobProgressBar = $<HTMLElement>('bgJobProgressBar');

// Paused / interrupted separation banner DOM
const pausedJobBanner = $<HTMLElement>('pausedJobBanner');
const pausedJobBadge = $<HTMLElement>('pausedJobBadge');
const pausedJobTitle = $<HTMLElement>('pausedJobTitle');
const pausedJobResumeBtn = $<HTMLButtonElement>('pausedJobResumeBtn');
const pausedJobDiscardBtn = $<HTMLButtonElement>('pausedJobDiscardBtn');
const pausedJobDetail = $<HTMLElement>('pausedJobDetail');

// Library DOM
const fileInput = $<HTMLInputElement>('fileInput');
const dropZone = $<HTMLElement>('dropZone');
const chooseFileBtn = $<HTMLButtonElement>('chooseFileBtn');
const newProjectBtn = $<HTMLButtonElement>('newProjectBtn');
const newFolderBtn = $<HTMLButtonElement>('newFolderBtn');
const folderBreadcrumbs = $<HTMLElement>('folderBreadcrumbs');
const librarySearchWrap = $<HTMLElement>('librarySearchWrap');
const librarySearchInput = $<HTMLInputElement>('librarySearchInput');
const libraryLoading = $<HTMLElement>('libraryLoading');
const foldersSection = $<HTMLElement>('foldersSection');
const foldersList = $<HTMLElement>('foldersList');
const projectsSection = $<HTMLElement>('projectsSection');
const projectsList = $<HTMLElement>('projectsList');
const libraryEmptySearch = $<HTMLElement>('libraryEmptySearch');

// Studio DOM
const changeTrackBtn = $<HTMLButtonElement>('changeTrackBtn');
const trackNameEl = $<HTMLElement>('trackName');
const renameCurrentProjectBtn = $<HTMLButtonElement>('renameCurrentProjectBtn');
const trackSubEl = $<HTMLElement>('trackSub');
const currentProjectFolderBtn = $<HTMLButtonElement>('currentProjectFolderBtn');
const saveStateBadge = $<HTMLElement>('saveStateBadge');
const memoryWarning = $<HTMLElement>('memoryWarning');

const activeStemRow = $<HTMLElement>('activeStemRow');
const activeStemSelect = $<HTMLSelectElement>('activeStemSelect');
const openStemManagerQuickBtn = $<HTMLButtonElement>('openStemManagerQuickBtn');

const studioTabMixer = $<HTMLButtonElement>('studioTabMixer');
const studioTabStems = $<HTMLButtonElement>('studioTabStems');
const stemManagerCountBadge = $<HTMLElement>('stemManagerCountBadge');
const studioMixerPanel = $<HTMLElement>('studioMixerPanel');
const stemManagerPanel = $<HTMLElement>('stemManagerPanel');

const stemManagerSummary = $<HTMLElement>('stemManagerSummary');
const stemListenOriginalBtn = $<HTMLButtonElement>('stemListenOriginalBtn');
const stemQueueBar = $<HTMLElement>('stemQueueBar');
const stemQueueBadge = $<HTMLElement>('stemQueueBadge');
const stemQueueText = $<HTMLElement>('stemQueueText');
const stemResumeQueueBtn = $<HTMLButtonElement>('stemResumeQueueBtn');
const stemClearQueueBtn = $<HTMLButtonElement>('stemClearQueueBtn');
const stemQueueQuality = $<HTMLSelectElement>('stemQueueQuality');
const stemSelectMissingBtn = $<HTMLButtonElement>('stemSelectMissingBtn');
const stemClearSelectionBtn = $<HTMLButtonElement>('stemClearSelectionBtn');
const stemQueueSelectedBtn = $<HTMLButtonElement>('stemQueueSelectedBtn');
const stemSelectAllCheckbox = $<HTMLInputElement>('stemSelectAllCheckbox');
const stemManagerBody = $<HTMLTableSectionElement>('stemManagerBody');

const aiBadge = $<HTMLElement>('aiBadge');
const aiMessage = $<HTMLElement>('aiMessage');
const runAiBtn = $<HTMLButtonElement>('runAiBtn');
const pauseAiBtn = $<HTMLButtonElement>('pauseAiBtn');
const stopAiBtn = $<HTMLButtonElement>('stopAiBtn');
const restartAiBtn = $<HTMLButtonElement>('restartAiBtn');
const swapStemsBtn = $<HTMLButtonElement>('swapStemsBtn');
const aiProgressWrap = $<HTMLElement>('aiProgressWrap');
const aiProgressDetail = $<HTMLElement>('aiProgressDetail');
const aiProgressMeta = $<HTMLElement>('aiProgressMeta');
const aiProgressTrack = $<HTMLElement>('aiProgressTrack');
const aiProgressBar = $<HTMLElement>('aiProgressBar');

const waveformCanvas = $<HTMLCanvasElement>('waveformCanvas');
const currentTimeLabel = $<HTMLElement>('currentTimeLabel');
const durationLabel = $<HTMLElement>('durationLabel');
const skipBackBtn = $<HTMLButtonElement>('skipBackBtn');
const playPauseBtn = $<HTMLButtonElement>('playPauseBtn');
const skipFwdBtn = $<HTMLButtonElement>('skipFwdBtn');

const loopRow = $<HTMLElement>('loopRow');
const setLoopABtn = $<HTMLButtonElement>('setLoopABtn');
const setLoopBBtn = $<HTMLButtonElement>('setLoopBBtn');
const clearLoopBtn = $<HTMLButtonElement>('clearLoopBtn');
const loopStatus = $<HTMLElement>('loopStatus');

const resetVolumesBtn = $<HTMLButtonElement>('resetVolumesBtn');
const vocalAutoGainPill = $<HTMLElement>('vocalAutoGainPill');
const vocalPercentLabel = $<HTMLElement>('vocalPercentLabel');
const vocalNotReadyHint = $<HTMLElement>('vocalNotReadyHint');
const vocalSlider = $<HTMLInputElement>('vocalSlider');
const presetNoVocals = $<HTMLButtonElement>('presetNoVocals');
const presetGuide = $<HTMLButtonElement>('presetGuide');
const presetOriginal = $<HTMLButtonElement>('presetOriginal');

const backingStemLabel = $<HTMLElement>('backingStemLabel');
const backingPercentLabel = $<HTMLElement>('backingPercentLabel');
const backingSlider = $<HTMLInputElement>('backingSlider');
const presetBackingMute = $<HTMLButtonElement>('presetBackingMute');
const presetBackingHalf = $<HTMLButtonElement>('presetBackingHalf');
const presetBackingOriginal = $<HTMLButtonElement>('presetBackingOriginal');

const resetPitchBtn = $<HTMLButtonElement>('resetPitchBtn');
const keyDisplayRow = $<HTMLElement>('keyDisplayRow');
const originalKeyValue = $<HTMLElement>('originalKeyValue');
const transposedKeyValue = $<HTMLElement>('transposedKeyValue');

const pitchDownBtn = $<HTMLButtonElement>('pitchDownBtn');
const pitchUpBtn = $<HTMLButtonElement>('pitchUpBtn');
const semitoneValue = $<HTMLElement>('semitoneValue');
const semitoneHint = $<HTMLElement>('semitoneHint');

const fineTuneRow = $<HTMLElement>('fineTuneRow');
const centsSlider = $<HTMLInputElement>('centsSlider');
const centsValue = $<HTMLElement>('centsValue');

const livePitchRow = $<HTMLElement>('livePitchRow');
const livePitchSourceLabel = $<HTMLElement>('livePitchSourceLabel');
const liveNoteValue = $<HTMLElement>('liveNoteValue');
const liveHzValue = $<HTMLElement>('liveHzValue');
const liveCentsLabel = $<HTMLElement>('liveCentsLabel');
const tunerNeedle = $<HTMLElement>('tunerNeedle');

const speedCard = $<HTMLElement>('speedCard');
const resetSpeedBtn = $<HTMLButtonElement>('resetSpeedBtn');
const speedDownBtn = $<HTMLButtonElement>('speedDownBtn');
const speedUpBtn = $<HTMLButtonElement>('speedUpBtn');
const speedValue = $<HTMLElement>('speedValue');
const speedHint = $<HTMLElement>('speedHint');
const speedFineSlider = $<HTMLInputElement>('speedFineSlider');
const speedFineValue = $<HTMLElement>('speedFineValue');

const saveTrackBtn = $<HTMLButtonElement>('saveTrackBtn');
const exportFormatBadge = $<HTMLElement>('exportFormatBadge');
const exportProgressText = $<HTMLElement>('exportProgressText');

// Settings modal elements
const openSettingsBtn = $<HTMLButtonElement>('openSettingsBtn');
const closeSettingsBtn = $<HTMLButtonElement>('closeSettingsBtn');
const settingsOverlay = $<HTMLElement>('settingsOverlay');
const settingsTitle = $<HTMLElement>('settingsTitle');
const settingsSubtitle = $<HTMLElement>('settingsSubtitle');
const settingsScopeBar = $<HTMLElement>('settingsScopeBar');
const settingsScopeText = $<HTMLElement>('settingsScopeText');
const settingsSwitchScopeBtn = $<HTMLButtonElement>('settingsSwitchScopeBtn');

const settingShowKey = $<HTMLInputElement>('settingShowKey');
const settingShowLivePitch = $<HTMLInputElement>('settingShowLivePitch');
const settingLivePitchSource = $<HTMLSelectElement>('settingLivePitchSource');
const settingShowFineTune = $<HTMLInputElement>('settingShowFineTune');
const settingShowSpeed = $<HTMLInputElement>('settingShowSpeed');
const settingShowLoop = $<HTMLInputElement>('settingShowLoop');
const settingAiModel = $<HTMLSelectElement>('settingAiModel');
const settingSeparationQuality = $<HTMLSelectElement>('settingSeparationQuality');
const settingAutoSeparateRow = $<HTMLElement>('settingAutoSeparateRow');
const settingAutoSeparate = $<HTMLInputElement>('settingAutoSeparate');
const settingFormantComp = $<HTMLInputElement>('settingFormantComp');
const settingAutoLevelVocals = $<HTMLInputElement>('settingAutoLevelVocals');
const settingExportFormat = $<HTMLSelectElement>('settingExportFormat');

const hardwareStatus = $<HTMLElement>('hardwareStatus');
const libraryStorageStatus = $<HTMLElement>('libraryStorageStatus');
const cacheStatus = $<HTMLElement>('cacheStatus');
const clearCacheBtn = $<HTMLButtonElement>('clearCacheBtn');
const resetSettingsBtn = $<HTMLButtonElement>('resetSettingsBtn');

// Name modal
const nameModalOverlay = $<HTMLElement>('nameModalOverlay');
const nameModalTitle = $<HTMLElement>('nameModalTitle');
const nameModalLabel = $<HTMLElement>('nameModalLabel');
const nameModalInput = $<HTMLInputElement>('nameModalInput');
const nameModalForm = $<HTMLFormElement>('nameModalForm');
const nameModalCloseBtn = $<HTMLButtonElement>('nameModalCloseBtn');
const nameModalCancelBtn = $<HTMLButtonElement>('nameModalCancelBtn');
const nameModalSaveBtn = $<HTMLButtonElement>('nameModalSaveBtn');

// Move modal
const moveModalOverlay = $<HTMLElement>('moveModalOverlay');
const moveModalSub = $<HTMLElement>('moveModalSub');
const moveFolderList = $<HTMLElement>('moveFolderList');
const moveNewFolderBtn = $<HTMLButtonElement>('moveNewFolderBtn');
const moveModalCloseBtn = $<HTMLButtonElement>('moveModalCloseBtn');
const moveModalCancelBtn = $<HTMLButtonElement>('moveModalCancelBtn');

// Confirm modal
const confirmModalOverlay = $<HTMLElement>('confirmModalOverlay');
const confirmModalTitle = $<HTMLElement>('confirmModalTitle');
const confirmModalBody = $<HTMLElement>('confirmModalBody');
const confirmModalCloseBtn = $<HTMLButtonElement>('confirmModalCloseBtn');
const confirmModalCancelBtn = $<HTMLButtonElement>('confirmModalCancelBtn');
const confirmModalOkBtn = $<HTMLButtonElement>('confirmModalOkBtn');

const toastEl = $<HTMLElement>('toast');

// ---------------- Utilities ----------------

let toastTimer: number | null = null;
function showToast(msg: string): void {
  toastEl.textContent = msg;
  toastEl.classList.remove('hidden');
  if (toastTimer !== null) window.clearTimeout(toastTimer);
  toastTimer = window.setTimeout(() => {
    toastEl.classList.add('hidden');
  }, 3400);
}

function formatTime(sec: number): string {
  if (!Number.isFinite(sec) || sec < 0) return '0:00';
  const m = Math.floor(sec / 60);
  const s = Math.floor(sec % 60);
  return `${m}:${s.toString().padStart(2, '0')}`;
}

function formatModelLabel(modelId: AiModelId | null): string {
  if (!modelId) return 'AI';
  return getAiModelInfo(modelId).shortLabel;
}

function isAnyModalOpen(): boolean {
  return (
    !settingsOverlay.classList.contains('hidden') ||
    !nameModalOverlay.classList.contains('hidden') ||
    !moveModalOverlay.classList.contains('hidden') ||
    !confirmModalOverlay.classList.contains('hidden')
  );
}

function setSaveState(text: string, isSaving = false): void {
  saveStateBadge.textContent = text;
  saveStateBadge.classList.toggle('saving', isSaving);
}

function getFolderName(folderId: string | null): string {
  if (!folderId) return 'My Projects';
  const found = allFolders.find((f) => f.id === folderId);
  return found ? found.name : 'My Projects';
}

function updateCurrentProjectFolderPill(): void {
  const name = getFolderName(activeProject?.folderId ?? null);
  currentProjectFolderBtn.textContent = `📁 ${name}`;
}

// ---------------- In-App Modals ----------------

let nameModalHandler: ((value: string) => Promise<void> | void) | null = null;

function openNameModal(opts: {
  title: string;
  label: string;
  initialValue?: string;
  placeholder?: string;
  submitLabel?: string;
  onSubmit: (value: string) => Promise<void> | void;
}): void {
  nameModalTitle.textContent = opts.title;
  nameModalLabel.textContent = opts.label;
  nameModalInput.value = opts.initialValue ?? '';
  nameModalInput.placeholder = opts.placeholder ?? '';
  nameModalSaveBtn.textContent = opts.submitLabel ?? 'Save';
  nameModalHandler = opts.onSubmit;
  nameModalOverlay.classList.remove('hidden');
  window.setTimeout(() => {
    nameModalInput.focus();
    nameModalInput.select();
  }, 20);
}

function closeNameModal(): void {
  nameModalOverlay.classList.add('hidden');
  nameModalHandler = null;
}

nameModalForm.addEventListener('submit', async (e) => {
  e.preventDefault();
  const val = nameModalInput.value.trim();
  if (!val) {
    showToast('Please enter a name.');
    return;
  }
  const handler = nameModalHandler;
  closeNameModal();
  if (handler) {
    try {
      await handler(val);
    } catch (err) {
      showToast(err instanceof Error ? err.message : 'Action failed');
    }
  }
});
nameModalCloseBtn.addEventListener('click', closeNameModal);
nameModalCancelBtn.addEventListener('click', closeNameModal);
nameModalOverlay.addEventListener('click', (e) => {
  if (e.target === nameModalOverlay) closeNameModal();
});

let confirmHandler: (() => Promise<void> | void) | null = null;
let confirmCancelHandler: (() => void) | null = null;

function openConfirmModal(opts: {
  title: string;
  body: string;
  confirmLabel?: string;
  variant?: 'danger' | 'primary';
  onConfirm: () => Promise<void> | void;
  onCancel?: () => void;
}): void {
  confirmModalTitle.textContent = opts.title;
  confirmModalBody.textContent = opts.body;
  confirmModalOkBtn.textContent = opts.confirmLabel ?? 'Delete';
  const variant = opts.variant ?? 'danger';
  confirmModalOkBtn.classList.toggle('btn-danger', variant === 'danger');
  confirmModalOkBtn.classList.toggle('btn-primary', variant === 'primary');
  confirmHandler = opts.onConfirm;
  confirmCancelHandler = opts.onCancel ?? null;
  confirmModalOverlay.classList.remove('hidden');
}

function closeConfirmModal(invokeCancel = true): void {
  const cancelCb = confirmCancelHandler;
  confirmModalOverlay.classList.add('hidden');
  confirmHandler = null;
  confirmCancelHandler = null;
  if (invokeCancel && cancelCb) {
    cancelCb();
  }
}

confirmModalOkBtn.addEventListener('click', async () => {
  const handler = confirmHandler;
  closeConfirmModal(false);
  if (handler) {
    try {
      await handler();
    } catch (err) {
      showToast(err instanceof Error ? err.message : 'Action failed');
    }
  }
});
confirmModalCloseBtn.addEventListener('click', () => closeConfirmModal(true));
confirmModalCancelBtn.addEventListener('click', () => closeConfirmModal(true));
confirmModalOverlay.addEventListener('click', (e) => {
  if (e.target === confirmModalOverlay) closeConfirmModal(true);
});

let moveTargetProject: ProjectRecord | null = null;

function buildFolderTreeList(): Array<{ folder: FolderRecord; depth: number }> {
  const byParent = new Map<string | null, FolderRecord[]>();
  for (const f of allFolders) {
    const arr = byParent.get(f.parentId) ?? [];
    arr.push(f);
    byParent.set(f.parentId, arr);
  }
  const out: Array<{ folder: FolderRecord; depth: number }> = [];
  const visit = (parentId: string | null, depth: number) => {
    const children = (byParent.get(parentId) ?? []).sort((a, b) =>
      a.name.localeCompare(b.name, undefined, { sensitivity: 'base' })
    );
    for (const child of children) {
      out.push({ folder: child, depth });
      visit(child.id, depth + 1);
    }
  };
  visit(null, 0);
  return out;
}

function renderMoveFolderOptions(): void {
  if (!moveTargetProject) return;
  moveFolderList.innerHTML = '';

  const addOption = (label: string, folderId: string | null, depth = 0) => {
    const isCurrent = moveTargetProject!.folderId === folderId;
    const btn = document.createElement('button');
    btn.type = 'button';
    btn.className = `move-folder-option${isCurrent ? ' current' : ''}`;
    btn.style.paddingLeft = `${14 + depth * 18}px`;

    const left = document.createElement('span');
    left.textContent = `📁 ${label}`;
    btn.appendChild(left);

    if (isCurrent) {
      const tag = document.createElement('span');
      tag.className = 'badge badge-working';
      tag.textContent = 'Current';
      btn.appendChild(tag);
    }

    btn.addEventListener('click', async () => {
      const target = moveTargetProject;
      if (!target) return;
      closeMoveModal();
      const updated = await updateProjectMeta(target.id, { folderId });
      if (updated) {
        if (activeProject?.id === updated.id) {
          activeProject = updated;
          updateCurrentProjectFolderPill();
        }
        await refreshLibrary();
        showToast(`Moved "${updated.name}" to ${getFolderName(folderId)}`);
      }
    });

    moveFolderList.appendChild(btn);
  };

  addOption('My Projects (Top Level)', null, 0);
  for (const { folder, depth } of buildFolderTreeList()) {
    addOption(folder.name, folder.id, depth + 1);
  }
}

function openMoveModal(project: ProjectRecord): void {
  moveTargetProject = project;
  moveModalSub.textContent = `Choose where to store "${project.name}":`;
  renderMoveFolderOptions();
  moveModalOverlay.classList.remove('hidden');
}

function closeMoveModal(): void {
  moveModalOverlay.classList.add('hidden');
  moveTargetProject = null;
}

moveNewFolderBtn.addEventListener('click', () => {
  const projectToMove = moveTargetProject;
  openNameModal({
    title: 'New Folder',
    label: 'Folder name',
    placeholder: 'e.g. Sunday Setlist',
    submitLabel: 'Create',
    onSubmit: async (name) => {
      const created = await createFolder(name, currentFolderId);
      await refreshLibrary();
      if (projectToMove) {
        const updated = await updateProjectMeta(projectToMove.id, { folderId: created.id });
        if (updated && activeProject?.id === updated.id) {
          activeProject = updated;
          updateCurrentProjectFolderPill();
        }
        await refreshLibrary();
        closeMoveModal();
        showToast(`Created "${created.name}" & moved "${projectToMove.name}"`);
      } else {
        showToast(`Created folder "${created.name}"`);
      }
    },
  });
});

moveModalCloseBtn.addEventListener('click', closeMoveModal);
moveModalCancelBtn.addEventListener('click', closeMoveModal);
moveModalOverlay.addEventListener('click', (e) => {
  if (e.target === moveModalOverlay) closeMoveModal();
});

// ---------------- View Switching ----------------

function showHomeView(): void {
  homeView.classList.remove('hidden');
  studioView.classList.add('hidden');
  backToLibraryBtn.classList.add('hidden');
  brandHeader.classList.remove('hidden');
  syncActiveJobUI();
}

function showStudioView(): void {
  homeView.classList.add('hidden');
  studioView.classList.remove('hidden');
  backToLibraryBtn.classList.remove('hidden');
  brandHeader.classList.add('hidden');
  syncActiveJobUI();
}

async function navigateBackToLibrary(): Promise<void> {
  await flushProjectMetaSave();
  engine.stop();
  activeProject = null;
  currentFile = null;
  showHomeView();
  await refreshLibrary();
  if (activeJob) {
    showToast(`"${activeJob.projectName}" is still separating in the background.`);
  }
}

backToLibraryBtn.addEventListener('click', () => void navigateBackToLibrary());

// ---------------- Home Library Rendering ----------------

function getBreadcrumbChain(folderId: string | null): FolderRecord[] {
  const chain: FolderRecord[] = [];
  let cursor = folderId;
  const visited = new Set<string>();
  while (cursor && !visited.has(cursor)) {
    visited.add(cursor);
    const f = allFolders.find((item) => item.id === cursor);
    if (!f) break;
    chain.unshift(f);
    cursor = f.parentId;
  }
  return chain;
}

function countItemsInFolder(folderId: string): { folders: number; projects: number } {
  const directFolders = allFolders.filter((f) => f.parentId === folderId).length;
  const directProjects = allProjects.filter((p) => p.folderId === folderId).length;
  return { folders: directFolders, projects: directProjects };
}

function renderBreadcrumbs(): void {
  folderBreadcrumbs.innerHTML = '';
  const chain = getBreadcrumbChain(currentFolderId);

  const rootBtn = document.createElement('button');
  rootBtn.type = 'button';
  rootBtn.className = `crumb-btn${chain.length === 0 ? ' active' : ''}`;
  rootBtn.textContent = 'My Projects';
  if (chain.length > 0) {
    rootBtn.addEventListener('click', () => {
      currentFolderId = null;
      searchQuery = '';
      librarySearchInput.value = '';
      renderLibrary();
    });
  }
  folderBreadcrumbs.appendChild(rootBtn);

  chain.forEach((folder, idx) => {
    const sep = document.createElement('span');
    sep.className = 'crumb-sep';
    sep.textContent = '›';
    folderBreadcrumbs.appendChild(sep);

    const isLast = idx === chain.length - 1;
    const btn = document.createElement('button');
    btn.type = 'button';
    btn.className = `crumb-btn${isLast ? ' active' : ''}`;
    btn.textContent = folder.name;
    if (!isLast) {
      btn.addEventListener('click', () => {
        currentFolderId = folder.id;
        searchQuery = '';
        librarySearchInput.value = '';
        renderLibrary();
      });
    }
    folderBreadcrumbs.appendChild(btn);
  });
}

function renderLibrary(): void {
  // Ensure currentFolderId still exists
  if (currentFolderId && !allFolders.some((f) => f.id === currentFolderId)) {
    currentFolderId = null;
  }

  renderBreadcrumbs();

  const hasAnyItemsAtAll = allFolders.length > 0 || allProjects.length > 0;
  librarySearchWrap.classList.toggle('hidden', !hasAnyItemsAtAll);

  const q = searchQuery.trim().toLowerCase();
  const visibleFolders = q
    ? allFolders.filter((f) => f.name.toLowerCase().includes(q))
    : allFolders.filter((f) => f.parentId === currentFolderId);

  const visibleProjects = q
    ? allProjects.filter(
        (p) =>
          p.name.toLowerCase().includes(q) ||
          p.fileName.toLowerCase().includes(q) ||
          (p.detectedKey?.label.toLowerCase().includes(q) ?? false)
      )
    : allProjects.filter((p) => p.folderId === currentFolderId);

  // Render folders
  foldersList.innerHTML = '';
  foldersSection.classList.toggle('hidden', visibleFolders.length === 0);
  for (const folder of visibleFolders) {
    const counts = countItemsInFolder(folder.id);
    const countParts: string[] = [];
    if (counts.folders > 0) {
      countParts.push(`${counts.folders} ${counts.folders === 1 ? 'folder' : 'folders'}`);
    }
    if (counts.projects > 0) {
      countParts.push(`${counts.projects} ${counts.projects === 1 ? 'project' : 'projects'}`);
    }
    const countText = countParts.length > 0 ? countParts.join(', ') : 'Empty';

    const card = document.createElement('div');
    card.className = 'folder-card';
    card.setAttribute('role', 'button');
    card.tabIndex = 0;

    const main = document.createElement('div');
    main.className = 'folder-card-main';
    main.innerHTML = `<span class="folder-icon" aria-hidden="true">📁</span>`;

    const info = document.createElement('div');
    info.className = 'folder-info';
    const nameEl = document.createElement('div');
    nameEl.className = 'folder-name';
    nameEl.textContent = folder.name;
    const countEl = document.createElement('div');
    countEl.className = 'folder-count';
    countEl.textContent = countText;
    info.append(nameEl, countEl);
    main.appendChild(info);

    const actions = document.createElement('div');
    actions.className = 'item-actions';

    const renameBtn = document.createElement('button');
    renameBtn.type = 'button';
    renameBtn.className = 'mini-icon-btn';
    renameBtn.textContent = '✎';
    renameBtn.title = 'Rename folder';
    renameBtn.setAttribute('aria-label', `Rename folder ${folder.name}`);
    renameBtn.addEventListener('click', (e) => {
      e.stopPropagation();
      openNameModal({
        title: 'Rename Folder',
        label: 'Folder name',
        initialValue: folder.name,
        submitLabel: 'Rename',
        onSubmit: async (newName) => {
          await renameFolder(folder.id, newName);
          await refreshLibrary();
          showToast(`Renamed folder to "${newName}"`);
        },
      });
    });

    const delBtn = document.createElement('button');
    delBtn.type = 'button';
    delBtn.className = 'mini-icon-btn danger';
    delBtn.textContent = '🗑';
    delBtn.title = 'Delete folder';
    delBtn.setAttribute('aria-label', `Delete folder ${folder.name}`);
    delBtn.addEventListener('click', (e) => {
      e.stopPropagation();
      const parentName = getFolderName(folder.parentId);
      openConfirmModal({
        title: `Delete "${folder.name}"?`,
        body: `This deletes the folder only. Any projects or subfolders inside will be safely moved to "${parentName}".`,
        confirmLabel: 'Delete Folder',
        onConfirm: async () => {
          await deleteFolder(folder.id);
          await refreshLibrary();
          showToast(`Deleted folder "${folder.name}"`);
        },
      });
    });

    actions.append(renameBtn, delBtn);
    card.append(main, actions);

    const openFolder = () => {
      currentFolderId = folder.id;
      searchQuery = '';
      librarySearchInput.value = '';
      renderLibrary();
    };
    card.addEventListener('click', openFolder);
    card.addEventListener('keydown', (e) => {
      if (e.key === 'Enter' || e.key === ' ') {
        e.preventDefault();
        openFolder();
      }
    });

    foldersList.appendChild(card);
  }

  // Render projects
  projectsList.innerHTML = '';
  projectsSection.classList.toggle('hidden', visibleProjects.length === 0);
  for (const project of visibleProjects) {
    const card = document.createElement('div');
    card.className = 'project-card';
    card.setAttribute('role', 'button');
    card.tabIndex = 0;

    const main = document.createElement('div');
    main.className = 'project-card-main';

    const top = document.createElement('div');
    top.className = 'project-card-top';

    const title = document.createElement('span');
    title.className = 'project-card-name';
    title.textContent = project.name;

    const statusBadge = document.createElement('span');
    const isThisJobActive = activeJob !== null && activeJob.projectId === project.id;
    const queuedForProj = separationQueue.filter((t) => t.projectId === project.id).length;
    const savedStemCount = Object.keys(getProjectStemVersions(project)).length;
    const cp = project.separationCheckpoint;
    const hasCp = Boolean(cp && cp.totalChunks > 0);
    if (isThisJobActive) {
      statusBadge.className = 'badge badge-working';
      statusBadge.dataset.activeJobBadge = project.id;
      const baseText =
        activeJob!.percent !== null ? `Separating ${activeJob!.percent}%` : 'Separating…';
      statusBadge.textContent = queuedForProj > 0 ? `${baseText} (+${queuedForProj})` : baseText;
    } else if (queuedForProj > 0) {
      statusBadge.className = 'badge badge-queued';
      statusBadge.textContent = `Queued (${queuedForProj})`;
    } else if (hasCp && cp) {
      const pct = Math.min(99, Math.round((cp.completedChunks / cp.totalChunks) * 100));
      statusBadge.className = 'badge badge-warn';
      statusBadge.textContent = `Paused ${pct}%`;
    } else if (savedStemCount > 1) {
      statusBadge.className = 'badge badge-ready';
      statusBadge.textContent = `${savedStemCount} AI Stems`;
    } else if (project.hasSeparatedStems) {
      statusBadge.className = 'badge badge-ready';
      statusBadge.textContent = 'AI Stems Saved';
    } else {
      statusBadge.className = 'badge badge-neutral';
      statusBadge.textContent = 'Original Only';
    }

    top.append(title, statusBadge);

    const metaParts: string[] = [formatTime(project.duration)];
    if (hasCp && cp && !isThisJobActive) {
      metaParts.push(`${cp.completedChunks}/${cp.totalChunks} chunks saved`);
    }
    if (project.detectedKey) {
      const keyLabel =
        project.semitones !== 0
          ? `${project.detectedKey.label} → ${transposeKey(project.detectedKey, project.semitones)}`
          : project.detectedKey.label;
      metaParts.push(keyLabel);
    }
    if (project.semitones !== 0) {
      metaParts.push(`${project.semitones > 0 ? '+' : ''}${project.semitones} st`);
    }
    const savedSpeedPct = project.speedPercent ?? 100;
    if (savedSpeedPct !== 100) {
      metaParts.push(`Speed ${savedSpeedPct}%`);
    }
    if (project.hasSeparatedStems) {
      metaParts.push(`Vocals ${Math.round(project.vocalLevel * 100)}%`);
      const backingPct = Math.round((project.backingLevel ?? 1.0) * 100);
      if (backingPct !== 100) {
        metaParts.push(`Backing ${backingPct}%`);
      }
    }
    if (q && project.folderId) {
      metaParts.push(`📁 ${getFolderName(project.folderId)}`);
    }
    if (project.storageBytes > 0) {
      metaParts.push(formatBytes(project.storageBytes));
    }

    const meta = document.createElement('div');
    meta.className = 'project-card-meta';
    meta.textContent = metaParts.join(' • ');

    main.append(top, meta);

    const actions = document.createElement('div');
    actions.className = 'item-actions';

    const renameBtn = document.createElement('button');
    renameBtn.type = 'button';
    renameBtn.className = 'mini-icon-btn';
    renameBtn.textContent = '✎';
    renameBtn.title = 'Rename project';
    renameBtn.setAttribute('aria-label', `Rename project ${project.name}`);
    renameBtn.addEventListener('click', (e) => {
      e.stopPropagation();
      openNameModal({
        title: 'Rename Project',
        label: 'Project name',
        initialValue: project.name,
        submitLabel: 'Rename',
        onSubmit: async (newName) => {
          await updateProjectMeta(project.id, { name: newName });
          if (activeJob?.projectId === project.id) {
            activeJob.projectName = newName;
            syncActiveJobUI();
          }
          await refreshLibrary();
          showToast(`Renamed to "${newName}"`);
        },
      });
    });

    const moveBtn = document.createElement('button');
    moveBtn.type = 'button';
    moveBtn.className = 'mini-icon-btn';
    moveBtn.textContent = '📁';
    moveBtn.title = 'Move to folder';
    moveBtn.setAttribute('aria-label', `Move project ${project.name} to folder`);
    moveBtn.addEventListener('click', (e) => {
      e.stopPropagation();
      openMoveModal(project);
    });

    const delBtn = document.createElement('button');
    delBtn.type = 'button';
    delBtn.className = 'mini-icon-btn danger';
    delBtn.textContent = '🗑';
    delBtn.title = 'Delete project';
    delBtn.setAttribute('aria-label', `Delete project ${project.name}`);
    delBtn.addEventListener('click', (e) => {
      e.stopPropagation();
      if (activeJob?.projectId === project.id) {
        showToast('Wait for vocal separation to finish before deleting this project.');
        return;
      }
      openConfirmModal({
        title: `Delete "${project.name}"?`,
        body: project.hasSeparatedStems
          ? `This permanently deletes the project and its saved AI vocal stems (${formatBytes(project.storageBytes)}) from this device.`
          : 'This permanently deletes this saved project from your device.',
        confirmLabel: 'Delete Project',
        onConfirm: async () => {
          clearSeparationQueueForProject(project.id);
          await deleteProject(project.id);
          await refreshLibrary();
          showToast(`Deleted "${project.name}"`);
        },
      });
    });

    actions.append(renameBtn, moveBtn, delBtn);
    card.append(main, actions);

    const openProj = () => void openSavedProject(project);
    card.addEventListener('click', openProj);
    card.addEventListener('keydown', (e) => {
      if (e.key === 'Enter' || e.key === ' ') {
        e.preventDefault();
        openProj();
      }
    });

    projectsList.appendChild(card);
  }

  const isEmptyView = visibleFolders.length === 0 && visibleProjects.length === 0;
  libraryEmptySearch.classList.toggle('hidden', !(q && isEmptyView));
  dropZone.classList.toggle('hidden', !(!q && isEmptyView));
  syncPausedJobBanner();
}

async function refreshLibrary(): Promise<void> {
  try {
    const [folders, projects] = await Promise.all([listFolders(), listProjects()]);
    allFolders = folders;
    allProjects = projects;
    renderLibrary();
  } catch (err) {
    console.warn('Could not load saved library:', err);
  }
}

// ---------------- Auto-Save Helpers ----------------

async function flushProjectMetaSave(): Promise<void> {
  if (metaSaveTimer !== null) {
    window.clearTimeout(metaSaveTimer);
    metaSaveTimer = null;
  }
  if (!activeProject) return;

  const { loopStart, loopEnd } = engine.getLoopRange();
  try {
    const updated = await updateProjectMeta(activeProject.id, {
      backingLevel: engine.getBackingLevel(),
      vocalLevel: engine.getVocalLevel(),
      semitones,
      cents,
      speedPercent: getSpeedPercent(),
      loopStart,
      loopEnd,
      detectedKey,
    });
    if (updated) {
      activeProject = updated;
      setSaveState('Saved locally', false);
    }
  } catch (err) {
    console.warn('Auto-save failed:', err);
  }
}

function scheduleProjectMetaSave(): void {
  if (!activeProject) return;
  setSaveState('Saving…', true);
  if (metaSaveTimer !== null) window.clearTimeout(metaSaveTimer);
  metaSaveTimer = window.setTimeout(() => {
    void flushProjectMetaSave();
  }, 260);
}

// ---------------- Waveform & Studio UI ----------------

function buildWaveformPeaks(buffer: AudioBuffer, bars = 180): Float32Array {
  const ch = buffer.getChannelData(0);
  const blockSize = Math.max(1, Math.floor(ch.length / bars));
  const peaks = new Float32Array(bars);
  let maxPeak = 0.01;

  for (let b = 0; b < bars; b++) {
    const start = b * blockSize;
    const end = Math.min(ch.length, start + blockSize);
    let max = 0;
    const stride = Math.max(1, Math.floor((end - start) / 128));
    for (let i = start; i < end; i += stride) {
      const v = Math.abs(ch[i]);
      if (v > max) max = v;
    }
    peaks[b] = max;
    if (max > maxPeak) maxPeak = max;
  }

  for (let b = 0; b < bars; b++) {
    peaks[b] /= maxPeak;
  }
  return peaks;
}

function drawWaveform(snap: PlaybackSnapshot): void {
  const dpr = window.devicePixelRatio || 1;
  const cssWidth = waveformCanvas.clientWidth || 300;
  const cssHeight = waveformCanvas.clientHeight || 96;
  const targetW = Math.round(cssWidth * dpr);
  const targetH = Math.round(cssHeight * dpr);

  if (waveformCanvas.width !== targetW || waveformCanvas.height !== targetH) {
    waveformCanvas.width = targetW;
    waveformCanvas.height = targetH;
  }

  const ctx = waveformCanvas.getContext('2d');
  if (!ctx) return;

  ctx.save();
  ctx.scale(dpr, dpr);
  ctx.clearRect(0, 0, cssWidth, cssHeight);

  const dur = snap.duration || 1;
  const progress = Math.max(0, Math.min(1, snap.currentTime / dur));

  if (snap.loopStart !== null) {
    const xA = (snap.loopStart / dur) * cssWidth;
    const xB = snap.loopEnd !== null ? (snap.loopEnd / dur) * cssWidth : cssWidth;
    ctx.fillStyle = 'rgba(56, 189, 248, 0.14)';
    ctx.fillRect(xA, 0, Math.max(2, xB - xA), cssHeight);
  }

  if (waveformPeaks) {
    const count = waveformPeaks.length;
    const step = cssWidth / count;
    const barW = Math.max(1.5, step - 1.2);
    const midY = cssHeight / 2;

    for (let i = 0; i < count; i++) {
      const x = i * step;
      const barH = Math.max(4, waveformPeaks[i] * (cssHeight - 16));
      const frac = i / count;
      ctx.fillStyle = frac <= progress ? '#38bdf8' : '#334155';
      ctx.fillRect(x, midY - barH / 2, barW, barH);
    }
  }

  const playX = progress * cssWidth;
  ctx.fillStyle = '#f8fafc';
  ctx.fillRect(Math.max(0, playX - 1), 0, 2, cssHeight);

  ctx.restore();
}

function formatQualityLabel(quality: SeparationQuality | null | undefined): string {
  if (quality === 'studio') return 'Studio Ultra (50% overlap + Dual-Pass Denoise)';
  if (quality === 'high') return 'High Fidelity (50% overlap)';
  return 'Balanced (25% overlap)';
}

function formatQualitySuffix(quality: SeparationQuality | null | undefined): string {
  if (quality === 'studio') return ', Studio Ultra';
  if (quality === 'high') return ', High Fidelity';
  return '';
}

function getEffectiveSettings(project: ProjectRecord | null = activeProject): AppSettings {
  if (!project) return { ...globalSettings };
  const overrides: ProjectSettingsOverrides = { ...(project.settings ?? {}) };
  if (!overrides.aiModel && project.aiModelId) {
    overrides.aiModel = project.aiModelId;
  }
  if (!overrides.separationQuality && project.separationQuality) {
    overrides.separationQuality = project.separationQuality;
  }
  return resolveProjectSettings(globalSettings, overrides);
}

function isProjectSettingsScopeActive(): boolean {
  return (
    settingsModalMode === 'project' &&
    activeProject !== null &&
    !studioView.classList.contains('hidden')
  );
}

function getModalSettings(): AppSettings {
  return isProjectSettingsScopeActive() ? getEffectiveSettings(activeProject) : { ...globalSettings };
}

function syncSettingsUI(): void {
  const modalS = getModalSettings();
  const inProjectModal = isProjectSettingsScopeActive();
  const canReturnToProject = activeProject !== null && !studioView.classList.contains('hidden');

  if (inProjectModal && activeProject) {
    settingsTitle.textContent = 'Project Settings';
    settingsSubtitle.textContent = activeProject.name;
    settingsScopeBar.classList.remove('global-scope');
    settingsScopeText.textContent = 'Applies only to this project';
    settingsSwitchScopeBtn.textContent = 'Global Defaults';
    settingsSwitchScopeBtn.classList.remove('hidden');
    settingAutoSeparateRow.classList.add('hidden');
    resetSettingsBtn.textContent = 'Use Global Defaults';
  } else {
    settingsTitle.textContent = 'Default Settings';
    settingsSubtitle.textContent = 'Applied automatically to new projects';
    settingsScopeBar.classList.add('global-scope');
    settingsScopeText.textContent = 'Global defaults for all new projects';
    settingsSwitchScopeBtn.textContent = 'Back to Project';
    settingsSwitchScopeBtn.classList.toggle('hidden', !canReturnToProject);
    settingAutoSeparateRow.classList.remove('hidden');
    resetSettingsBtn.textContent = 'Reset Defaults';
  }

  settingShowKey.checked = modalS.showKey;
  settingShowLivePitch.checked = modalS.showLivePitch;
  settingLivePitchSource.value = modalS.livePitchSource;
  settingShowFineTune.checked = modalS.showFineTune;
  settingShowSpeed.checked = modalS.showSpeed;
  settingShowLoop.checked = modalS.showLoop;
  settingAiModel.value = modalS.aiModel;
  settingSeparationQuality.value = modalS.separationQuality;
  settingAutoSeparate.checked = globalSettings.autoSeparate;
  settingFormantComp.checked = modalS.formantCompensation;
  settingAutoLevelVocals.checked = modalS.autoLevelVocals;
  settingExportFormat.value = modalS.exportFormat;

  // Apply effective settings for the active Studio project to the live workspace & audio engine
  const eff = getEffectiveSettings();
  keyDisplayRow.classList.toggle('hidden', !eff.showKey);
  livePitchRow.classList.toggle('hidden', !eff.showLivePitch);
  fineTuneRow.classList.toggle('hidden', !eff.showFineTune);
  speedCard.classList.toggle('hidden', !eff.showSpeed);
  loopRow.classList.toggle('hidden', !eff.showLoop);

  livePitchSourceLabel.textContent =
    eff.livePitchSource === 'vocals' && engine.hasSeparatedStems()
      ? 'Vocal Melody'
      : 'Full Mix';

  exportFormatBadge.textContent = formatExportBadgeLabel(eff.exportFormat);
  engine.setLivePitchSource(eff.livePitchSource);
  engine.setAutoLevelVocals(eff.autoLevelVocals);
  engine.setPitch(semitones, cents, eff.formantCompensation);
  updateAutoGainPill(engine.getVocalAutoGainDb());
}

function updateAutoGainPill(db: number): void {
  const eff = getEffectiveSettings();
  if (!eff.autoLevelVocals || !engine.hasSeparatedStems() || Math.abs(db) < 0.2) {
    vocalAutoGainPill.classList.add('hidden');
    return;
  }
  const sign = db > 0 ? '+' : '−';
  vocalAutoGainPill.textContent = `Auto ${sign}${Math.abs(db).toFixed(1)} dB`;
  vocalAutoGainPill.classList.remove('hidden');
}

function updateVocalUI(): void {
  const vocPct = Math.round(engine.getVocalLevel() * 100);
  vocalSlider.value = String(vocPct);
  vocalPercentLabel.textContent = `${vocPct}%`;

  const ready = engine.hasSeparatedStems();
  vocalSlider.disabled = !ready;
  presetNoVocals.disabled = !ready;
  presetGuide.disabled = !ready;
  presetOriginal.disabled = !ready;
  vocalNotReadyHint.classList.toggle('hidden', ready);

  presetNoVocals.classList.toggle('active-preset', ready && vocPct === 0);
  presetGuide.classList.toggle('active-preset', ready && vocPct === 15);
  presetOriginal.classList.toggle('active-preset', ready && vocPct === 100);

  const backingPct = Math.round(engine.getBackingLevel() * 100);
  backingStemLabel.textContent = ready ? 'Backing Track' : 'Track Volume';
  backingSlider.value = String(backingPct);
  backingPercentLabel.textContent = `${backingPct}%`;
  presetBackingMute.classList.toggle('active-preset', backingPct === 0);
  presetBackingHalf.classList.toggle('active-preset', backingPct === 50);
  presetBackingOriginal.classList.toggle('active-preset', backingPct === 100);

  updateAutoGainPill(engine.getVocalAutoGainDb());
}

function getSpeedPercent(): number {
  return Math.max(50, Math.min(150, speedCoarse + speedFine));
}

function setSpeedFromPercent(percent: number): void {
  const clamped = Math.max(50, Math.min(150, Math.round(percent)));
  speedCoarse = Math.max(50, Math.min(150, Math.round(clamped / 5) * 5));
  speedFine = clamped - speedCoarse;
}

function updateSpeedUI(): void {
  const totalPct = getSpeedPercent();
  const rate = totalPct / 100;
  speedValue.textContent = `${totalPct}%`;

  if (totalPct === 100) {
    speedHint.textContent = '1.00× • Original speed';
  } else {
    const dir = totalPct < 100 ? 'Slower' : 'Faster';
    speedHint.textContent = `${rate.toFixed(2)}× • ${dir}`;
  }

  speedFineSlider.value = String(speedFine);
  const fineSign = speedFine > 0 ? '+' : speedFine < 0 ? '−' : '';
  speedFineValue.textContent = `${fineSign}${Math.abs(speedFine)}%`;

  speedDownBtn.disabled = totalPct <= 50;
  speedUpBtn.disabled = totalPct >= 150;

  engine.setPlaybackRate(rate);
  updateAutoGainPill(engine.getVocalAutoGainDb());
}

function updatePitchUI(): void {
  const sign = semitones > 0 ? '+' : '';
  semitoneValue.textContent = `${sign}${semitones} st`;

  if (semitones === 0 && cents === 0) {
    semitoneHint.textContent = 'Original pitch';
  } else {
    const dir = semitones + cents / 100 > 0 ? 'Higher' : 'Lower';
    semitoneHint.textContent = cents !== 0 ? `${dir} (${cents > 0 ? '+' : ''}${cents}¢)` : dir;
  }

  centsSlider.value = String(cents);
  centsValue.textContent = `${cents > 0 ? '+' : ''}${cents}¢`;

  originalKeyValue.textContent = detectedKey ? detectedKey.label : '—';
  transposedKeyValue.textContent = detectedKey ? transposeKey(detectedKey, semitones) : '—';

  engine.setPitch(semitones, cents, getEffectiveSettings().formantCompensation);
  updateAutoGainPill(engine.getVocalAutoGainDb());
}

// ---------------- AI Separation & Background Job Manager ----------------

function isViewingActiveJobProject(): boolean {
  return (
    activeJob !== null &&
    !studioView.classList.contains('hidden') &&
    activeProject !== null &&
    activeProject.id === activeJob.projectId
  );
}

function formatJobMeta(job: ActiveSeparationJob): string {
  const parts: string[] = [];
  if (job.percent !== null) {
    parts.push(`${job.percent}%`);
  }
  const elapsedSec = Math.max(0, Math.floor((performance.now() - job.startedAtMs) / 1000));
  parts.push(formatTime(elapsedSec));
  return parts.join(' • ');
}

function setAiStatus(
  badgeText: string,
  badgeClass: 'badge-neutral' | 'badge-working' | 'badge-ready' | 'badge-error' | 'badge-warn',
  message: string,
  progress: false | { percent: number | null; detail?: string; metaText?: string } = false
): void {
  aiBadge.textContent = badgeText;
  aiBadge.className = `badge ${badgeClass}`;
  aiMessage.textContent = message;

  if (progress === false) {
    aiProgressWrap.classList.add('hidden');
    aiProgressBar.classList.remove('indeterminate', 'active-shimmer');
    aiProgressBar.style.width = '0%';
    aiProgressDetail.textContent = '';
    aiProgressMeta.textContent = '';
    aiProgressTrack.setAttribute('aria-valuenow', '0');
    return;
  }

  aiProgressWrap.classList.remove('hidden');
  aiProgressDetail.textContent = progress.detail ?? '';

  if (progress.percent === null) {
    aiProgressBar.style.width = '';
    aiProgressBar.classList.add('indeterminate');
    aiProgressBar.classList.remove('active-shimmer');
    aiProgressTrack.removeAttribute('aria-valuenow');
  } else {
    const clamped = Math.max(0, Math.min(100, Math.round(progress.percent)));
    aiProgressBar.classList.remove('indeterminate');
    aiProgressBar.classList.add('active-shimmer');
    aiProgressBar.style.width = `${clamped}%`;
    aiProgressTrack.setAttribute('aria-valuenow', String(clamped));
  }

  aiProgressMeta.textContent =
    progress.metaText ?? (progress.percent !== null ? `${Math.round(progress.percent)}%` : '');
}

// ---------------- Studio Tabs, Active Stem Switcher & Stem Manager ----------------

function setStudioTab(tab: StudioTab): void {
  activeStudioTab = tab;
  const isMixer = tab === 'mixer';
  studioTabMixer.classList.toggle('active', isMixer);
  studioTabMixer.setAttribute('aria-selected', String(isMixer));
  studioTabStems.classList.toggle('active', !isMixer);
  studioTabStems.setAttribute('aria-selected', String(!isMixer));
  studioMixerPanel.classList.toggle('hidden', !isMixer);
  stemManagerPanel.classList.toggle('hidden', isMixer);

  if (isMixer) {
    drawWaveform(lastSnapshot);
  } else {
    renderStemManager();
  }
}

function getQueuedTasksForProject(projectId: string | null | undefined): QueuedSeparationTask[] {
  if (!projectId) return [];
  return separationQueue.filter((t) => t.projectId === projectId);
}

function renderActiveStemSelector(project: ProjectRecord | null = activeProject): void {
  if (!project || studioView.classList.contains('hidden')) {
    activeStemRow.classList.add('hidden');
    return;
  }

  const versions = getProjectStemVersions(project);
  const savedModels = AI_MODEL_IDS.filter((id) => Boolean(versions[id]));
  const activeModelId = getProjectActiveStemModelId(project);
  const queuedCount = getQueuedTasksForProject(project.id).length;

  // Update tab badge ("2/7" or "2/7 • 3q")
  stemManagerCountBadge.textContent =
    queuedCount > 0 ? `${savedModels.length}/${AI_MODEL_IDS.length} • ${queuedCount}q` : `${savedModels.length}/${AI_MODEL_IDS.length}`;

  if (savedModels.length === 0) {
    activeStemRow.classList.add('hidden');
    return;
  }

  activeStemRow.classList.remove('hidden');
  activeStemSelect.innerHTML = '';

  for (const id of savedModels) {
    const meta = versions[id]!;
    const opt = document.createElement('option');
    opt.value = id;
    const qualSuffix = formatQualitySuffix(meta.separationQuality);
    opt.textContent = `${formatModelLabel(id)}${qualSuffix}`;
    activeStemSelect.appendChild(opt);
  }

  const origOpt = document.createElement('option');
  origOpt.value = '__original__';
  origOpt.textContent = 'Original Only (Unseparated)';
  activeStemSelect.appendChild(origOpt);

  activeStemSelect.value = activeModelId && versions[activeModelId] ? activeModelId : '__original__';
  activeStemSelect.disabled = isSwitchingStems;
}

async function switchActiveStemVersion(modelId: AiModelId | null): Promise<void> {
  if (!activeProject || isSwitchingStems) return;
  const currentActive = getProjectActiveStemModelId(activeProject);
  if (modelId === currentActive && ((modelId !== null && engine.hasSeparatedStems()) || (modelId === null && !engine.hasSeparatedStems()))) {
    return;
  }

  isSwitchingStems = true;
  activeStemSelect.disabled = true;
  try {
    const ctx = await engine.ensureContext(false);
    if (modelId === null) {
      const origBuf =
        engine.originalBuffer ?? (await loadProjectOriginalBuffer(activeProject.id, ctx));
      engine.setOriginalOnly(origBuf);
      waveformPeaks = buildWaveformPeaks(origBuf);
      const updated = await setProjectActiveStem(activeProject.id, null);
      if (updated) activeProject = updated;
      swapStemsBtn.classList.add('hidden');
      updateVocalUI();
      drawWaveform(lastSnapshot);
      refreshProjectAiStatusUI();
      renderActiveStemSelector();
      renderStemManager();
      void refreshLibrary();
      showToast('Listening to Original Only (unseparated).');
    } else {
      const stems = await loadProjectStemBuffers(activeProject.id, modelId);
      if (!stems) {
        showToast(`Saved stems for ${formatModelLabel(modelId)} could not be found.`);
        renderActiveStemSelector();
        renderStemManager();
        return;
      }
      const wasOriginalOnly = !engine.hasSeparatedStems();
      engine.setSeparatedStems(stems.instrumentalBuffer, stems.vocalsBuffer);
      if (wasOriginalOnly && activeProject.vocalLevel >= 0.99) {
        // Default to 0% vocals when jumping from Original Only into separated stems
        engine.setVocalLevel(0);
      }
      waveformPeaks = buildWaveformPeaks(stems.instrumentalBuffer);
      const updated = await setProjectActiveStem(activeProject.id, modelId);
      if (updated) activeProject = updated;
      swapStemsBtn.classList.remove('hidden');
      updateVocalUI();
      drawWaveform(lastSnapshot);
      syncSettingsUI();
      refreshProjectAiStatusUI();
      renderActiveStemSelector();
      renderStemManager();
      void refreshLibrary();
      showToast(`Listening to ${formatModelLabel(modelId)} stems.`);
    }
  } catch (err) {
    showToast(err instanceof Error ? err.message : 'Could not switch stem version');
    renderActiveStemSelector();
  } finally {
    isSwitchingStems = false;
    activeStemSelect.disabled = false;
  }
}

function confirmAndDeleteStemVersion(modelId: AiModelId): void {
  if (!activeProject) return;
  const proj = activeProject;
  const versions = getProjectStemVersions(proj);
  const meta = versions[modelId];
  if (!meta) return;

  const modelLabel = formatModelLabel(modelId);
  const sizeNote = meta.storageBytes > 0 ? ` (${formatBytes(meta.storageBytes)})` : '';
  const isActive = getProjectActiveStemModelId(proj) === modelId;
  const remainingCount = Object.keys(versions).length - 1;
  const switchNote = isActive
    ? remainingCount > 0
      ? ' Playback will automatically switch to your next saved stem version.'
      : ' Playback will switch back to Original Only.'
    : '';

  openConfirmModal({
    title: 'Remove Saved Stems?',
    body: `Remove the saved "${modelLabel}" stems${sizeNote} from "${proj.name}"?${switchNote} You can re-generate them anytime.`,
    confirmLabel: 'Remove Stems',
    variant: 'danger',
    onConfirm: async () => {
      const updated = await deleteProjectStemVersion(proj.id, modelId);
      if (!updated) return;
      if (activeProject?.id === updated.id) {
        activeProject = updated;
        if (isActive) {
          const nextActive = getProjectActiveStemModelId(updated);
          const ctx = await engine.ensureContext(false);
          if (nextActive) {
            const stems = await loadProjectStemBuffers(updated.id, nextActive);
            if (stems) {
              engine.setSeparatedStems(stems.instrumentalBuffer, stems.vocalsBuffer);
              waveformPeaks = buildWaveformPeaks(stems.instrumentalBuffer);
              swapStemsBtn.classList.remove('hidden');
            }
          } else {
            const origBuf =
              engine.originalBuffer ?? (await loadProjectOriginalBuffer(updated.id, ctx));
            engine.setOriginalOnly(origBuf);
            waveformPeaks = buildWaveformPeaks(origBuf);
            swapStemsBtn.classList.add('hidden');
          }
          updateVocalUI();
          drawWaveform(lastSnapshot);
        }
        syncSettingsUI();
        refreshProjectAiStatusUI();
        renderActiveStemSelector();
        renderStemManager();
      }
      await refreshLibrary();
      void refreshDeviceAndCacheInfo();
      showToast(`Removed ${modelLabel} stems.`);
    },
  });
}

function enqueueModelsForProject(
  project: ProjectRecord,
  modelIds: AiModelId[],
  quality: SeparationQuality,
  opts: { activateFirstIfNoStems?: boolean; activateOnFinish?: boolean } = {}
): number {
  const checkpoints = getProjectCheckpoints(project);
  let added = 0;

  for (const modelId of modelIds) {
    const isCurrentlyRunning =
      activeJob !== null && activeJob.projectId === project.id && activeJob.modelId === modelId;
    const alreadyQueued = separationQueue.some(
      (t) => t.projectId === project.id && t.modelId === modelId
    );
    if (isCurrentlyRunning || alreadyQueued) {
      selectedStemModelsForQueue.delete(modelId);
      continue;
    }

    const cp = checkpoints[modelId];
    const resumeFromCp = Boolean(
      cp && cp.totalChunks > 0 && (cp.separationQuality ?? 'balanced') === quality
    );

    const activateOnFinish =
      opts.activateOnFinish !== undefined
        ? opts.activateOnFinish
        : Boolean(opts.activateFirstIfNoStems && !project.hasSeparatedStems && added === 0);

    separationQueue.push({
      id: `q_${++queueTaskSeq}_${Date.now()}`,
      projectId: project.id,
      projectName: project.name,
      modelId,
      separationQuality: quality,
      resumeFromCheckpoint: resumeFromCp,
      activateOnFinish,
    });
    selectedStemModelsForQueue.delete(modelId);
    added++;
  }

  if (added > 0) {
    queuePaused = false;
    renderActiveStemSelector();
    renderStemManager();
    renderLibrary();
    void drainSeparationQueue();
  }
  return added;
}

function removeQueuedTask(taskId: string): void {
  const before = separationQueue.length;
  separationQueue = separationQueue.filter((t) => t.id !== taskId);
  if (separationQueue.length === 0) {
    queuePaused = false;
  }
  if (separationQueue.length !== before) {
    syncActiveJobUI();
    renderActiveStemSelector();
    renderStemManager();
    renderLibrary();
  }
}

function clearSeparationQueueForProject(projectId?: string): void {
  if (projectId) {
    separationQueue = separationQueue.filter((t) => t.projectId !== projectId);
  } else {
    separationQueue = [];
  }
  if (separationQueue.length === 0) {
    queuePaused = false;
  }
  syncActiveJobUI();
  renderActiveStemSelector();
  renderStemManager();
  renderLibrary();
}

function resumeSeparationQueue(): void {
  queuePaused = false;
  renderStemManager();
  void drainSeparationQueue();
}

async function drainSeparationQueue(): Promise<void> {
  if (activeJob !== null || queuePaused || separationQueue.length === 0) return;

  while (separationQueue.length > 0 && !activeJob && !queuePaused) {
    const next = separationQueue.shift()!;
    renderActiveStemSelector();
    renderStemManager();
    renderLibrary();

    try {
      const freshProj = await getProject(next.projectId);
      if (!freshProj) {
        // Project was deleted while queued
        continue;
      }
      const origFile =
        activeProject?.id === freshProj.id && currentFile
          ? currentFile
          : await loadProjectOriginalFile(freshProj.id);

      await startSeparationJob({
        project: freshProj,
        file: origFile,
        durationSeconds: freshProj.duration,
        resumeFromCheckpoint: next.resumeFromCheckpoint,
        modelIdOverride: next.modelId,
        qualityOverride: next.separationQuality,
        activateOnFinish: next.activateOnFinish,
      });
      return;
    } catch (err) {
      console.warn('Could not start queued separation task:', err);
      showToast(`Skipped queued ${formatModelLabel(next.modelId)}: ${err instanceof Error ? err.message : 'Unavailable'}`);
    }
  }
}

function syncStemManagerSelectionControls(): void {
  const proj = activeProject;
  const versions = getProjectStemVersions(proj);
  const checkpoints = getProjectCheckpoints(proj);
  const selectedCount = selectedStemModelsForQueue.size;
  let rerunCount = 0;
  for (const id of selectedStemModelsForQueue) {
    if (versions[id]) rerunCount++;
  }

  stemQueueSelectedBtn.disabled = selectedCount === 0 || !proj;
  stemQueueSelectedBtn.textContent =
    selectedCount === 0
      ? 'Queue Selected (0)'
      : rerunCount > 0
        ? `Queue Selected (${selectedCount} • ${rerunCount} re-run)`
        : `Queue Selected (${selectedCount})`;

  stemClearSelectionBtn.disabled = selectedCount === 0;

  // Header select-all checkbox reflects whether all missing (ungenerated & unqueued & not running) models are checked
  const selectableMissing = AI_MODEL_IDS.filter((id) => {
    const isRunning = activeJob !== null && proj && activeJob.projectId === proj.id && activeJob.modelId === id;
    const isQueued = proj ? separationQueue.some((t) => t.projectId === proj.id && t.modelId === id) : false;
    return !versions[id] && !isRunning && !isQueued;
  });

  if (selectableMissing.length === 0) {
    stemSelectAllCheckbox.checked = false;
    stemSelectAllCheckbox.indeterminate = selectedCount > 0;
  } else {
    const allMissingSelected = selectableMissing.every((id) => selectedStemModelsForQueue.has(id));
    const someSelected = selectedCount > 0;
    stemSelectAllCheckbox.checked = allMissingSelected;
    stemSelectAllCheckbox.indeterminate = !allMissingSelected && someSelected;
  }

  // Silence unused variable warning if checkpoints not needed here
  void checkpoints;
}

function renderStemManager(project: ProjectRecord | null = activeProject): void {
  if (!project || studioView.classList.contains('hidden')) return;

  const versions = getProjectStemVersions(project);
  const checkpoints = getProjectCheckpoints(project);
  const activeModelId = getProjectActiveStemModelId(project);
  const savedList = AI_MODEL_IDS.filter((id) => Boolean(versions[id]));
  const totalStemBytes = savedList.reduce((acc, id) => acc + (versions[id]?.storageBytes ?? 0), 0);

  const activeLabel = activeModelId
    ? `${formatModelLabel(activeModelId)}${formatQualitySuffix(versions[activeModelId]?.separationQuality)}`
    : 'Original Only';
  stemManagerSummary.textContent =
    savedList.length > 0
      ? `Listening to: ${activeLabel} • ${savedList.length} of ${AI_MODEL_IDS.length} models saved (${formatBytes(totalStemBytes)} stems)`
      : `Listening to: Original Only • No AI stems generated yet. Tick one or more models below to queue them up.`;

  // Original Only toggle button state
  const isListeningOriginal = activeModelId === null || !engine.hasSeparatedStems();
  stemListenOriginalBtn.disabled = isListeningOriginal || isSwitchingStems;
  stemListenOriginalBtn.textContent = isListeningOriginal ? 'Listening: Original' : 'Listen Original';

  // Sync queue quality picker default (only when user hasn't explicitly changed it, or on first render)
  const projQueue = getQueuedTasksForProject(project.id);
  const isRunningThisProject = activeJob !== null && activeJob.projectId === project.id;

  // Queue banner
  if (projQueue.length > 0 || (isRunningThisProject && separationQueue.length > 0)) {
    stemQueueBar.classList.remove('hidden');
    if (isRunningThisProject) {
      stemQueueBadge.className = 'badge badge-working';
      stemQueueBadge.textContent = 'Running';
      const remaining = projQueue.length;
      stemQueueText.textContent =
        remaining > 0
          ? `Separating ${formatModelLabel(activeJob!.modelId)} • ${remaining} more ${remaining === 1 ? 'model' : 'models'} queued`
          : `Separating ${formatModelLabel(activeJob!.modelId)}`;
      stemResumeQueueBtn.classList.add('hidden');
    } else if (queuePaused) {
      stemQueueBadge.className = 'badge badge-warn';
      stemQueueBadge.textContent = 'Queue Paused';
      stemQueueText.textContent = `${projQueue.length} ${projQueue.length === 1 ? 'model' : 'models'} waiting in queue`;
      stemResumeQueueBtn.classList.remove('hidden');
    } else {
      stemQueueBadge.className = 'badge badge-queued';
      stemQueueBadge.textContent = 'Queued';
      stemQueueText.textContent = `${projQueue.length} ${projQueue.length === 1 ? 'model' : 'models'} queued${activeJob ? ` (waiting for "${activeJob.projectName}")` : ''}`;
      stemResumeQueueBtn.classList.add('hidden');
    }
    stemClearQueueBtn.classList.toggle('hidden', projQueue.length === 0);
  } else {
    stemQueueBar.classList.add('hidden');
  }

  // Render all 7 models in the table
  stemManagerBody.innerHTML = '';

  for (const modelId of AI_MODEL_IDS) {
    const info = AI_MODEL_CATALOG[modelId];
    const savedMeta = versions[modelId] ?? null;
    const cp = checkpoints[modelId] ?? null;
    const hasCp = Boolean(cp && cp.totalChunks > 0);
    const isActive = activeModelId === modelId && engine.hasSeparatedStems();
    const isRunningThisModel =
      activeJob !== null && activeJob.projectId === project.id && activeJob.modelId === modelId;
    const queueIdx = separationQueue.findIndex(
      (t) => t.projectId === project.id && t.modelId === modelId
    );
    const queuedTask = queueIdx >= 0 ? separationQueue[queueIdx] : null;
    const projectQueuePos = queuedTask
      ? projQueue.findIndex((t) => t.id === queuedTask.id) + 1
      : 0;

    // Auto-clear tick if model is currently running or already queued
    if (isRunningThisModel || queuedTask) {
      selectedStemModelsForQueue.delete(modelId);
    }

    const tr = document.createElement('tr');
    tr.className = 'stem-row';
    if (isActive) tr.classList.add('is-active');
    if (isRunningThisModel) tr.classList.add('is-running');
    tr.dataset.modelId = modelId;

    // 1. Checkbox cell
    const tdCheck = document.createElement('td');
    tdCheck.className = 'stem-col-check';
    const cb = document.createElement('input');
    cb.type = 'checkbox';
    cb.checked = selectedStemModelsForQueue.has(modelId);
    cb.disabled = isRunningThisModel || Boolean(queuedTask);
    cb.setAttribute('aria-label', `Select ${info.shortLabel} for queue`);
    cb.addEventListener('change', () => {
      if (cb.checked) {
        selectedStemModelsForQueue.add(modelId);
      } else {
        selectedStemModelsForQueue.delete(modelId);
      }
      syncStemManagerSelectionControls();
    });
    tdCheck.appendChild(cb);

    // 2. Model info cell
    const tdModel = document.createElement('td');
    tdModel.className = 'stem-col-model';
    const modelTop = document.createElement('div');
    modelTop.className = 'stem-model-title-row';

    const nameSpan = document.createElement('span');
    nameSpan.className = 'stem-model-name';
    nameSpan.textContent = info.shortLabel;

    const tierBadge = document.createElement('span');
    tierBadge.className = `stem-tier-pill tier-${info.tier}`;
    tierBadge.textContent =
      info.tier === 'fast' ? 'Fast' : info.tier === 'studio' ? 'Studio' : 'HQ';

    const sizeSpan = document.createElement('span');
    sizeSpan.className = 'stem-model-size';
    sizeSpan.textContent = `~${info.sizeMb} MB`;

    modelTop.append(nameSpan, tierBadge, sizeSpan);

    const descEl = document.createElement('div');
    descEl.className = 'stem-model-desc';
    descEl.textContent = info.summary;

    tdModel.append(modelTop, descEl);

    // 3. Status cell
    const tdStatus = document.createElement('td');
    tdStatus.className = 'stem-col-status';

    const statusBadge = document.createElement('span');
    const statusSub = document.createElement('div');
    statusSub.className = 'stem-status-sub';

    if (isRunningThisModel && activeJob) {
      const pct = activeJob.percent;
      statusBadge.className = 'badge badge-working';
      statusBadge.dataset.stemRowProgressBadge = modelId;
      statusBadge.textContent =
        activeJob.pendingAction === 'pause'
          ? 'Pausing…'
          : activeJob.pendingAction === 'cancel' || activeJob.pendingAction === 'restart'
            ? 'Stopping…'
            : pct !== null
              ? `Separating ${pct}%`
              : 'Separating…';
      statusSub.dataset.stemRowProgressDetail = modelId;
      statusSub.textContent = activeJob.detail || activeJob.message;

      const miniTrack = document.createElement('div');
      miniTrack.className = 'stem-mini-track';
      const miniBar = document.createElement('div');
      miniBar.className = 'stem-mini-bar';
      miniBar.dataset.stemRowProgressBar = modelId;
      if (pct !== null) {
        miniBar.style.width = `${Math.max(0, Math.min(100, Math.round(pct)))}%`;
      } else {
        miniBar.classList.add('indeterminate');
      }
      miniTrack.appendChild(miniBar);
      tdStatus.append(statusBadge, miniTrack, statusSub);
    } else if (queuedTask) {
      statusBadge.className = 'badge badge-queued';
      statusBadge.textContent = `Queued #${projectQueuePos}`;
      statusSub.textContent = `${formatQualityLabel(queuedTask.separationQuality)}${savedMeta ? ' • replaces saved' : ''}`;
      tdStatus.append(statusBadge, statusSub);
    } else if (hasCp && cp) {
      const pct = Math.min(99, Math.round((cp.completedChunks / cp.totalChunks) * 100));
      statusBadge.className = 'badge badge-warn';
      statusBadge.textContent = `Paused ${pct}%`;
      statusSub.textContent = `${cp.completedChunks}/${cp.totalChunks} chunks (${formatQualityLabel(cp.separationQuality)})${savedMeta ? ' • older stems saved' : ''}`;
      tdStatus.append(statusBadge, statusSub);
    } else if (isActive && savedMeta) {
      statusBadge.className = 'badge badge-ready';
      statusBadge.textContent = 'Listening';
      const parts = [formatQualityLabel(savedMeta.separationQuality)];
      if (savedMeta.storageBytes > 0) parts.push(formatBytes(savedMeta.storageBytes));
      statusSub.textContent = parts.join(' • ');
      tdStatus.append(statusBadge, statusSub);
    } else if (savedMeta) {
      statusBadge.className = 'badge badge-saved';
      statusBadge.textContent = 'Saved';
      const parts = [formatQualityLabel(savedMeta.separationQuality)];
      if (savedMeta.storageBytes > 0) parts.push(formatBytes(savedMeta.storageBytes));
      statusSub.textContent = parts.join(' • ');
      tdStatus.append(statusBadge, statusSub);
    } else {
      statusBadge.className = 'badge badge-neutral';
      statusBadge.textContent = 'Not generated';
      statusSub.textContent = 'Tick to queue';
      tdStatus.append(statusBadge, statusSub);
    }

    // 4. Actions cell
    const tdActions = document.createElement('td');
    tdActions.className = 'stem-col-actions';
    const actionsWrap = document.createElement('div');
    actionsWrap.className = 'stem-row-actions';

    if (isRunningThisModel && activeJob) {
      const pauseBtn = document.createElement('button');
      pauseBtn.type = 'button';
      pauseBtn.className = 'btn btn-secondary btn-xs';
      pauseBtn.textContent = activeJob.pendingAction === 'pause' ? 'Pausing…' : 'Pause';
      pauseBtn.disabled = Boolean(activeJob.pendingAction);
      pauseBtn.addEventListener('click', () => pauseActiveJob());

      const stopBtn = document.createElement('button');
      stopBtn.type = 'button';
      stopBtn.className = 'btn btn-ghost btn-xs';
      stopBtn.textContent =
        activeJob.pendingAction === 'cancel' || activeJob.pendingAction === 'restart'
          ? 'Stopping…'
          : 'Stop';
      stopBtn.disabled = Boolean(activeJob.pendingAction);
      stopBtn.addEventListener('click', () => requestStopActiveJob());

      actionsWrap.append(pauseBtn, stopBtn);
    } else if (queuedTask) {
      const dequeueBtn = document.createElement('button');
      dequeueBtn.type = 'button';
      dequeueBtn.className = 'btn btn-ghost btn-xs';
      dequeueBtn.textContent = 'Dequeue';
      dequeueBtn.addEventListener('click', () => removeQueuedTask(queuedTask.id));
      actionsWrap.appendChild(dequeueBtn);
    } else {
      if (hasCp && cp) {
        const resumeBtn = document.createElement('button');
        resumeBtn.type = 'button';
        resumeBtn.className = 'btn btn-secondary btn-xs';
        resumeBtn.textContent = 'Resume';
        resumeBtn.addEventListener('click', () => {
          enqueueModelsForProject(project, [modelId], cp.separationQuality ?? 'balanced', {
            activateOnFinish: !engine.hasSeparatedStems(),
          });
        });

        const discardCpBtn = document.createElement('button');
        discardCpBtn.type = 'button';
        discardCpBtn.className = 'btn btn-ghost btn-xs';
        discardCpBtn.textContent = 'Discard';
        discardCpBtn.title = 'Discard paused checkpoint';
        discardCpBtn.addEventListener('click', async () => {
          await clearSeparationCheckpoint(project.id, modelId);
          const refreshed = await getProject(project.id);
          if (refreshed && activeProject?.id === refreshed.id) {
            activeProject = refreshed;
            refreshProjectAiStatusUI();
            renderActiveStemSelector();
            renderStemManager();
          }
          await refreshLibrary();
          showToast(`Discarded paused ${info.shortLabel} progress.`);
        });

        actionsWrap.append(resumeBtn, discardCpBtn);
      }

      if (savedMeta) {
        if (!isActive) {
          const listenBtn = document.createElement('button');
          listenBtn.type = 'button';
          listenBtn.className = 'btn btn-primary btn-xs';
          listenBtn.textContent = 'Listen';
          listenBtn.disabled = isSwitchingStems;
          listenBtn.addEventListener('click', () => void switchActiveStemVersion(modelId));
          actionsWrap.appendChild(listenBtn);
        }

        const removeBtn = document.createElement('button');
        removeBtn.type = 'button';
        removeBtn.className = 'btn btn-ghost btn-xs danger-text';
        removeBtn.textContent = 'Remove';
        removeBtn.title = `Delete saved ${info.shortLabel} stems`;
        removeBtn.addEventListener('click', () => confirmAndDeleteStemVersion(modelId));
        actionsWrap.appendChild(removeBtn);
      } else if (!hasCp) {
        const runNowBtn = document.createElement('button');
        runNowBtn.type = 'button';
        runNowBtn.className = 'btn btn-secondary btn-xs';
        runNowBtn.textContent = activeJob ? 'Queue' : 'Generate';
        runNowBtn.addEventListener('click', () => {
          const qual = stemQueueQuality.value as SeparationQuality;
          enqueueModelsForProject(project, [modelId], qual, {
            activateOnFinish: !engine.hasSeparatedStems(),
          });
        });
        actionsWrap.appendChild(runNowBtn);
      }
    }

    tdActions.appendChild(actionsWrap);
    tr.append(tdCheck, tdModel, tdStatus, tdActions);
    stemManagerBody.appendChild(tr);
  }

  syncStemManagerSelectionControls();
}

function updateStemManagerLiveProgress(): void {
  if (!activeJob || !activeProject || activeJob.projectId !== activeProject.id) return;
  if (activeStudioTab !== 'stems' || studioView.classList.contains('hidden')) return;

  const badge = stemManagerBody.querySelector<HTMLElement>(
    `[data-stem-row-progress-badge="${activeJob.modelId}"]`
  );
  const detail = stemManagerBody.querySelector<HTMLElement>(
    `[data-stem-row-progress-detail="${activeJob.modelId}"]`
  );
  const bar = stemManagerBody.querySelector<HTMLElement>(
    `[data-stem-row-progress-bar="${activeJob.modelId}"]`
  );

  if (!badge) {
    renderStemManager();
    return;
  }

  const pct = activeJob.percent;
  badge.textContent =
    activeJob.pendingAction === 'pause'
      ? 'Pausing…'
      : activeJob.pendingAction === 'cancel' || activeJob.pendingAction === 'restart'
        ? 'Stopping…'
        : pct !== null
          ? `Separating ${pct}%`
          : 'Separating…';
  if (detail) {
    detail.textContent = activeJob.detail || activeJob.message;
  }
  if (bar) {
    if (pct !== null) {
      bar.classList.remove('indeterminate');
      bar.style.width = `${Math.max(0, Math.min(100, Math.round(pct)))}%`;
    } else {
      bar.style.width = '';
      bar.classList.add('indeterminate');
    }
  }
}

function refreshProjectAiStatusUI(project: ProjectRecord | null = activeProject): void {
  if (studioView.classList.contains('hidden')) return;
  renderActiveStemSelector(project);

  if (activeJob && project && activeJob.projectId === project.id) {
    syncActiveJobUI();
    return;
  }

  pauseAiBtn.classList.add('hidden');
  stopAiBtn.classList.add('hidden');
  runAiBtn.classList.remove('hidden');
  runAiBtn.disabled = false;
  restartAiBtn.disabled = false;

  const cp = project?.separationCheckpoint;
  const activeModelId = getProjectActiveStemModelId(project);
  const versions = getProjectStemVersions(project);
  const savedCount = Object.keys(versions).length;
  const activeMeta = activeModelId ? versions[activeModelId] ?? null : null;

  if (cp && cp.totalChunks > 0) {
    const pct = Math.min(99, Math.round((cp.completedChunks / cp.totalChunks) * 100));
    const qualNote = formatQualitySuffix(cp.separationQuality);
    setAiStatus(
      `Paused ${pct}%`,
      'badge-warn',
      cp.completedChunks > 0
        ? `${cp.completedChunks} of ${cp.totalChunks} chunks saved — ready to resume`
        : `Paused before chunk 1 (${cp.totalChunks} chunks total) — ready to resume`,
      {
        percent: pct,
        detail: `Saved checkpoint (${formatModelLabel(cp.modelId)}${qualNote})`,
        metaText: `${pct}%`,
      }
    );
    aiProgressBar.classList.remove('active-shimmer');
    runAiBtn.textContent = `Resume AI (${pct}%)`;
    restartAiBtn.classList.remove('hidden');
  } else if (engine.hasSeparatedStems() && activeModelId) {
    const eff = getEffectiveSettings(project);
    const qualSuffix = formatQualitySuffix(activeMeta?.separationQuality ?? project?.separationQuality ?? eff.separationQuality);
    const multiNote = savedCount > 1 ? ` • ${savedCount} versions saved` : '';
    setAiStatus(
      'AI Ready',
      'badge-ready',
      `Active: ${formatModelLabel(activeModelId)}${qualSuffix}${multiNote}`,
      false
    );
    runAiBtn.textContent = 'Re-run AI';
    restartAiBtn.classList.add('hidden');
  } else if (savedCount > 0) {
    setAiStatus(
      'Original Only',
      'badge-neutral',
      `Auditioning unseparated original (${savedCount} saved ${savedCount === 1 ? 'version' : 'versions'} available above)`,
      false
    );
    runAiBtn.textContent = 'Strip Vocals (AI)';
    restartAiBtn.classList.add('hidden');
  } else {
    setAiStatus(
      'Original Only',
      'badge-neutral',
      activeJob
        ? 'Another song is separating — tap "Strip Vocals (AI)" or open Stem Manager to queue'
        : 'Tap "Strip Vocals (AI)" or open Stem Manager to queue models',
      false
    );
    runAiBtn.textContent = 'Strip Vocals (AI)';
    restartAiBtn.classList.add('hidden');
  }

  if (activeStudioTab === 'stems') {
    renderStemManager(project);
  }
}

function syncActiveJobUI(): void {
  if (!activeJob) {
    bgJobBanner.classList.add('hidden');
    if (!studioView.classList.contains('hidden')) {
      pauseAiBtn.classList.add('hidden');
      stopAiBtn.classList.add('hidden');
      runAiBtn.classList.remove('hidden');
      runAiBtn.disabled = false;
      restartAiBtn.disabled = false;
      saveTrackBtn.disabled = isExporting;
    }
    syncPausedJobBanner();
    return;
  }

  const job = activeJob;
  const metaText = formatJobMeta(job);
  const isPausing = job.pendingAction === 'pause';
  const isStopping = job.pendingAction === 'cancel' || job.pendingAction === 'restart';
  const queueMoreCount = separationQueue.length;
  const queueSuffix = queueMoreCount > 0 ? ` • +${queueMoreCount} queued` : '';
  const badgeLabel = isPausing
    ? 'Pausing…'
    : isStopping
      ? 'Stopping…'
      : job.percent !== null
        ? `Working ${job.percent}%`
        : 'Working…';
  const activeDetail = isPausing
    ? 'Pausing after current chunk finishes (progress will be saved)…'
    : job.pendingAction === 'restart'
      ? 'Stopping current run to restart with new settings…'
      : isStopping
        ? 'Stopping separation…'
        : job.detail;
  const viewingJob = isViewingActiveJobProject();

  // Show background banner whenever user is on Home Screen or viewing another project
  bgJobBanner.classList.toggle('hidden', viewingJob);
  if (!viewingJob) {
    bgJobBadge.textContent = isPausing
      ? 'Pausing…'
      : isStopping
        ? 'Stopping…'
        : job.percent !== null
          ? `Separating ${job.percent}%`
          : 'Separating…';
    bgJobTitle.textContent = `${job.projectName} (${formatModelLabel(job.modelId)})${queueSuffix}`;
    bgJobDetail.textContent = activeDetail || job.message;
    bgJobMeta.textContent = metaText;
    bgJobPauseBtn.textContent = isPausing ? 'Pausing…' : 'Pause';
    bgJobPauseBtn.disabled = isPausing || isStopping;
    bgJobStopBtn.textContent = isStopping ? 'Stopping…' : 'Stop';
    bgJobStopBtn.disabled = isPausing || isStopping;
    if (job.percent === null) {
      bgJobProgressBar.style.width = '';
      bgJobProgressBar.classList.add('indeterminate');
      bgJobProgressBar.classList.remove('active-shimmer');
    } else {
      const clamped = Math.max(0, Math.min(100, Math.round(job.percent)));
      bgJobProgressBar.classList.remove('indeterminate');
      bgJobProgressBar.classList.add('active-shimmer');
      bgJobProgressBar.style.width = `${clamped}%`;
    }
  }

  // Update matching project card badge live if Home Screen is visible
  if (job.projectId && !homeView.classList.contains('hidden')) {
    const cardBadge = projectsList.querySelector<HTMLElement>(
      `[data-active-job-badge="${job.projectId}"]`
    );
    if (cardBadge) {
      const projQ = getQueuedTasksForProject(job.projectId).length;
      const base = isPausing
        ? 'Pausing…'
        : isStopping
          ? 'Stopping…'
          : job.percent !== null
            ? `Separating ${job.percent}%`
            : 'Separating…';
      cardBadge.textContent = projQ > 0 ? `${base} (+${projQ})` : base;
    }
  }

  // Sync Studio UI if viewing the actively separating project
  if (viewingJob) {
    const msgWithQueue = queueMoreCount > 0 ? `${job.message}${queueSuffix}` : job.message;
    setAiStatus(badgeLabel, 'badge-working', msgWithQueue, {
      percent: job.percent,
      detail: activeDetail,
      metaText,
    });
    runAiBtn.classList.add('hidden');
    restartAiBtn.classList.add('hidden');
    pauseAiBtn.classList.remove('hidden');
    stopAiBtn.classList.remove('hidden');
    pauseAiBtn.textContent = isPausing ? 'Pausing…' : 'Pause';
    pauseAiBtn.disabled = isPausing || isStopping;
    stopAiBtn.textContent = isStopping ? 'Stopping…' : 'Stop';
    stopAiBtn.disabled = isPausing || isStopping;
    saveTrackBtn.disabled = true;
    updateStemManagerLiveProgress();
  } else if (!studioView.classList.contains('hidden')) {
    // User is viewing another project while job runs in background
    pauseAiBtn.classList.add('hidden');
    stopAiBtn.classList.add('hidden');
    runAiBtn.classList.remove('hidden');
    runAiBtn.disabled = false;
    restartAiBtn.disabled = false;
    saveTrackBtn.disabled = isExporting;
  }

  syncPausedJobBanner();
}

function pauseActiveJob(): void {
  if (!activeJob || activeJob.pendingAction) return;
  activeJob.pendingAction = 'pause';
  if (separationQueue.length > 0) {
    queuePaused = true;
  }
  if (activeJob.projectId) {
    userPausedProjectIds.add(activeJob.projectId);
  }
  activeJob.abortController.abort('pause');
  syncActiveJobUI();
  renderStemManager();
  showToast('Pausing after current chunk — progress will be saved.');
}

function requestStopActiveJob(): void {
  if (!activeJob || activeJob.pendingAction) return;
  const job = activeJob;
  const projRecord = allProjects.find((p) => p.id === job.projectId) ?? (activeProject?.id === job.projectId ? activeProject : null);
  const keepStemsNote = projRecord?.hasSeparatedStems
    ? ' Your previously saved stems will remain intact.'
    : '';
  const queueNote =
    separationQueue.length > 0
      ? ` Any remaining queued models (${separationQueue.length}) will be paused until you resume or clear the queue.`
      : '';
  openConfirmModal({
    title: 'Stop AI Separation?',
    body: `This will stop ${formatModelLabel(job.modelId)} separation for "${job.projectName}" and discard its partial progress.${keepStemsNote}${queueNote}`,
    confirmLabel: 'Stop & Discard',
    variant: 'danger',
    onConfirm: () => {
      if (activeJob === job && !job.pendingAction) {
        if (separationQueue.length > 0) {
          queuePaused = true;
        }
        job.pendingAction = 'cancel';
        job.abortController.abort('cancel');
        syncActiveJobUI();
        renderStemManager();
      }
    },
  });
}

function hasResumableCheckpoint(project: ProjectRecord | null | undefined): boolean {
  return Boolean(project?.separationCheckpoint && project.separationCheckpoint.totalChunks > 0);
}

function findFirstPausedProject(): ProjectRecord | null {
  for (const p of allProjects) {
    if (activeJob && activeJob.projectId === p.id) continue;
    if (hasResumableCheckpoint(p)) return p;
  }
  return null;
}

let currentPausedBannerProject: ProjectRecord | null = null;

function syncPausedJobBanner(): void {
  if (activeJob) {
    pausedJobBanner.classList.add('hidden');
    currentPausedBannerProject = null;
    return;
  }

  const paused = findFirstPausedProject();
  const viewingThatProject =
    paused !== null &&
    !studioView.classList.contains('hidden') &&
    activeProject?.id === paused.id;

  if (!paused || viewingThatProject || !paused.separationCheckpoint) {
    pausedJobBanner.classList.add('hidden');
    currentPausedBannerProject = null;
    return;
  }

  currentPausedBannerProject = paused;
  const cp = paused.separationCheckpoint;
  const pct = Math.min(99, Math.round((cp.completedChunks / cp.totalChunks) * 100));
  pausedJobBadge.textContent = `Paused ${pct}%`;
  pausedJobTitle.textContent = paused.name;
  pausedJobDetail.textContent =
    cp.completedChunks > 0
      ? `${cp.completedChunks} of ${cp.totalChunks} chunks saved — ready to pick up where you left off`
      : `Paused before chunk 1 finished (${cp.totalChunks} chunks total) — ready to resume`;
  pausedJobBanner.classList.remove('hidden');
}

function startJobElapsedTimer(): void {
  stopJobElapsedTimer();
  jobElapsedTimer = window.setInterval(() => {
    syncActiveJobUI();
  }, 1000);
}

function stopJobElapsedTimer(): void {
  if (jobElapsedTimer !== null) {
    window.clearInterval(jobElapsedTimer);
    jobElapsedTimer = null;
  }
}

async function refreshDeviceAndCacheInfo(): Promise<void> {
  hardwareStatus.textContent = getHardwareCapabilitySummary();

  try {
    const stats = await getLibraryStorageStats();
    const quotaNote =
      stats.quotaBytes && stats.usageBytes !== null
        ? ` (${formatBytes(stats.usageBytes)} / ${formatBytes(stats.quotaBytes)} browser storage)`
        : '';
    libraryStorageStatus.textContent = `Saved projects: ${stats.projectCount} (${stats.separatedCount} with AI stems), ${stats.folderCount} ${stats.folderCount === 1 ? 'folder' : 'folders'} • ${formatBytes(stats.totalBytes)}${quotaNote}`;
  } catch {
    libraryStorageStatus.textContent = 'Project storage info unavailable.';
  }

  try {
    const info = await inspectModelCache();
    if (info.count === 0) {
      cacheStatus.textContent = 'No AI models cached yet (downloads automatically on first separation).';
    } else {
      cacheStatus.textContent = `Cached AI models (${info.count}): ${info.entries.join(', ')}`;
    }
  } catch {
    cacheStatus.textContent = 'Cache info unavailable in this browser context.';
  }
}

async function startSeparationJob(params: {
  project: ProjectRecord | null;
  file: File;
  durationSeconds: number;
  resumeFromCheckpoint: boolean;
  modelIdOverride?: AiModelId;
  qualityOverride?: SeparationQuality;
  activateOnFinish?: boolean;
}): Promise<void> {
  if (activeJob) {
    showToast(`"${activeJob.projectName}" is currently separating—pause or stop it first.`);
    return;
  }

  const {
    project: projectForRun,
    file: fileForRun,
    durationSeconds: durationForRun,
    resumeFromCheckpoint: resume,
    modelIdOverride,
    qualityOverride,
    activateOnFinish = true,
  } = params;
  if (projectForRun?.id) {
    userPausedProjectIds.delete(projectForRun.id);
  }

  const effSettings = getEffectiveSettings(projectForRun);
  const checkpoints = getProjectCheckpoints(projectForRun);
  const matchingCp = modelIdOverride
    ? checkpoints[modelIdOverride] ?? null
    : projectForRun?.separationCheckpoint ?? null;
  const useCheckpointParams = Boolean(
    resume &&
      matchingCp &&
      matchingCp.totalChunks > 0 &&
      (!qualityOverride || (matchingCp.separationQuality ?? 'balanced') === qualityOverride)
  );
  const modelToUse: AiModelId =
    modelIdOverride ?? (useCheckpointParams ? matchingCp!.modelId : effSettings.aiModel);
  const qualityToUse: SeparationQuality =
    qualityOverride ??
    (useCheckpointParams && matchingCp!.separationQuality
      ? matchingCp!.separationQuality
      : effSettings.separationQuality);

  const initialPct =
    useCheckpointParams && matchingCp!.completedChunks > 0
      ? Math.min(95, Math.round(8 + (matchingCp!.completedChunks / matchingCp!.totalChunks) * 88))
      : 0;

  let resolveDone!: () => void;
  const donePromise = new Promise<void>((res) => {
    resolveDone = res;
  });

  const abortController = new AbortController();
  const job: ActiveSeparationJob = {
    projectId: projectForRun?.id ?? null,
    projectName: projectForRun?.name ?? fileForRun.name,
    modelId: modelToUse,
    separationQuality: qualityToUse,
    activateOnFinish,
    startedAtMs: performance.now(),
    percent: initialPct,
    message: useCheckpointParams
      ? `Resuming ${formatModelLabel(modelToUse)}…`
      : `Preparing ${formatModelLabel(modelToUse)}…`,
    detail: useCheckpointParams
      ? `Resuming from ${matchingCp!.completedChunks}/${matchingCp!.totalChunks} saved chunks`
      : '',
    abortController,
    pendingAction: null,
    donePromise,
  };
  activeJob = job;
  startJobElapsedTimer();
  syncActiveJobUI();
  renderActiveStemSelector();
  renderStemManager();
  renderLibrary();

  let shouldAdvanceQueue = false;

  try {
    const ctx = await engine.ensureContext(false);
    const result = await separateAudioLocally({
      file: fileForRun,
      modelId: modelToUse,
      separationQuality: qualityToUse,
      audioCtx: ctx,
      projectId: job.projectId,
      resumeFromCheckpoint: resume,
      durationSeconds: durationForRun,
      signal: abortController.signal,
      onProgress: (prog) => {
        job.percent = prog.percent;
        job.message = prog.message;
        job.detail = prog.detail ?? '';
        job.completedChunks = prog.completedChunks;
        job.totalChunks = prog.totalChunks;
        syncActiveJobUI();
      },
    });

    const totalSec = Math.round((performance.now() - job.startedAtMs) / 1000);
    stopJobElapsedTimer();

    const stillViewingThisProject = isViewingActiveJobProject();
    const hadSeparatedBefore = Boolean(projectForRun?.hasSeparatedStems);
    const shouldActivate = job.activateOnFinish || !hadSeparatedBefore;

    let savedOk = false;
    let updatedProject: ProjectRecord | null = null;
    if (job.projectId) {
      if (stillViewingThisProject) {
        setSaveState('Saving stems…', true);
      }
      try {
        updatedProject = await saveProjectStems({
          projectId: job.projectId,
          instrumental: result.instrumental,
          vocals: result.vocals,
          aiModelId: result.modelId,
          separationQuality: result.separationQuality,
          vocalLevel: shouldActivate && !hadSeparatedBefore ? 0 : undefined,
          stemsSwapped: false,
          activate: shouldActivate,
        });
        await clearSeparationCheckpoint(job.projectId, result.modelId);
        if (updatedProject) {
          savedOk = true;
        }
      } catch (saveErr) {
        console.warn('Failed to persist stems:', saveErr);
        if (stillViewingThisProject) {
          setSaveState('Not saved (storage full)', true);
        }
      }
    }

    activeJob = null;
    shouldAdvanceQueue = true;
    syncActiveJobUI();

    const modelLabel = formatModelLabel(result.modelId);
    const qualNote = formatQualitySuffix(result.separationQuality);

    if (stillViewingThisProject) {
      if (updatedProject) {
        activeProject = updatedProject;
        setSaveState('Saved locally', false);
      }
      if (shouldActivate || !engine.hasSeparatedStems()) {
        const wasOriginalOnly = !engine.hasSeparatedStems();
        engine.setSeparatedStems(result.instrumental, result.vocals);
        if (wasOriginalOnly) {
          // Default straight to 0% vocals after first separation so backing track plays immediately
          engine.setVocalLevel(0);
        }
        waveformPeaks = buildWaveformPeaks(result.instrumental);
        drawWaveform(lastSnapshot);
        updateVocalUI();
        syncSettingsUI();
        setAiStatus(
          'AI Ready',
          'badge-ready',
          `Separated with ${modelLabel}${qualNote} in ${formatTime(totalSec)}${savedOk ? ' • Saved to device' : ''}`,
          false
        );
        runAiBtn.textContent = 'Re-run AI';
        restartAiBtn.classList.add('hidden');
        swapStemsBtn.classList.remove('hidden');
      } else {
        refreshProjectAiStatusUI();
      }
      renderActiveStemSelector();
      renderStemManager();
      showToast(
        savedOk
          ? shouldActivate
            ? `${modelLabel} stems ready & saved!`
            : `${modelLabel} stems saved — switch anytime in Stem Manager!`
          : 'Vocals separated! (Could not save stems — check device storage)'
      );
    } else {
      showToast(`Finished ${modelLabel} stems for "${job.projectName}"!`);
    }

    void refreshLibrary();
    void refreshDeviceAndCacheInfo();
  } catch (err) {
    stopJobElapsedTimer();
    const stillViewing = isViewingActiveJobProject();
    activeJob = null;

    if (err instanceof SeparationAbortedError) {
      if (err.reason === 'pause') {
        if (job.projectId) {
          userPausedProjectIds.add(job.projectId);
          const refreshed = await getProject(job.projectId);
          if (refreshed && activeProject?.id === refreshed.id) {
            activeProject = refreshed;
          }
        }
        syncActiveJobUI();
        if (stillViewing) {
          refreshProjectAiStatusUI();
          renderStemManager();
        }
        await refreshLibrary();
        showToast(`Paused ${formatModelLabel(job.modelId)} — saved progress can be resumed anytime.`);
      } else {
        // 'cancel' or 'restart': discard partial checkpoint for this model only (existing saved stems stay intact!)
        if (job.projectId) {
          userPausedProjectIds.delete(job.projectId);
          try {
            await clearSeparationCheckpoint(job.projectId, job.modelId);
          } catch {
            // Ignore cleanup errors
          }
          const refreshed = await getProject(job.projectId);
          if (refreshed && activeProject?.id === refreshed.id) {
            activeProject = refreshed;
          }
        }
        syncActiveJobUI();
        if (stillViewing) {
          refreshProjectAiStatusUI();
          renderStemManager();
        }
        await refreshLibrary();
        if (err.reason === 'cancel') {
          showToast(`Stopped ${formatModelLabel(job.modelId)} separation for "${job.projectName}".`);
        }
      }
    } else {
      if (separationQueue.length > 0) {
        queuePaused = true;
      }
      syncActiveJobUI();
      const msg = err instanceof Error ? err.message : 'Separation failed';
      if (stillViewing) {
        setAiStatus('AI Error', 'badge-error', msg, false);
        renderStemManager();
      }
      showToast(`AI separation failed for "${job.projectName}": ${msg}`);
      void refreshLibrary();
    }
  } finally {
    stopJobElapsedTimer();
    if (activeJob === job) {
      activeJob = null;
    }
    syncActiveJobUI();
    renderActiveStemSelector();
    if (activeStudioTab === 'stems') {
      renderStemManager();
    }
    resolveDone();
    if (shouldAdvanceQueue && !queuePaused && separationQueue.length > 0) {
      window.setTimeout(() => {
        void drainSeparationQueue();
      }, 60);
    }
  }
}

async function runAiSeparation(opts: {
  resumeFromCheckpoint?: boolean;
  modelIdOverride?: AiModelId;
  qualityOverride?: SeparationQuality;
  activateOnFinish?: boolean;
} = {}): Promise<void> {
  if (!currentFile) return;
  await startSeparationJob({
    project: activeProject,
    file: currentFile,
    durationSeconds: engine.getDuration(),
    resumeFromCheckpoint: opts.resumeFromCheckpoint ?? true,
    modelIdOverride: opts.modelIdOverride,
    qualityOverride: opts.qualityOverride,
    activateOnFinish: opts.activateOnFinish ?? true,
  });
}

async function resumeProjectInBackground(project: ProjectRecord): Promise<void> {
  if (activeJob) {
    showToast(`"${activeJob.projectName}" is currently separating—pause or stop it first.`);
    return;
  }
  try {
    const fresh = (await getProject(project.id)) ?? project;
    if (!hasResumableCheckpoint(fresh)) return;
    const origFile = await loadProjectOriginalFile(fresh.id);
    showToast(`Resuming AI vocal separation for "${fresh.name}"…`);
    void startSeparationJob({
      project: fresh,
      file: origFile,
      durationSeconds: fresh.duration,
      resumeFromCheckpoint: true,
    });
  } catch (err) {
    showToast(err instanceof Error ? err.message : 'Could not resume separation');
  }
}

// ---------------- Creating & Opening Projects ----------------

async function handleFileSelected(file: File): Promise<void> {
  if (!file) return;

  await flushProjectMetaSave();
  activeProject = null;
  currentFile = file;
  selectedStemModelsForQueue.clear();
  detectedKey = null;
  semitones = 0;
  cents = 0;
  speedCoarse = 100;
  speedFine = 0;
  engine.setBackingLevel(1.0);
  engine.setVocalLevel(1.0);
  engine.setPlaybackRate(1.0);

  showStudioView();
  setStudioTab('mixer');
  stemQueueQuality.value = globalSettings.separationQuality;
  renderActiveStemSelector(null);
  trackNameEl.textContent = file.name.replace(/\.[^/.]+$/, '') || file.name;
  trackSubEl.textContent = 'Decoding audio…';
  currentProjectFolderBtn.textContent = `📁 ${getFolderName(currentFolderId)}`;
  setSaveState('Saving…', true);
  originalKeyValue.textContent = 'Detecting…';
  transposedKeyValue.textContent = '—';
  swapStemsBtn.classList.add('hidden');
  restartAiBtn.classList.add('hidden');
  runAiBtn.textContent = 'Strip Vocals (AI)';
  exportProgressText.classList.add('hidden');

  try {
    const decoded = await engine.loadFile(file);
    waveformPeaks = buildWaveformPeaks(decoded);
    const durMin = decoded.duration / 60;
    const isMobile = /Mobi|Android|iPhone|iPad/i.test(navigator.userAgent);
    memoryWarning.classList.toggle('hidden', !(isMobile && durMin > 7));

    trackSubEl.textContent = `${formatTime(decoded.duration)} • ${(decoded.sampleRate / 1000).toFixed(1)} kHz • ${decoded.numberOfChannels}ch`;
    durationLabel.textContent = formatTime(decoded.duration);

    detectedKey = detectMusicalKey(decoded);
    updatePitchUI();
    updateSpeedUI();
    updateVocalUI();
    drawWaveform(lastSnapshot);

    try {
      const created = await createProjectFromFile({
        file,
        folderId: currentFolderId,
        duration: decoded.duration,
        sampleRate: decoded.sampleRate,
        numberOfChannels: decoded.numberOfChannels,
        detectedKey,
        initialSettings: {
          aiModel: globalSettings.aiModel,
          separationQuality: globalSettings.separationQuality,
        },
      });
      activeProject = created;
      trackNameEl.textContent = created.name;
      updateCurrentProjectFolderPill();
      setSaveState('Saved locally', false);
      syncSettingsUI();
      renderActiveStemSelector(created);
      void refreshLibrary();
    } catch (saveErr) {
      console.warn('Could not save project to IndexedDB:', saveErr);
      setSaveState('Unsaved (storage full)', true);
      showToast('Loaded song, but could not save to device storage.');
    }

    if (globalSettings.autoSeparate && !activeJob) {
      void runAiSeparation({ resumeFromCheckpoint: false });
    } else {
      refreshProjectAiStatusUI();
    }
  } catch (err) {
    const msg = err instanceof Error ? err.message : 'Could not decode audio file';
    trackSubEl.textContent = msg;
    setSaveState('Error', true);
    showToast(`Could not load track: ${msg}`);
  }
}

async function openSavedProject(project: ProjectRecord): Promise<void> {
  await flushProjectMetaSave();
  // Re-fetch latest metadata from IndexedDB (e.g. updated checkpoint progress)
  const fresh = (await getProject(project.id)) ?? project;
  activeProject = fresh;
  currentFile = null;
  selectedStemModelsForQueue.clear();
  detectedKey = fresh.detectedKey;
  semitones = fresh.semitones;
  cents = fresh.cents;
  setSpeedFromPercent(fresh.speedPercent ?? 100);

  showStudioView();
  setStudioTab('mixer');
  stemQueueQuality.value = getEffectiveSettings(fresh).separationQuality;
  renderActiveStemSelector(fresh);
  trackNameEl.textContent = fresh.name;
  trackSubEl.textContent = 'Loading saved audio…';
  updateCurrentProjectFolderPill();
  setSaveState('Loading…', true);
  memoryWarning.classList.add('hidden');
  restartAiBtn.classList.add('hidden');
  pauseAiBtn.classList.add('hidden');
  stopAiBtn.classList.add('hidden');
  exportProgressText.classList.add('hidden');

  const isThisJobActive = activeJob !== null && activeJob.projectId === fresh.id;
  if (!isThisJobActive) {
    setAiStatus('Loading…', 'badge-working', 'Loading saved project from device…', {
      percent: null,
      detail: fresh.hasSeparatedStems ? 'Loading saved AI vocal stems' : 'Decoding saved track',
    });
  } else {
    syncActiveJobUI();
  }

  try {
    const ctx = await engine.ensureContext(false);
    const loaded = await loadProjectAudio(fresh.id, ctx);
    currentFile = loaded.originalFile;
    const savedBackingLevel = fresh.backingLevel ?? 1.0;

    if (loaded.instrumentalBuffer && loaded.vocalsBuffer) {
      await engine.loadBuffers({
        original: loaded.originalBuffer,
        instrumental: loaded.instrumentalBuffer,
        vocals: loaded.vocalsBuffer,
      });
      waveformPeaks = buildWaveformPeaks(loaded.instrumentalBuffer);
      engine.setBackingLevel(savedBackingLevel);
      engine.setVocalLevel(fresh.vocalLevel);
      engine.setLoopRange(fresh.loopStart, fresh.loopEnd);

      const dur = loaded.instrumentalBuffer.duration;
      const sr = loaded.instrumentalBuffer.sampleRate;
      const ch = loaded.instrumentalBuffer.numberOfChannels;
      trackSubEl.textContent = `${formatTime(dur)} • ${(sr / 1000).toFixed(1)} kHz • ${ch}ch`;
      durationLabel.textContent = formatTime(dur);
      swapStemsBtn.classList.remove('hidden');
    } else if (loaded.originalBuffer) {
      await engine.loadBuffers({
        original: loaded.originalBuffer,
        instrumental: loaded.originalBuffer,
        vocals: null,
      });
      waveformPeaks = buildWaveformPeaks(loaded.originalBuffer);
      engine.setBackingLevel(savedBackingLevel);
      engine.setVocalLevel(1.0);
      engine.setLoopRange(fresh.loopStart, fresh.loopEnd);

      const dur = loaded.originalBuffer.duration;
      const sr = loaded.originalBuffer.sampleRate;
      const ch = loaded.originalBuffer.numberOfChannels;
      trackSubEl.textContent = `${formatTime(dur)} • ${(sr / 1000).toFixed(1)} kHz • ${ch}ch`;
      durationLabel.textContent = formatTime(dur);

      if (!detectedKey) {
        detectedKey = detectMusicalKey(loaded.originalBuffer);
        scheduleProjectMetaSave();
      }
      swapStemsBtn.classList.add('hidden');
    } else {
      throw new Error('Project contains no playable audio.');
    }

    const cp = fresh.separationCheckpoint;
    refreshProjectAiStatusUI(fresh);
    if (
      !isThisJobActive &&
      cp &&
      cp.totalChunks > 0 &&
      globalSettings.autoSeparate &&
      !activeJob &&
      !userPausedProjectIds.has(fresh.id)
    ) {
      void runAiSeparation({ resumeFromCheckpoint: true });
    }

    const durMin = engine.getDuration() / 60;
    const isMobile = /Mobi|Android|iPhone|iPad/i.test(navigator.userAgent);
    memoryWarning.classList.toggle('hidden', !(isMobile && durMin > 7 && !fresh.hasSeparatedStems));

    updatePitchUI();
    updateSpeedUI();
    updateVocalUI();
    syncSettingsUI();
    renderActiveStemSelector(fresh);
    drawWaveform(lastSnapshot);
    setSaveState('Saved locally', false);
    syncActiveJobUI();
  } catch (err) {
    const msg = err instanceof Error ? err.message : 'Failed to open project';
    trackSubEl.textContent = msg;
    setAiStatus('Load Error', 'badge-error', msg, false);
    setSaveState('Error', true);
    showToast(`Could not open project: ${msg}`);
  }
}

// ---------------- Playback Tick Updates ----------------

engine.setTickListener((snap) => {
  lastSnapshot = snap;
  currentTimeLabel.textContent = formatTime(snap.currentTime);
  durationLabel.textContent = formatTime(snap.duration);
  playPauseBtn.textContent = snap.isPlaying ? 'Pause' : 'Play';
  updateAutoGainPill(snap.vocalAutoGainDb);

  const hasLoop = snap.loopStart !== null;
  clearLoopBtn.disabled = !hasLoop;
  if (snap.loopStart !== null && snap.loopEnd !== null) {
    loopStatus.textContent = `Loop ${formatTime(snap.loopStart)} – ${formatTime(snap.loopEnd)}`;
  } else if (snap.loopStart !== null) {
    loopStatus.textContent = `A: ${formatTime(snap.loopStart)} (tap Set B)`;
  } else {
    loopStatus.textContent = '';
  }

  if (getEffectiveSettings().showLivePitch) {
    const p = snap.livePitch;
    if (p && snap.isPlaying) {
      liveNoteValue.textContent = p.noteName;
      liveHzValue.textContent = `${p.hz.toFixed(1)} Hz`;
      liveCentsLabel.textContent = `${p.cents > 0 ? '+' : ''}${p.cents}¢`;
      const pct = 50 + (p.cents / 50) * 46;
      tunerNeedle.style.left = `${Math.max(4, Math.min(96, pct))}%`;
      tunerNeedle.classList.add('active');
      tunerNeedle.classList.toggle('in-tune', Math.abs(p.cents) <= 8);
    } else {
      liveNoteValue.textContent = '--';
      liveHzValue.textContent = '— Hz';
      liveCentsLabel.textContent = '—';
      tunerNeedle.style.left = '50%';
      tunerNeedle.classList.remove('active', 'in-tune');
    }
  }

  drawWaveform(snap);
});

// ---------------- Event Listeners ----------------

// Home Library controls
newProjectBtn.addEventListener('click', () => fileInput.click());
chooseFileBtn.addEventListener('click', () => fileInput.click());
changeTrackBtn.addEventListener('click', () => fileInput.click());

newFolderBtn.addEventListener('click', () => {
  openNameModal({
    title: 'New Folder',
    label: 'Folder name',
    placeholder: 'e.g. Sunday Setlist',
    submitLabel: 'Create Folder',
    onSubmit: async (name) => {
      await createFolder(name, currentFolderId);
      await refreshLibrary();
      showToast(`Created folder "${name}"`);
    },
  });
});

librarySearchInput.addEventListener('input', () => {
  searchQuery = librarySearchInput.value;
  renderLibrary();
});

fileInput.addEventListener('change', () => {
  const file = fileInput.files?.[0];
  if (file) void handleFileSelected(file);
  fileInput.value = '';
});

// Drag & drop onto Home view (works both empty and populated!)
for (const target of [dropZone, homeView]) {
  target.addEventListener('dragover', (e) => {
    e.preventDefault();
    target.classList.add('drag-over');
  });
  target.addEventListener('dragleave', () => target.classList.remove('drag-over'));
  target.addEventListener('drop', (e) => {
    e.preventDefault();
    dropZone.classList.remove('drag-over');
    homeView.classList.remove('drag-over');
    const file = e.dataTransfer?.files?.[0];
    if (file) void handleFileSelected(file);
  });
}

// Background job banner buttons
bgJobPauseBtn.addEventListener('click', () => pauseActiveJob());
bgJobStopBtn.addEventListener('click', () => requestStopActiveJob());
bgJobViewBtn.addEventListener('click', async () => {
  if (!activeJob?.projectId) return;
  const proj =
    allProjects.find((p) => p.id === activeJob!.projectId) ??
    (await getProject(activeJob.projectId));
  if (proj) {
    void openSavedProject(proj);
  }
});

// Studio project rename & folder move
renameCurrentProjectBtn.addEventListener('click', () => {
  if (!activeProject) return;
  const proj = activeProject;
  openNameModal({
    title: 'Rename Project',
    label: 'Project name',
    initialValue: proj.name,
    submitLabel: 'Rename',
    onSubmit: async (newName) => {
      const updated = await updateProjectMeta(proj.id, { name: newName });
      if (updated) {
        activeProject = updated;
        trackNameEl.textContent = updated.name;
        if (activeJob?.projectId === updated.id) {
          activeJob.projectName = updated.name;
          syncActiveJobUI();
        }
        void refreshLibrary();
        showToast(`Renamed to "${updated.name}"`);
      }
    },
  });
});

currentProjectFolderBtn.addEventListener('click', () => {
  if (!activeProject) return;
  openMoveModal(activeProject);
});

// Waveform scrubbing (mouse + touch)
let isScrubbing = false;
function scrubFromClientX(clientX: number): void {
  const rect = waveformCanvas.getBoundingClientRect();
  const frac = Math.max(0, Math.min(1, (clientX - rect.left) / rect.width));
  engine.seek(frac * engine.getDuration());
}

waveformCanvas.addEventListener('pointerdown', (e) => {
  isScrubbing = true;
  waveformCanvas.setPointerCapture(e.pointerId);
  scrubFromClientX(e.clientX);
});
waveformCanvas.addEventListener('pointermove', (e) => {
  if (isScrubbing) scrubFromClientX(e.clientX);
});
waveformCanvas.addEventListener('pointerup', () => {
  isScrubbing = false;
});
waveformCanvas.addEventListener('pointercancel', () => {
  isScrubbing = false;
});

// Transport
playPauseBtn.addEventListener('click', () => {
  if (engine.getIsPlaying()) {
    engine.pause();
  } else {
    void engine.play();
  }
});
skipBackBtn.addEventListener('click', () => engine.skipBy(-5));
skipFwdBtn.addEventListener('click', () => engine.skipBy(5));
setLoopABtn.addEventListener('click', () => {
  engine.setLoopA();
  scheduleProjectMetaSave();
});
setLoopBBtn.addEventListener('click', () => {
  engine.setLoopB();
  scheduleProjectMetaSave();
});
clearLoopBtn.addEventListener('click', () => {
  engine.clearLoop();
  scheduleProjectMetaSave();
});

// Paused job banner buttons
pausedJobResumeBtn.addEventListener('click', () => {
  if (!currentPausedBannerProject) return;
  void resumeProjectInBackground(currentPausedBannerProject);
});
pausedJobDiscardBtn.addEventListener('click', async () => {
  if (!currentPausedBannerProject) return;
  const proj = currentPausedBannerProject;
  userPausedProjectIds.delete(proj.id);
  await clearSeparationCheckpoint(proj.id);
  if (activeProject?.id === proj.id) {
    activeProject = (await getProject(proj.id)) ?? activeProject;
    refreshProjectAiStatusUI();
  }
  await refreshLibrary();
  showToast(`Cleared paused progress for "${proj.name}".`);
});

// Studio tabs & Active Stem quick switcher
studioTabMixer.addEventListener('click', () => setStudioTab('mixer'));
studioTabStems.addEventListener('click', () => setStudioTab('stems'));
openStemManagerQuickBtn.addEventListener('click', () => setStudioTab('stems'));

activeStemSelect.addEventListener('change', () => {
  const val = activeStemSelect.value;
  if (val === '__original__') {
    void switchActiveStemVersion(null);
  } else {
    void switchActiveStemVersion(val as AiModelId);
  }
});

stemListenOriginalBtn.addEventListener('click', () => {
  void switchActiveStemVersion(null);
});

stemSelectMissingBtn.addEventListener('click', () => {
  if (!activeProject) return;
  const versions = getProjectStemVersions(activeProject);
  for (const id of AI_MODEL_IDS) {
    const isRunning =
      activeJob !== null && activeJob.projectId === activeProject.id && activeJob.modelId === id;
    const isQueued = separationQueue.some(
      (t) => t.projectId === activeProject!.id && t.modelId === id
    );
    if (!versions[id] && !isRunning && !isQueued) {
      selectedStemModelsForQueue.add(id);
    }
  }
  renderStemManager();
});

stemClearSelectionBtn.addEventListener('click', () => {
  selectedStemModelsForQueue.clear();
  renderStemManager();
});

stemSelectAllCheckbox.addEventListener('change', () => {
  if (!activeProject) return;
  if (stemSelectAllCheckbox.checked) {
    const versions = getProjectStemVersions(activeProject);
    for (const id of AI_MODEL_IDS) {
      const isRunning =
        activeJob !== null && activeJob.projectId === activeProject.id && activeJob.modelId === id;
      const isQueued = separationQueue.some(
        (t) => t.projectId === activeProject!.id && t.modelId === id
      );
      if (!versions[id] && !isRunning && !isQueued) {
        selectedStemModelsForQueue.add(id);
      }
    }
  } else {
    selectedStemModelsForQueue.clear();
  }
  renderStemManager();
});

stemQueueSelectedBtn.addEventListener('click', () => {
  if (!activeProject || selectedStemModelsForQueue.size === 0) return;
  const chosen = AI_MODEL_IDS.filter((id) => selectedStemModelsForQueue.has(id));
  const quality = stemQueueQuality.value as SeparationQuality;
  const added = enqueueModelsForProject(activeProject, chosen, quality, {
    activateFirstIfNoStems: true,
  });
  if (added > 0) {
    showToast(
      added === 1
        ? `Queued ${formatModelLabel(chosen[0])} (${formatQualityLabel(quality)}).`
        : `Queued ${added} AI models (${formatQualityLabel(quality)}) — running in sequence!`
    );
  }
});

stemResumeQueueBtn.addEventListener('click', () => {
  resumeSeparationQueue();
  showToast('Resuming AI separation queue…');
});

stemClearQueueBtn.addEventListener('click', () => {
  if (!activeProject) return;
  const count = getQueuedTasksForProject(activeProject.id).length;
  if (count === 0) return;
  clearSeparationQueueForProject(activeProject.id);
  showToast(`Cleared ${count} queued ${count === 1 ? 'model' : 'models'}.`);
});

// AI controls
runAiBtn.addEventListener('click', () => {
  const shouldResume = hasResumableCheckpoint(activeProject);
  void runAiSeparation({ resumeFromCheckpoint: shouldResume });
});
pauseAiBtn.addEventListener('click', () => pauseActiveJob());
stopAiBtn.addEventListener('click', () => requestStopActiveJob());
restartAiBtn.addEventListener('click', () => {
  void runAiSeparation({ resumeFromCheckpoint: false });
});
swapStemsBtn.addEventListener('click', async () => {
  if (!engine.swapStems()) return;
  showToast('Swapped vocal and backing stems.');
  if (activeProject && engine.instrumentalBuffer && engine.vocalsBuffer) {
    setSaveState('Saving stems…', true);
    try {
      const targetModelId = getProjectActiveStemModelId(activeProject) ?? activeProject.aiModelId;
      const versions = getProjectStemVersions(activeProject);
      const activeMeta = targetModelId ? versions[targetModelId] : null;
      const updated = await saveProjectStems({
        projectId: activeProject.id,
        instrumental: engine.instrumentalBuffer,
        vocals: engine.vocalsBuffer,
        aiModelId: targetModelId,
        separationQuality: activeMeta?.separationQuality ?? activeProject.separationQuality,
        vocalLevel: engine.getVocalLevel(),
        stemsSwapped: !(activeMeta?.stemsSwapped ?? activeProject.stemsSwapped),
        activate: true,
      });
      if (updated) activeProject = updated;
      setSaveState('Saved locally', false);
    } catch {
      setSaveState('Swap not saved', true);
    }
  }
});

// Stem volume controls
resetVolumesBtn.addEventListener('click', () => {
  engine.setBackingLevel(1.0);
  if (engine.hasSeparatedStems()) {
    engine.setVocalLevel(1.0);
  }
  updateVocalUI();
  scheduleProjectMetaSave();
});

vocalSlider.addEventListener('input', () => {
  const pct = Number(vocalSlider.value);
  engine.setVocalLevel(pct / 100);
  updateVocalUI();
  scheduleProjectMetaSave();
});
presetNoVocals.addEventListener('click', () => {
  engine.setVocalLevel(0);
  updateVocalUI();
  scheduleProjectMetaSave();
});
presetGuide.addEventListener('click', () => {
  engine.setVocalLevel(0.15);
  updateVocalUI();
  scheduleProjectMetaSave();
});
presetOriginal.addEventListener('click', () => {
  engine.setVocalLevel(1.0);
  updateVocalUI();
  scheduleProjectMetaSave();
});

backingSlider.addEventListener('input', () => {
  const pct = Number(backingSlider.value);
  engine.setBackingLevel(pct / 100);
  updateVocalUI();
  scheduleProjectMetaSave();
});
presetBackingMute.addEventListener('click', () => {
  engine.setBackingLevel(0);
  updateVocalUI();
  scheduleProjectMetaSave();
});
presetBackingHalf.addEventListener('click', () => {
  engine.setBackingLevel(0.5);
  updateVocalUI();
  scheduleProjectMetaSave();
});
presetBackingOriginal.addEventListener('click', () => {
  engine.setBackingLevel(1.0);
  updateVocalUI();
  scheduleProjectMetaSave();
});

// Pitch controls
pitchDownBtn.addEventListener('click', () => {
  if (semitones > -12) {
    semitones -= 1;
    updatePitchUI();
    scheduleProjectMetaSave();
  }
});
pitchUpBtn.addEventListener('click', () => {
  if (semitones < 12) {
    semitones += 1;
    updatePitchUI();
    scheduleProjectMetaSave();
  }
});
centsSlider.addEventListener('input', () => {
  cents = Number(centsSlider.value);
  updatePitchUI();
  scheduleProjectMetaSave();
});
resetPitchBtn.addEventListener('click', () => {
  semitones = 0;
  cents = 0;
  updatePitchUI();
  scheduleProjectMetaSave();
});

// Speed / Tempo controls (coarse ±5% + fine ±1%)
speedDownBtn.addEventListener('click', () => {
  if (speedCoarse > 50) {
    speedCoarse = Math.max(50, speedCoarse - 5);
  } else if (speedFine > 0) {
    speedFine = 0;
  }
  if (speedCoarse + speedFine < 50) {
    speedFine = 50 - speedCoarse;
  }
  updateSpeedUI();
  scheduleProjectMetaSave();
});
speedUpBtn.addEventListener('click', () => {
  if (speedCoarse < 150) {
    speedCoarse = Math.min(150, speedCoarse + 5);
  } else if (speedFine < 0) {
    speedFine = 0;
  }
  if (speedCoarse + speedFine > 150) {
    speedFine = 150 - speedCoarse;
  }
  updateSpeedUI();
  scheduleProjectMetaSave();
});
speedFineSlider.addEventListener('input', () => {
  speedFine = Number(speedFineSlider.value);
  updateSpeedUI();
  scheduleProjectMetaSave();
});
resetSpeedBtn.addEventListener('click', () => {
  speedCoarse = 100;
  speedFine = 0;
  updateSpeedUI();
  scheduleProjectMetaSave();
});

// Export audio file
saveTrackBtn.addEventListener('click', async () => {
  if (!engine.instrumentalBuffer || !currentFile || isExporting) return;
  isExporting = true;
  saveTrackBtn.disabled = true;
  exportProgressText.classList.remove('hidden');

  try {
    const eff = getEffectiveSettings();
    const speedPct = getSpeedPercent();
    const blob = await exportFinalTrack({
      instrumental: engine.instrumentalBuffer,
      vocals: engine.vocalsBuffer,
      backingLevel: engine.getBackingLevel(),
      vocalLevel: engine.getVocalLevel(),
      totalSemitones: engine.getTotalSemitones(),
      playbackRate: engine.getPlaybackRate(),
      formantCompensation: eff.formantCompensation,
      autoLevelVocals: eff.autoLevelVocals,
      format: eff.exportFormat,
      onStatus: (msg) => {
        exportProgressText.textContent = msg;
      },
    });

    const baseName = activeProject?.name ? `${activeProject.name}.wav` : currentFile.name;
    const filename = buildExportFilename(
      baseName,
      engine.hasSeparatedStems(),
      Math.round(engine.getVocalLevel() * 100),
      Math.round(engine.getBackingLevel() * 100),
      semitones,
      cents,
      speedPct,
      detectedKey ? transposeKey(detectedKey, semitones) : null,
      eff.exportFormat
    );

    const url = URL.createObjectURL(blob);
    const a = document.createElement('a');
    a.href = url;
    a.download = filename;
    document.body.appendChild(a);
    a.click();
    a.remove();
    window.setTimeout(() => URL.revokeObjectURL(url), 5000);

    exportProgressText.textContent = `Exported: ${filename}`;
    showToast(`Exported ${filename}`);
  } catch (err) {
    const msg = err instanceof Error ? err.message : 'Export failed';
    exportProgressText.textContent = `Error: ${msg}`;
    showToast(`Export failed: ${msg}`);
  } finally {
    isExporting = false;
    saveTrackBtn.disabled = false;
  }
});

// Settings modal open/close & scope switching
openSettingsBtn.addEventListener('click', () => {
  settingsModalMode =
    !studioView.classList.contains('hidden') && activeProject !== null ? 'project' : 'global';
  syncSettingsUI();
  settingsOverlay.classList.remove('hidden');
  void refreshDeviceAndCacheInfo();
});
closeSettingsBtn.addEventListener('click', () => settingsOverlay.classList.add('hidden'));
settingsOverlay.addEventListener('click', (e) => {
  if (e.target === settingsOverlay) settingsOverlay.classList.add('hidden');
});
settingsSwitchScopeBtn.addEventListener('click', () => {
  if (settingsModalMode === 'project') {
    settingsModalMode = 'global';
  } else if (activeProject && !studioView.classList.contains('hidden')) {
    settingsModalMode = 'project';
  }
  syncSettingsUI();
});

async function persistProjectSettingOverride(
  project: ProjectRecord,
  patch: ProjectSettingsOverrides
): Promise<ProjectRecord> {
  const nextSettings: ProjectSettingsOverrides = {
    ...(project.settings ?? {}),
    ...patch,
  };
  const updated = await updateProjectMeta(project.id, { settings: nextSettings });
  const result = updated ?? { ...project, settings: nextSettings };
  if (activeProject?.id === result.id) {
    activeProject = result;
  }
  const idx = allProjects.findIndex((p) => p.id === result.id);
  if (idx >= 0) {
    allProjects[idx] = result;
  }
  return result;
}

// Settings auto-save listeners (routes to Project Settings when in a project, or Global Defaults otherwise)
const updateSetting = <K extends keyof AppSettings>(key: K, value: AppSettings[K]) => {
  // Global defaults mode (or global-only autoSeparate setting)
  if (!isProjectSettingsScopeActive() || key === 'autoSeparate') {
    globalSettings = { ...globalSettings, [key]: value };
    saveSettings(globalSettings);
    syncSettingsUI();
    return;
  }

  const proj = activeProject!;
  const projectKey = key as ProjectSettingKey;
  const effBefore = getEffectiveSettings(proj);
  const patch = { [projectKey]: value } as ProjectSettingsOverrides;

  // Changes to AI Model or Separation Quality require confirming & restarting/re-running AI when applicable
  if (projectKey === 'aiModel' || projectKey === 'separationQuality') {
    if (effBefore[projectKey] === value) return;

    const settingLabel = projectKey === 'aiModel' ? 'AI Separation Model' : 'AI Separation Quality';
    const newValueLabel =
      projectKey === 'aiModel'
        ? formatModelLabel(value as AiModelId)
        : formatQualityLabel(value as SeparationQuality);

    const isRunningThisProject = activeJob !== null && activeJob.projectId === proj.id;

    // If user picked an AI Model that ALREADY has saved stems on this project (and isn't mid-run), switch instantly!
    if (projectKey === 'aiModel' && !isRunningThisProject) {
      const targetModel = value as AiModelId;
      const savedVersions = getProjectStemVersions(proj);
      if (savedVersions[targetModel]) {
        void persistProjectSettingOverride(proj, {
          aiModel: targetModel,
          separationQuality: savedVersions[targetModel]!.separationQuality,
        }).then(async () => {
          settingsOverlay.classList.add('hidden');
          await switchActiveStemVersion(targetModel);
        });
        return;
      }
    }

    const targetModelId: AiModelId =
      projectKey === 'aiModel' ? (value as AiModelId) : effBefore.aiModel;
    const modelCp = getProjectCheckpoints(proj)[targetModelId] ?? null;
    const hasCheckpointForTarget = Boolean(modelCp && modelCp.totalChunks > 0);
    const needsRerunConfirm = isRunningThisProject || hasCheckpointForTarget || proj.hasSeparatedStems;

    if (!needsRerunConfirm) {
      void persistProjectSettingOverride(proj, patch).then(() => {
        syncSettingsUI();
        if (projectKey === 'separationQuality') {
          stemQueueQuality.value = value as SeparationQuality;
        }
        showToast(`Project updated to ${newValueLabel}.`);
      });
      return;
    }

    const cpPct =
      modelCp && modelCp.totalChunks > 0
        ? Math.min(99, Math.round((modelCp.completedChunks / modelCp.totalChunks) * 100))
        : 0;
    const runningPctText =
      isRunningThisProject && activeJob?.percent !== null && activeJob?.percent !== undefined
        ? ` (currently at ${activeJob.percent}%)`
        : '';

    const keepSavedNote = proj.hasSeparatedStems
      ? ' Your existing saved stem versions will remain safely stored in Stem Manager.'
      : '';

    const title = isRunningThisProject
      ? 'Restart AI Separation?'
      : hasCheckpointForTarget
        ? 'Discard Saved Progress & Restart?'
        : projectKey === 'aiModel'
          ? 'Generate New AI Stems?'
          : 'Re-run AI Separation?';

    const body = isRunningThisProject
      ? `Changing ${settingLabel} to "${newValueLabel}" requires restarting vocal separation for "${proj.name}"${runningPctText}. Stop the current run and start "${newValueLabel}"?${keepSavedNote}`
      : hasCheckpointForTarget
        ? `Changing ${settingLabel} to "${newValueLabel}" requires discarding paused progress (${cpPct}%) for this model and restarting AI separation for "${proj.name}". Go ahead and restart?`
        : `Generate "${newValueLabel}" stems for "${proj.name}" now?${keepSavedNote}`;

    const confirmLabel = isRunningThisProject || hasCheckpointForTarget
      ? 'Restart Separation'
      : projectKey === 'aiModel'
        ? 'Generate Stems'
        : 'Apply & Re-run AI';

    openConfirmModal({
      title,
      body,
      confirmLabel,
      variant: 'primary',
      onCancel: () => {
        // Revert the dropdown back to the project's existing setting
        syncSettingsUI();
      },
      onConfirm: async () => {
        const updated = await persistProjectSettingOverride(proj, patch);
        syncSettingsUI();
        if (projectKey === 'separationQuality') {
          stemQueueQuality.value = value as SeparationQuality;
        }
        settingsOverlay.classList.add('hidden');
        const effNext = getEffectiveSettings(updated);

        if (activeJob && activeJob.projectId === updated.id) {
          const prevJob = activeJob;
          prevJob.pendingAction = 'restart';
          prevJob.abortController.abort('restart');
          syncActiveJobUI();
          await prevJob.donePromise;
          if (activeProject?.id === updated.id && currentFile) {
            void runAiSeparation({
              resumeFromCheckpoint: false,
              modelIdOverride: effNext.aiModel,
              qualityOverride: effNext.separationQuality,
              activateOnFinish: true,
            });
          }
          return;
        }

        if (hasCheckpointForTarget) {
          await clearSeparationCheckpoint(updated.id, effNext.aiModel);
          const refreshed = await getProject(updated.id);
          if (refreshed && activeProject?.id === refreshed.id) {
            activeProject = refreshed;
          }
        }

        if (activeJob) {
          enqueueModelsForProject(updated, [effNext.aiModel], effNext.separationQuality, {
            activateOnFinish: true,
          });
          showToast(
            `Queued ${formatModelLabel(effNext.aiModel)} for "${updated.name}" after "${activeJob.projectName}" finishes.`
          );
          return;
        }

        if (activeProject?.id === updated.id && currentFile) {
          void runAiSeparation({
            resumeFromCheckpoint: false,
            modelIdOverride: effNext.aiModel,
            qualityOverride: effNext.separationQuality,
            activateOnFinish: true,
          });
        }
      },
    });
    return;
  }

  // Non-AI project settings (Display, Live Pitch, Formant Comp, Auto-Level, Export Format): apply immediately
  void persistProjectSettingOverride(proj, patch).then(() => {
    syncSettingsUI();
    setSaveState('Saved locally', false);
  });
};

settingShowKey.addEventListener('change', () => updateSetting('showKey', settingShowKey.checked));
settingShowLivePitch.addEventListener('change', () =>
  updateSetting('showLivePitch', settingShowLivePitch.checked)
);
settingLivePitchSource.addEventListener('change', () =>
  updateSetting('livePitchSource', settingLivePitchSource.value as LivePitchSource)
);
settingShowFineTune.addEventListener('change', () =>
  updateSetting('showFineTune', settingShowFineTune.checked)
);
settingShowSpeed.addEventListener('change', () =>
  updateSetting('showSpeed', settingShowSpeed.checked)
);
settingShowLoop.addEventListener('change', () => updateSetting('showLoop', settingShowLoop.checked));
settingAiModel.addEventListener('change', () =>
  updateSetting('aiModel', settingAiModel.value as AiModelId)
);
settingSeparationQuality.addEventListener('change', () =>
  updateSetting('separationQuality', settingSeparationQuality.value as SeparationQuality)
);
settingAutoSeparate.addEventListener('change', () =>
  updateSetting('autoSeparate', settingAutoSeparate.checked)
);
settingFormantComp.addEventListener('change', () =>
  updateSetting('formantCompensation', settingFormantComp.checked)
);
settingAutoLevelVocals.addEventListener('change', () =>
  updateSetting('autoLevelVocals', settingAutoLevelVocals.checked)
);
settingExportFormat.addEventListener('change', () =>
  updateSetting('exportFormat', settingExportFormat.value as ExportFormat)
);

clearCacheBtn.addEventListener('click', async () => {
  await clearModelCache();
  showToast('Cached AI models cleared.');
  void refreshDeviceAndCacheInfo();
});

resetSettingsBtn.addEventListener('click', async () => {
  if (isProjectSettingsScopeActive() && activeProject) {
    const proj = activeProject;
    const eff = getEffectiveSettings(proj);
    const aiIsLocked =
      proj.hasSeparatedStems ||
      hasResumableCheckpoint(proj) ||
      (activeJob !== null && activeJob.projectId === proj.id);

    // Keep current AI model/quality intact if stems/job exist so we never silently discard AI work
    const preservedAi: ProjectSettingsOverrides | undefined =
      aiIsLocked &&
      (eff.aiModel !== globalSettings.aiModel ||
        eff.separationQuality !== globalSettings.separationQuality)
        ? {
            aiModel: eff.aiModel,
            separationQuality: eff.separationQuality,
          }
        : undefined;

    const updated = await updateProjectMeta(proj.id, { settings: preservedAi });
    if (updated) {
      activeProject = updated;
    }
    syncSettingsUI();
    showToast(
      preservedAi
        ? 'Reset project display, audio & export settings to global defaults (kept current AI model/quality).'
        : `Reset "${proj.name}" to global default settings.`
    );
    return;
  }

  globalSettings = resetSettings();
  syncSettingsUI();
  showToast('Global default settings reset.');
});

// Warn before closing or refreshing the tab while AI separation is running
window.addEventListener('beforeunload', (e) => {
  if (activeJob) {
    e.preventDefault();
    e.returnValue = '';
  }
});

window.addEventListener('resize', () => {
  if (!studioView.classList.contains('hidden')) {
    drawWaveform(lastSnapshot);
  }
});

// Keyboard shortcuts
window.addEventListener('keydown', (e) => {
  if (e.key === 'Escape') {
    if (!confirmModalOverlay.classList.contains('hidden')) closeConfirmModal(true);
    else if (!nameModalOverlay.classList.contains('hidden')) closeNameModal();
    else if (!moveModalOverlay.classList.contains('hidden')) closeMoveModal();
    else if (!settingsOverlay.classList.contains('hidden')) settingsOverlay.classList.add('hidden');
    return;
  }

  if (studioView.classList.contains('hidden') || !currentFile || isAnyModalOpen()) return;
  if (e.target instanceof HTMLInputElement || e.target instanceof HTMLSelectElement) return;
  if (e.code === 'Space') {
    e.preventDefault();
    if (engine.getIsPlaying()) engine.pause();
    else void engine.play();
  } else if (e.code === 'ArrowLeft') {
    engine.skipBy(-5);
  } else if (e.code === 'ArrowRight') {
    engine.skipBy(5);
  }
});

// Initial boot
syncSettingsUI();
updatePitchUI();
updateSpeedUI();
updateVocalUI();
showHomeView();
libraryLoading.classList.remove('hidden');
void refreshLibrary()
  .then(() => {
    const paused = findFirstPausedProject();
    if (paused && globalSettings.autoSeparate && !activeJob) {
      void resumeProjectInBackground(paused);
    }
  })
  .finally(() => {
    libraryLoading.classList.add('hidden');
  });
