import type { KeyDetectionResult } from './pitch';
import type { AiModelId, ProjectSettingsOverrides, SeparationQuality } from './settings';

export interface FolderRecord {
  id: string;
  name: string;
  parentId: string | null;
  createdAt: number;
  updatedAt: number;
}

export interface SeparationCheckpointSummary {
  modelId: AiModelId;
  separationQuality?: SeparationQuality;
  completedChunks: number;
  totalChunks: number;
}

export interface ProjectRecord {
  id: string;
  name: string;
  fileName: string;
  folderId: string | null;
  duration: number;
  sampleRate: number;
  numberOfChannels: number;
  detectedKey: KeyDetectionResult | null;
  backingLevel?: number; // 0..1.5 (defaults to 1.0)
  vocalLevel: number; // 0..1.5
  semitones: number; // -12..+12
  cents: number; // -50..+50
  speedPercent?: number; // 50..150 (defaults to 100)
  loopStart: number | null;
  loopEnd: number | null;
  hasSeparatedStems: boolean;
  aiModelId: AiModelId | null;
  separationQuality?: SeparationQuality | null;
  stemsSwapped: boolean;
  settings?: ProjectSettingsOverrides;
  separationCheckpoint?: SeparationCheckpointSummary | null;
  storageBytes: number;
  createdAt: number;
  updatedAt: number;
}

export interface SeparationCheckpointMeta {
  key: string; // "meta:" + projectId
  projectId: string;
  kind: 'meta';
  modelId: AiModelId;
  separationQuality?: SeparationQuality;
  totalChunks: number;
  completedChunks: number;
  chunkSize: number;
  stepSize: number;
  paddedLength: number;
  originalSamples: number;
  trim: number;
  updatedAt: number;
}

export interface SeparationCheckpointChunk {
  key: string; // "chunk:" + projectId + ":" + chunkIndex
  projectId: string;
  kind: 'chunk';
  chunkIndex: number;
  scale: number;
  encoding?: 'f32' | 'int16';
  blob: Blob;
}

type CheckpointRecord = SeparationCheckpointMeta | SeparationCheckpointChunk;

interface OriginalBlobRecord {
  key: string;
  projectId: string;
  kind: 'original';
  blob: Blob;
  fileName: string;
  mimeType: string;
}

interface PcmBlobRecord {
  key: string;
  projectId: string;
  kind: 'pcm16' | 'f32';
  blob: Blob;
  sampleRate: number;
  numberOfChannels: number;
  length: number;
}

type AudioBlobRecord = OriginalBlobRecord | PcmBlobRecord;

export interface LoadedProjectAudio {
  originalFile: File;
  originalBuffer: AudioBuffer | null;
  instrumentalBuffer: AudioBuffer | null;
  vocalsBuffer: AudioBuffer | null;
}

export interface LibraryStorageStats {
  projectCount: number;
  separatedCount: number;
  folderCount: number;
  totalBytes: number;
  quotaBytes: number | null;
  usageBytes: number | null;
}

const DB_NAME = 'track_studio_library_v1';
const DB_VERSION = 2;
const STORE_FOLDERS = 'folders';
const STORE_PROJECTS = 'projects';
const STORE_BLOBS = 'audio_blobs';
const STORE_CHECKPOINTS = 'separation_checkpoints';

let dbPromise: Promise<IDBDatabase> | null = null;
let persistRequested = false;

export function generateId(prefix = 'id'): string {
  if (typeof crypto !== 'undefined' && typeof crypto.randomUUID === 'function') {
    return `${prefix}_${crypto.randomUUID()}`;
  }
  return `${prefix}_${Date.now().toString(36)}_${Math.random().toString(36).slice(2, 10)}`;
}

export function defaultProjectName(fileName: string): string {
  const trimmed = fileName.trim();
  const base = trimmed.replace(/\.[^/.]+$/, '').trim();
  return base || trimmed || 'Untitled Project';
}

export function formatBytes(bytes: number): string {
  if (!Number.isFinite(bytes) || bytes <= 0) return '0 MB';
  if (bytes < 1024 * 1024) {
    return `${Math.max(1, Math.round(bytes / 1024))} KB`;
  }
  if (bytes < 1024 * 1024 * 1024) {
    return `${(bytes / (1024 * 1024)).toFixed(1)} MB`;
  }
  return `${(bytes / (1024 * 1024 * 1024)).toFixed(2)} GB`;
}

export async function requestPersistentStorage(): Promise<void> {
  if (persistRequested) return;
  persistRequested = true;
  try {
    if (navigator.storage && typeof navigator.storage.persist === 'function') {
      await navigator.storage.persist();
    }
  } catch {
    // Ignore environments where persist() is unsupported
  }
}

function openDb(): Promise<IDBDatabase> {
  if (dbPromise) return dbPromise;
  dbPromise = new Promise<IDBDatabase>((resolve, reject) => {
    if (typeof indexedDB === 'undefined') {
      reject(new Error('Local storage (IndexedDB) is unavailable in this browser.'));
      return;
    }

    const req = indexedDB.open(DB_NAME, DB_VERSION);
    req.onupgradeneeded = () => {
      const db = req.result;
      if (!db.objectStoreNames.contains(STORE_FOLDERS)) {
        const folderStore = db.createObjectStore(STORE_FOLDERS, { keyPath: 'id' });
        folderStore.createIndex('by_parent', 'parentId', { unique: false });
      }
      if (!db.objectStoreNames.contains(STORE_PROJECTS)) {
        const projectStore = db.createObjectStore(STORE_PROJECTS, { keyPath: 'id' });
        projectStore.createIndex('by_folder', 'folderId', { unique: false });
        projectStore.createIndex('by_updated', 'updatedAt', { unique: false });
      }
      if (!db.objectStoreNames.contains(STORE_BLOBS)) {
        const blobStore = db.createObjectStore(STORE_BLOBS, { keyPath: 'key' });
        blobStore.createIndex('by_project', 'projectId', { unique: false });
      }
      if (!db.objectStoreNames.contains(STORE_CHECKPOINTS)) {
        const cpStore = db.createObjectStore(STORE_CHECKPOINTS, { keyPath: 'key' });
        cpStore.createIndex('by_project', 'projectId', { unique: false });
      }
    };
    req.onsuccess = () => {
      const db = req.result;
      db.onversionchange = () => {
        db.close();
        dbPromise = null;
      };
      resolve(db);
    };
    req.onerror = () => {
      dbPromise = null;
      reject(req.error ?? new Error('Failed to open local project database.'));
    };
  });
  return dbPromise;
}

function reqToPromise<T>(req: IDBRequest<T>): Promise<T> {
  return new Promise<T>((resolve, reject) => {
    req.onsuccess = () => resolve(req.result);
    req.onerror = () => reject(req.error ?? new Error('IndexedDB request failed.'));
  });
}

function txDone(tx: IDBTransaction): Promise<void> {
  return new Promise<void>((resolve, reject) => {
    tx.oncomplete = () => resolve();
    tx.onerror = () => reject(tx.error ?? new Error('IndexedDB transaction failed.'));
    tx.onabort = () => reject(tx.error ?? new Error('IndexedDB transaction aborted.'));
  });
}

function originalBlobKey(projectId: string): string {
  return `${projectId}:original`;
}

function instrumentalBlobKey(projectId: string): string {
  return `${projectId}:instrumental`;
}

function vocalsBlobKey(projectId: string): string {
  return `${projectId}:vocals`;
}

/**
 * Encodes an AudioBuffer as planar 32-bit IEEE Float PCM inside a Blob.
 * 100% bit-exact lossless with Web Audio's internal representation, preserves
 * floating-point headroom above 0 dBFS without clipping, and stays sample-accurate
 * so separated stems remain perfectly phase-aligned on reload.
 */
function audioBufferToFloat32Blob(buffer: AudioBuffer): {
  blob: Blob;
  sampleRate: number;
  numberOfChannels: number;
  length: number;
} {
  const numChannels = Math.min(2, buffer.numberOfChannels);
  const length = buffer.length;
  const f32 = new Float32Array(numChannels * length);

  for (let ch = 0; ch < numChannels; ch++) {
    f32.set(buffer.getChannelData(ch), ch * length);
  }

  return {
    blob: new Blob([f32.buffer], { type: 'application/octet-stream' }),
    sampleRate: buffer.sampleRate,
    numberOfChannels: numChannels,
    length,
  };
}

async function pcmRecordToAudioBuffer(rec: PcmBlobRecord): Promise<AudioBuffer> {
  const arrayBuf = await rec.blob.arrayBuffer();
  const audioBuffer = new AudioBuffer({
    length: rec.length,
    numberOfChannels: rec.numberOfChannels,
    sampleRate: rec.sampleRate,
  });

  if (rec.kind === 'f32') {
    const f32 = new Float32Array(arrayBuf);
    for (let ch = 0; ch < rec.numberOfChannels; ch++) {
      const offset = ch * rec.length;
      audioBuffer.getChannelData(ch).set(f32.subarray(offset, offset + rec.length));
    }
    return audioBuffer;
  }

  // Legacy 16-bit signed PCM fallback for previously saved projects
  const pcm = new Int16Array(arrayBuf);
  for (let ch = 0; ch < rec.numberOfChannels; ch++) {
    const dest = audioBuffer.getChannelData(ch);
    const offset = ch * rec.length;
    for (let i = 0; i < rec.length; i++) {
      dest[i] = pcm[offset + i] / 32768;
    }
  }

  return audioBuffer;
}

// ---------------- Folders ----------------

export async function listFolders(): Promise<FolderRecord[]> {
  const db = await openDb();
  const tx = db.transaction(STORE_FOLDERS, 'readonly');
  const all = await reqToPromise(tx.objectStore(STORE_FOLDERS).getAll());
  return (all as FolderRecord[]).sort((a, b) => a.name.localeCompare(b.name, undefined, { sensitivity: 'base' }));
}

export async function createFolder(name: string, parentId: string | null): Promise<FolderRecord> {
  const cleanName = name.trim();
  if (!cleanName) throw new Error('Folder name cannot be empty.');
  const now = Date.now();
  const folder: FolderRecord = {
    id: generateId('fld'),
    name: cleanName,
    parentId,
    createdAt: now,
    updatedAt: now,
  };

  const db = await openDb();
  const tx = db.transaction(STORE_FOLDERS, 'readwrite');
  tx.objectStore(STORE_FOLDERS).put(folder);
  await txDone(tx);
  return folder;
}

export async function renameFolder(id: string, newName: string): Promise<FolderRecord> {
  const cleanName = newName.trim();
  if (!cleanName) throw new Error('Folder name cannot be empty.');

  const db = await openDb();
  const tx = db.transaction(STORE_FOLDERS, 'readwrite');
  const store = tx.objectStore(STORE_FOLDERS);
  const existing = (await reqToPromise(store.get(id))) as FolderRecord | undefined;
  if (!existing) throw new Error('Folder not found.');

  const updated: FolderRecord = {
    ...existing,
    name: cleanName,
    updatedAt: Date.now(),
  };
  store.put(updated);
  await txDone(tx);
  return updated;
}

/**
 * Deletes a folder while safely moving any child folders and projects up to its parent folder
 * so users never accidentally lose separated tracks.
 */
export async function deleteFolder(id: string): Promise<void> {
  const db = await openDb();
  const tx = db.transaction([STORE_FOLDERS, STORE_PROJECTS], 'readwrite');
  const folderStore = tx.objectStore(STORE_FOLDERS);
  const projectStore = tx.objectStore(STORE_PROJECTS);

  const target = (await reqToPromise(folderStore.get(id))) as FolderRecord | undefined;
  if (!target) return;

  const fallbackParentId = target.parentId;
  const now = Date.now();

  const allFolders = (await reqToPromise(folderStore.getAll())) as FolderRecord[];
  for (const f of allFolders) {
    if (f.parentId === id) {
      folderStore.put({ ...f, parentId: fallbackParentId, updatedAt: now });
    }
  }

  const allProjects = (await reqToPromise(projectStore.getAll())) as ProjectRecord[];
  for (const p of allProjects) {
    if (p.folderId === id) {
      projectStore.put({ ...p, folderId: fallbackParentId, updatedAt: now });
    }
  }

  folderStore.delete(id);
  await txDone(tx);
}

// ---------------- Projects ----------------

export async function listProjects(): Promise<ProjectRecord[]> {
  const db = await openDb();
  const tx = db.transaction(STORE_PROJECTS, 'readonly');
  const all = (await reqToPromise(tx.objectStore(STORE_PROJECTS).getAll())) as ProjectRecord[];
  return all.sort((a, b) => b.updatedAt - a.updatedAt);
}

export async function getProject(id: string): Promise<ProjectRecord | null> {
  const db = await openDb();
  const tx = db.transaction(STORE_PROJECTS, 'readonly');
  const rec = (await reqToPromise(tx.objectStore(STORE_PROJECTS).get(id))) as ProjectRecord | undefined;
  return rec ?? null;
}

export async function createProjectFromFile(params: {
  file: File;
  folderId: string | null;
  duration: number;
  sampleRate: number;
  numberOfChannels: number;
  detectedKey: KeyDetectionResult | null;
  initialSettings?: ProjectSettingsOverrides;
}): Promise<ProjectRecord> {
  void requestPersistentStorage();
  const now = Date.now();
  const id = generateId('prj');
  const project: ProjectRecord = {
    id,
    name: defaultProjectName(params.file.name),
    fileName: params.file.name,
    folderId: params.folderId,
    duration: params.duration,
    sampleRate: params.sampleRate,
    numberOfChannels: params.numberOfChannels,
    detectedKey: params.detectedKey,
    backingLevel: 1.0,
    vocalLevel: 1.0,
    semitones: 0,
    cents: 0,
    speedPercent: 100,
    loopStart: null,
    loopEnd: null,
    hasSeparatedStems: false,
    aiModelId: null,
    separationQuality: null,
    stemsSwapped: false,
    settings: params.initialSettings ? { ...params.initialSettings } : undefined,
    storageBytes: params.file.size,
    createdAt: now,
    updatedAt: now,
  };

  const origRecord: OriginalBlobRecord = {
    key: originalBlobKey(id),
    projectId: id,
    kind: 'original',
    blob: params.file,
    fileName: params.file.name,
    mimeType: params.file.type || 'audio/mpeg',
  };

  const db = await openDb();
  const tx = db.transaction([STORE_PROJECTS, STORE_BLOBS], 'readwrite');
  tx.objectStore(STORE_PROJECTS).put(project);
  tx.objectStore(STORE_BLOBS).put(origRecord);
  await txDone(tx);
  return project;
}

export async function updateProjectMeta(
  id: string,
  patch: Partial<
    Pick<
      ProjectRecord,
      | 'name'
      | 'folderId'
      | 'detectedKey'
      | 'backingLevel'
      | 'vocalLevel'
      | 'semitones'
      | 'cents'
      | 'speedPercent'
      | 'loopStart'
      | 'loopEnd'
      | 'stemsSwapped'
      | 'settings'
    >
  >
): Promise<ProjectRecord | null> {
  const db = await openDb();
  const tx = db.transaction(STORE_PROJECTS, 'readwrite');
  const store = tx.objectStore(STORE_PROJECTS);
  const existing = (await reqToPromise(store.get(id))) as ProjectRecord | undefined;
  if (!existing) return null;

  const updated: ProjectRecord = {
    ...existing,
    ...patch,
    updatedAt: Date.now(),
  };
  store.put(updated);
  await txDone(tx);
  return updated;
}

export async function saveProjectStems(params: {
  projectId: string;
  instrumental: AudioBuffer;
  vocals: AudioBuffer;
  aiModelId: AiModelId | null;
  separationQuality?: SeparationQuality | null;
  vocalLevel: number;
  stemsSwapped?: boolean;
}): Promise<ProjectRecord | null> {
  void requestPersistentStorage();

  // Prepare lossless 32-bit float Blobs outside the IndexedDB transaction (critical for iOS Safari)
  const instEncoded = audioBufferToFloat32Blob(params.instrumental);
  const vocEncoded = audioBufferToFloat32Blob(params.vocals);

  const instRecord: PcmBlobRecord = {
    key: instrumentalBlobKey(params.projectId),
    projectId: params.projectId,
    kind: 'f32',
    ...instEncoded,
  };
  const vocRecord: PcmBlobRecord = {
    key: vocalsBlobKey(params.projectId),
    projectId: params.projectId,
    kind: 'f32',
    ...vocEncoded,
  };

  const db = await openDb();
  const tx = db.transaction([STORE_PROJECTS, STORE_BLOBS], 'readwrite');
  const projectStore = tx.objectStore(STORE_PROJECTS);
  const blobStore = tx.objectStore(STORE_BLOBS);

  const existing = (await reqToPromise(projectStore.get(params.projectId))) as ProjectRecord | undefined;
  if (!existing) return null;

  const origRec = (await reqToPromise(blobStore.get(originalBlobKey(params.projectId)))) as
    | OriginalBlobRecord
    | undefined;
  const origSize = origRec?.blob.size ?? 0;

  blobStore.put(instRecord);
  blobStore.put(vocRecord);

  const nextModelId = params.aiModelId ?? existing.aiModelId;
  const nextQuality = params.separationQuality ?? existing.separationQuality ?? null;
  const mergedSettings: ProjectSettingsOverrides | undefined =
    existing.settings || nextModelId || nextQuality
      ? {
          ...(existing.settings ?? {}),
          ...(nextModelId ? { aiModel: nextModelId } : {}),
          ...(nextQuality ? { separationQuality: nextQuality } : {}),
        }
      : undefined;

  const updated: ProjectRecord = {
    ...existing,
    hasSeparatedStems: true,
    aiModelId: nextModelId,
    separationQuality: nextQuality,
    settings: mergedSettings,
    vocalLevel: params.vocalLevel,
    stemsSwapped: params.stemsSwapped ?? existing.stemsSwapped,
    separationCheckpoint: null,
    storageBytes: origSize + instRecord.blob.size + vocRecord.blob.size,
    updatedAt: Date.now(),
  };
  projectStore.put(updated);
  await txDone(tx);
  return updated;
}

export async function loadProjectAudio(
  projectId: string,
  audioCtx: AudioContext
): Promise<LoadedProjectAudio> {
  const db = await openDb();
  const tx = db.transaction(STORE_BLOBS, 'readonly');
  const blobStore = tx.objectStore(STORE_BLOBS);

  const [origRec, instRec, vocRec] = (await Promise.all([
    reqToPromise(blobStore.get(originalBlobKey(projectId))),
    reqToPromise(blobStore.get(instrumentalBlobKey(projectId))),
    reqToPromise(blobStore.get(vocalsBlobKey(projectId))),
  ])) as [
    OriginalBlobRecord | undefined,
    AudioBlobRecord | undefined,
    AudioBlobRecord | undefined,
  ];

  if (!origRec) {
    throw new Error('Saved audio file is missing from device storage.');
  }

  const originalFile = new File([origRec.blob], origRec.fileName, {
    type: origRec.mimeType || origRec.blob.type || 'audio/mpeg',
  });

  if (
    instRec &&
    (instRec.kind === 'f32' || instRec.kind === 'pcm16') &&
    vocRec &&
    (vocRec.kind === 'f32' || vocRec.kind === 'pcm16')
  ) {
    const [instrumentalBuffer, vocalsBuffer] = await Promise.all([
      pcmRecordToAudioBuffer(instRec),
      pcmRecordToAudioBuffer(vocRec),
    ]);
    return {
      originalFile,
      originalBuffer: null,
      instrumentalBuffer,
      vocalsBuffer,
    };
  }

  // Not yet separated: decode the saved original file
  const arrayBuf = await origRec.blob.arrayBuffer();
  const originalBuffer = await audioCtx.decodeAudioData(arrayBuf);
  return {
    originalFile,
    originalBuffer,
    instrumentalBuffer: null,
    vocalsBuffer: null,
  };
}

export async function deleteProject(id: string): Promise<void> {
  const db = await openDb();
  const tx = db.transaction([STORE_PROJECTS, STORE_BLOBS, STORE_CHECKPOINTS], 'readwrite');
  const projectStore = tx.objectStore(STORE_PROJECTS);
  const blobStore = tx.objectStore(STORE_BLOBS);
  const cpStore = tx.objectStore(STORE_CHECKPOINTS);

  projectStore.delete(id);
  blobStore.delete(originalBlobKey(id));
  blobStore.delete(instrumentalBlobKey(id));
  blobStore.delete(vocalsBlobKey(id));

  const cpKeys = (await reqToPromise(cpStore.index('by_project').getAllKeys(id))) as IDBValidKey[];
  for (const key of cpKeys) {
    cpStore.delete(key);
  }

  await txDone(tx);
}

// ---------------- Resumable Separation Checkpoints ----------------

function checkpointMetaKey(projectId: string): string {
  return `meta:${projectId}`;
}

function checkpointChunkKey(projectId: string, chunkIndex: number): string {
  return `chunk:${projectId}:${chunkIndex}`;
}

function encodeFloat32ChunkToBlob(data: Float32Array): {
  blob: Blob;
  scale: number;
  encoding: 'f32';
} {
  // Store raw 32-bit float samples bit-for-bit so resumed runs are identical to uninterrupted runs
  const copy = new Float32Array(data.length);
  copy.set(data);
  return {
    blob: new Blob([copy.buffer], { type: 'application/octet-stream' }),
    scale: 1,
    encoding: 'f32',
  };
}

export async function decodeCheckpointChunkBlob(
  blob: Blob,
  scale: number,
  encoding?: 'f32' | 'int16'
): Promise<Float32Array> {
  const buf = await blob.arrayBuffer();
  if (encoding === 'f32') {
    return new Float32Array(buf);
  }
  // Legacy Int16 checkpoint fallback
  const pcm = new Int16Array(buf);
  const out = new Float32Array(pcm.length);
  const factor = scale / 32767;
  for (let i = 0; i < pcm.length; i++) {
    out[i] = pcm[i] * factor;
  }
  return out;
}

export async function loadSeparationCheckpoint(projectId: string): Promise<{
  meta: SeparationCheckpointMeta | null;
  chunks: Map<number, SeparationCheckpointChunk>;
}> {
  const db = await openDb();
  const tx = db.transaction(STORE_CHECKPOINTS, 'readonly');
  const records = (await reqToPromise(
    tx.objectStore(STORE_CHECKPOINTS).index('by_project').getAll(projectId)
  )) as CheckpointRecord[];

  let meta: SeparationCheckpointMeta | null = null;
  const chunks = new Map<number, SeparationCheckpointChunk>();
  for (const rec of records) {
    if (rec.kind === 'meta') {
      meta = rec;
    } else if (rec.kind === 'chunk') {
      chunks.set(rec.chunkIndex, rec);
    }
  }
  return { meta, chunks };
}

export async function loadProjectOriginalFile(projectId: string): Promise<File> {
  const db = await openDb();
  const tx = db.transaction(STORE_BLOBS, 'readonly');
  const origRec = (await reqToPromise(
    tx.objectStore(STORE_BLOBS).get(originalBlobKey(projectId))
  )) as OriginalBlobRecord | undefined;

  if (!origRec) {
    throw new Error('Saved audio file is missing from device storage.');
  }

  return new File([origRec.blob], origRec.fileName, {
    type: origRec.mimeType || origRec.blob.type || 'audio/mpeg',
  });
}

export async function initSeparationCheckpoint(params: {
  projectId: string;
  modelId: AiModelId;
  separationQuality?: SeparationQuality;
  totalChunks: number;
  chunkSize: number;
  stepSize: number;
  paddedLength: number;
  originalSamples: number;
  trim: number;
}): Promise<void> {
  void requestPersistentStorage();
  const now = Date.now();
  const metaRec: SeparationCheckpointMeta = {
    key: checkpointMetaKey(params.projectId),
    projectId: params.projectId,
    kind: 'meta',
    modelId: params.modelId,
    separationQuality: params.separationQuality,
    totalChunks: params.totalChunks,
    completedChunks: 0,
    chunkSize: params.chunkSize,
    stepSize: params.stepSize,
    paddedLength: params.paddedLength,
    originalSamples: params.originalSamples,
    trim: params.trim,
    updatedAt: now,
  };

  const db = await openDb();
  const tx = db.transaction([STORE_CHECKPOINTS, STORE_PROJECTS], 'readwrite');
  const cpStore = tx.objectStore(STORE_CHECKPOINTS);
  const projectStore = tx.objectStore(STORE_PROJECTS);

  cpStore.put(metaRec);
  const proj = (await reqToPromise(projectStore.get(params.projectId))) as ProjectRecord | undefined;
  if (proj) {
    projectStore.put({
      ...proj,
      separationCheckpoint: {
        modelId: params.modelId,
        separationQuality: params.separationQuality,
        completedChunks: 0,
        totalChunks: params.totalChunks,
      },
      updatedAt: now,
    });
  }

  await txDone(tx);
}

export async function saveSeparationCheckpointChunk(params: {
  projectId: string;
  modelId: AiModelId;
  separationQuality?: SeparationQuality;
  chunkIndex: number;
  completedChunks: number;
  totalChunks: number;
  chunkSize: number;
  stepSize: number;
  paddedLength: number;
  originalSamples: number;
  trim: number;
  chunkOutput: Float32Array;
}): Promise<void> {
  void requestPersistentStorage();
  const { blob, scale, encoding } = encodeFloat32ChunkToBlob(params.chunkOutput);
  const now = Date.now();

  const metaRec: SeparationCheckpointMeta = {
    key: checkpointMetaKey(params.projectId),
    projectId: params.projectId,
    kind: 'meta',
    modelId: params.modelId,
    separationQuality: params.separationQuality,
    totalChunks: params.totalChunks,
    completedChunks: params.completedChunks,
    chunkSize: params.chunkSize,
    stepSize: params.stepSize,
    paddedLength: params.paddedLength,
    originalSamples: params.originalSamples,
    trim: params.trim,
    updatedAt: now,
  };

  const chunkRec: SeparationCheckpointChunk = {
    key: checkpointChunkKey(params.projectId, params.chunkIndex),
    projectId: params.projectId,
    kind: 'chunk',
    chunkIndex: params.chunkIndex,
    scale,
    encoding,
    blob,
  };

  const db = await openDb();
  const tx = db.transaction([STORE_CHECKPOINTS, STORE_PROJECTS], 'readwrite');
  const cpStore = tx.objectStore(STORE_CHECKPOINTS);
  const projectStore = tx.objectStore(STORE_PROJECTS);

  cpStore.put(metaRec);
  cpStore.put(chunkRec);

  const proj = (await reqToPromise(projectStore.get(params.projectId))) as ProjectRecord | undefined;
  if (proj) {
    projectStore.put({
      ...proj,
      separationCheckpoint: {
        modelId: params.modelId,
        separationQuality: params.separationQuality,
        completedChunks: params.completedChunks,
        totalChunks: params.totalChunks,
      },
      updatedAt: now,
    });
  }

  await txDone(tx);
}

export async function clearSeparationCheckpoint(projectId: string): Promise<void> {
  const db = await openDb();
  const tx = db.transaction([STORE_CHECKPOINTS, STORE_PROJECTS], 'readwrite');
  const cpStore = tx.objectStore(STORE_CHECKPOINTS);
  const projectStore = tx.objectStore(STORE_PROJECTS);

  const keys = (await reqToPromise(cpStore.index('by_project').getAllKeys(projectId))) as IDBValidKey[];
  for (const key of keys) {
    cpStore.delete(key);
  }

  const proj = (await reqToPromise(projectStore.get(projectId))) as ProjectRecord | undefined;
  if (proj && proj.separationCheckpoint) {
    projectStore.put({
      ...proj,
      separationCheckpoint: null,
      updatedAt: Date.now(),
    });
  }

  await txDone(tx);
}

export async function getLibraryStorageStats(): Promise<LibraryStorageStats> {
  const [folders, projects] = await Promise.all([listFolders(), listProjects()]);
  const totalBytes = projects.reduce((sum, p) => sum + (p.storageBytes || 0), 0);
  const separatedCount = projects.filter((p) => p.hasSeparatedStems).length;

  let quotaBytes: number | null = null;
  let usageBytes: number | null = null;
  try {
    if (navigator.storage && typeof navigator.storage.estimate === 'function') {
      const est = await navigator.storage.estimate();
      quotaBytes = typeof est.quota === 'number' ? est.quota : null;
      usageBytes = typeof est.usage === 'number' ? est.usage : null;
    }
  } catch {
    // Ignore estimate errors
  }

  return {
    projectCount: projects.length,
    separatedCount,
    folderCount: folders.length,
    totalBytes,
    quotaBytes,
    usageBytes,
  };
}
