import { config } from "../config";

/**
 * Minimal blob-storage interface so the bridge doesn't depend on a specific
 * provider. The default implementation writes to Google Cloud Storage (same GCP
 * project as the app, so it's covered by the GCP BAA and authed by the runtime
 * service account via ADC, no keys). Swapping to S3/R2 later is one new class.
 */
export interface BlobStore {
  /** Store `data` at `path`; returns a URI for logging. */
  put(path: string, data: Buffer, contentType: string): Promise<string>;
  /** The object's bytes, or null when there is no such object. */
  read(path: string): Promise<Buffer | null>;
  /** Every object under a prefix, with when it was last written. */
  list(prefix: string): Promise<Array<{ path: string; updated: Date }>>;
  /** Remove an object. Removing one that is not there is not an error. */
  remove(path: string): Promise<void>;
}

/**
 * Returns a GCS-backed store when recording is enabled and a bucket is set,
 * otherwise null (recording off). The GCS SDK is required lazily so it isn't
 * loaded when recording is disabled.
 */
export function createBlobStore(): BlobStore | null {
  if (!config.recording.enabled || !config.recording.bucket) return null;

  // eslint-disable-next-line @typescript-eslint/no-var-requires
  const { Storage } = require("@google-cloud/storage") as typeof import("@google-cloud/storage");
  const bucketName = config.recording.bucket;
  const bucket = new Storage().bucket(bucketName);

  return {
    async put(path, data, contentType): Promise<string> {
      await bucket.file(path).save(data, { contentType, resumable: false });
      return `gs://${bucketName}/${path}`;
    },
    async read(path): Promise<Buffer | null> {
      try {
        const [data] = await bucket.file(path).download();
        return data;
      } catch (e) {
        if ((e as { code?: number }).code === 404) return null;
        throw e;
      }
    },
    async list(prefix) {
      const [files] = await bucket.getFiles({ prefix });
      return files.map((f) => ({ path: f.name, updated: new Date(String(f.metadata.updated ?? 0)) }));
    },
    async remove(path): Promise<void> {
      await bucket.file(path).delete({ ignoreNotFound: true });
    },
  };
}

// One store for the process, made on first use.
let store: BlobStore | null | undefined;

export function recordingStore(): BlobStore | null {
  if (store === undefined) store = createBlobStore();
  return store;
}

/** Calls are being recorded: switched on AND there is somewhere to put them. */
export function recordingActive(): boolean {
  return recordingStore() !== null;
}

/**
 * Switched on but with nowhere to write. Calls go ahead unrecorded in this
 * state, so every place that reports on recording has to be able to say so.
 */
export function recordingMisconfigured(): boolean {
  return config.recording.enabled && !recordingActive();
}

/** Tests supply a fake; passing undefined goes back to the configured store. */
export function setRecordingStore(s: BlobStore | null | undefined): void {
  store = s;
}
