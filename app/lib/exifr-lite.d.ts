// exifr's lite build (JPEG, HEIC, TIFF; EXIF, GPS) ships no types of its own for this entry point.
declare module "exifr/dist/lite.esm.mjs" {
  export function parse(input: Uint8Array | Blob | ArrayBuffer, options?: Record<string, unknown>): Promise<Record<string, unknown> | undefined>;
}
