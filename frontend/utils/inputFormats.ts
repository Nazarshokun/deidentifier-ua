/**
 * Which inputs the deployment accepts — derived from `input_formats` in
 * `/api/v1/status`. The default deployment (and an older backend that does
 * not send the field) accepts PDF only.
 */
import type { InputFormat, StatusResponse } from '@/types/anonymizer'

/** Accepted when the backend does not say otherwise. */
export const DEFAULT_INPUT_FORMATS: readonly InputFormat[] = ['pdf']

/** File formats in the order they are listed to the user. */
const FILE_FORMATS = ['pdf', 'docx', 'txt'] as const
export type FileFormat = (typeof FILE_FORMATS)[number]

const KNOWN: readonly string[] = [...FILE_FORMATS, 'paste']

/**
 * The input kinds to offer. Unknown values are ignored; a missing or empty
 * (after filtering) list falls back to PDF only, so the upload never ends up
 * accepting nothing.
 */
export function resolveInputFormats(
  status: Pick<StatusResponse, 'input_formats'> | null | undefined,
): InputFormat[] {
  const formats = (status?.input_formats ?? []).filter((format): format is InputFormat =>
    KNOWN.includes(format),
  )
  return formats.length > 0 ? [...new Set(formats)] : [...DEFAULT_INPUT_FORMATS]
}

/** The file formats among the input kinds, in display order. */
export function fileFormats(formats: readonly InputFormat[]): FileFormat[] {
  return FILE_FORMATS.filter((format) => formats.includes(format))
}

/** File-name extensions for the file input's `accept` and the drop check. */
export function acceptedExtensions(formats: readonly InputFormat[]): string[] {
  return fileFormats(formats).map((format) => `.${format}`)
}

/** True when the deployment offers PDF as its only file format. */
export function isPdfOnly(formats: readonly InputFormat[]): boolean {
  const files = fileFormats(formats)
  return files.length === 1 && files[0] === 'pdf'
}

/** Whether a dropped or picked file may be submitted. */
export function isAcceptedFile(
  file: Pick<File, 'name' | 'type'>,
  formats: readonly InputFormat[],
): boolean {
  const name = file.name.toLowerCase()
  if (acceptedExtensions(formats).some((extension) => name.endsWith(extension))) return true
  // Extension-less plain text (e.g. from some mail clients) is still text.
  return formats.includes('txt') && file.type === 'text/plain'
}
