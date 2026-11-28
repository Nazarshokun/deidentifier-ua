import { describe, expect, it } from 'vitest'
import {
  acceptedExtensions,
  isAcceptedFile,
  isPdfOnly,
  resolveInputFormats,
} from '@/utils/inputFormats'

const file = (name: string, type = '') => ({ name, type })

describe('resolveInputFormats', () => {
  it('treats a missing status or field as PDF only', () => {
    expect(resolveInputFormats(null)).toEqual(['pdf'])
    expect(resolveInputFormats({})).toEqual(['pdf'])
    expect(resolveInputFormats({ input_formats: [] })).toEqual(['pdf'])
  })

  it('keeps the known formats the backend reports and drops unknown ones', () => {
    expect(resolveInputFormats({ input_formats: ['pdf', 'paste', 'odt'] })).toEqual([
      'pdf',
      'paste',
    ])
    expect(resolveInputFormats({ input_formats: ['odt'] })).toEqual(['pdf'])
  })
})

describe('accepted files', () => {
  it('accepts only .pdf by default', () => {
    const formats = resolveInputFormats(null)

    expect(acceptedExtensions(formats)).toEqual(['.pdf'])
    expect(isPdfOnly(formats)).toBe(true)
    expect(isAcceptedFile(file('Befund.PDF'), formats)).toBe(true)
    expect(isAcceptedFile(file('brief.docx'), formats)).toBe(false)
    expect(isAcceptedFile(file('notes', 'text/plain'), formats)).toBe(false)
  })

  it('follows a deployment that enables every format', () => {
    const formats = resolveInputFormats({ input_formats: ['txt', 'docx', 'pdf', 'paste'] })

    expect(acceptedExtensions(formats)).toEqual(['.pdf', '.docx', '.txt'])
    expect(isPdfOnly(formats)).toBe(false)
    expect(isAcceptedFile(file('brief.docx'), formats)).toBe(true)
    expect(isAcceptedFile(file('notes', 'text/plain'), formats)).toBe(true)
    expect(isAcceptedFile(file('scan.png', 'image/png'), formats)).toBe(false)
  })

  it('is not PDF only when paste is the sole extra', () => {
    // Paste is not a file format: the upload still takes PDF alone.
    expect(isPdfOnly(resolveInputFormats({ input_formats: ['pdf', 'paste'] }))).toBe(true)
  })
})
