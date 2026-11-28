import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest'
import { applyLocale, useLocale } from '@/composables/useLocale'
import {
  DEFAULT_LOCALE,
  detectInitialLocale,
  i18n,
  INITIAL_LOCALE,
  INTL_LOCALES,
  SUPPORTED_LOCALES,
  ukrainianPluralRule,
} from '@/i18n'
import { formatPercent } from '@/utils/format'

afterEach(async () => {
  localStorage.clear()
  await applyLocale('de', false)
})

describe('detectInitialLocale', () => {
  beforeEach(() => {
    localStorage.clear()
  })

  it('prefers an explicitly saved choice', () => {
    localStorage.setItem('locale', 'fr')

    expect(detectInitialLocale()).toBe('fr')
  })

  it('falls back to the browser language', () => {
    vi.spyOn(navigator, 'language', 'get').mockReturnValue('es-ES')

    expect(detectInitialLocale()).toBe('es')
  })

  it('defaults to Ukrainian for an unsupported browser language', () => {
    vi.spyOn(navigator, 'language', 'get').mockReturnValue('it-IT')

    expect(detectInitialLocale()).toBe('uk')
    expect(INITIAL_LOCALE).toBe('uk')
    // German stays the source-of-truth fallback catalog.
    expect(DEFAULT_LOCALE).toBe('de')
  })

  it('recognises a Ukrainian browser', () => {
    vi.spyOn(navigator, 'language', 'get').mockReturnValue('uk-UA')

    expect(detectInitialLocale()).toBe('uk')
  })

  it('ignores an unsupported saved value', () => {
    localStorage.setItem('locale', 'klingon')
    vi.spyOn(navigator, 'language', 'get').mockReturnValue('en-GB')

    expect(detectInitialLocale()).toBe('en')
  })
})

describe('applyLocale', () => {
  it('loads the catalog, switches the app and sets <html lang>', async () => {
    await applyLocale('fr', false)

    expect(i18n.global.locale.value).toBe('fr')
    expect(document.documentElement.getAttribute('lang')).toBe('fr')
    expect(i18n.global.t('input.submit')).toBe('Anonymiser')
  })

  it('switches to the eagerly bundled Ukrainian catalog', async () => {
    await applyLocale('uk', false)

    expect(document.documentElement.getAttribute('lang')).toBe('uk')
    expect(i18n.global.t('input.submit')).toBe('Анонімізувати')
    expect(i18n.global.t('language.uk')).toBe('Українська')
  })

  it('persists an explicit choice only', async () => {
    await applyLocale('en', false)
    expect(localStorage.getItem('locale')).toBeNull()

    await applyLocale('en', true)
    expect(localStorage.getItem('locale')).toBe('en')
  })

  it('exposes every supported locale through the composable', () => {
    expect(useLocale().supportedLocales).toEqual(SUPPORTED_LOCALES)
    expect(SUPPORTED_LOCALES).toContain('uk')
    expect(INTL_LOCALES.uk).toBe('uk-UA')
  })
})

describe('Ukrainian plurals', () => {
  it('picks one / few / many the way Ukrainian inflects', () => {
    const forms = [1, 21, 2, 4, 22, 0, 5, 11, 12, 14, 25, 111].map((n) => ukrainianPluralRule(n, 3))

    expect(forms).toEqual([0, 0, 1, 1, 1, 2, 2, 2, 2, 2, 2, 2])
  })

  it('inflects catalog messages with three forms', async () => {
    await applyLocale('uk', false)

    expect(i18n.global.t('result.entities.intro', { count: 1 }, 1)).toBe('Виявлено 1 фрагмент:')
    expect(i18n.global.t('result.entities.intro', { count: 3 }, 3)).toBe('Виявлено 3 фрагменти:')
    expect(i18n.global.t('result.entities.intro', { count: 7 }, 7)).toBe('Виявлено 7 фрагментів:')
  })
})

describe('locale-aware formatting', () => {
  it('formats percentages the way each language writes them', async () => {
    // German (and French) put a non-breaking space before the sign, English
    // does not — hence Intl rather than string concatenation.
    expect(formatPercent(75).replace(/\s/gu, ' ')).toBe('75 %')

    await applyLocale('en', false)
    expect(formatPercent(75)).toBe('75%')
  })
})
