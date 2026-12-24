/**
 * Apple Liquid Glass sliding indicator controller for Cocaine Launcher.
 *
 * Keeps a single refractive glass capsule per `.segmented` control and a subtle
 * sliding glass tab indicator inside `.top-tabs`. Survives full innerHTML
 * re-renders by remembering the previous thumb geometry per control key and
 * animating smoothly from the old option to the newly selected option with a
 * spring curve and brief liquid-lens expansion.
 */

interface RectMemo {
  x: number
  w: number
}

const segMemory = new Map<string, RectMemo>()
let rafScheduled = false
let installed = false

function controlKey(group: HTMLElement, idx: number): string {
  const label = group.getAttribute('aria-label')?.trim()
  if (label) {
    const firstBtn = group.querySelector<HTMLElement>('.seg-btn')
    const kind = firstBtn?.dataset.segKind ?? firstBtn?.dataset.uiScale ?? ''
    const key = firstBtn?.dataset.segKey ?? ''
    return `${label}|${kind}|${key}`
  }
  return `seg-${idx}`
}

function pulseSliding(thumb: HTMLElement): void {
  thumb.classList.add('is-sliding')
  const prevTimer = Number(thumb.dataset.slideTimer || '0')
  if (prevTimer) window.clearTimeout(prevTimer)
  const timer = window.setTimeout(() => {
    thumb.classList.remove('is-sliding')
    delete thumb.dataset.slideTimer
  }, 240)
  thumb.dataset.slideTimer = String(timer)
}

function positionThumb(
  container: HTMLElement,
  thumb: HTMLElement,
  target: HTMLElement | null,
  prev: RectMemo | undefined,
  save: (rect: RectMemo) => void,
): void {
  if (!target) {
    thumb.style.opacity = '0'
    return
  }

  const cRect = container.getBoundingClientRect()
  const tRect = target.getBoundingClientRect()
  if (cRect.width === 0 || tRect.width === 0) return

  const x = tRect.left - cRect.left
  const w = tRect.width
  const moved = !!prev && (Math.abs(prev.x - x) > 0.5 || Math.abs(prev.w - w) > 0.5)
  const isFreshDom = thumb.dataset.mounted !== '1'

  if (isFreshDom && moved && prev) {
    // Re-rendered via innerHTML: jump to previous geometry first, then spring-slide.
    thumb.classList.add('no-anim')
    thumb.style.opacity = '1'
    thumb.style.width = `${prev.w}px`
    thumb.style.transform = `translate3d(${prev.x}px, 0, 0)`
    void thumb.offsetWidth
    thumb.classList.remove('no-anim')
    thumb.dataset.mounted = '1'
    pulseSliding(thumb)
    thumb.style.width = `${w}px`
    thumb.style.transform = `translate3d(${x}px, 0, 0)`
  } else if (isFreshDom) {
    thumb.classList.add('no-anim')
    thumb.style.opacity = '1'
    thumb.style.width = `${w}px`
    thumb.style.transform = `translate3d(${x}px, 0, 0)`
    void thumb.offsetWidth
    thumb.classList.remove('no-anim')
    thumb.dataset.mounted = '1'
  } else {
    thumb.style.opacity = '1'
    if (moved) pulseSliding(thumb)
    thumb.style.width = `${w}px`
    thumb.style.transform = `translate3d(${x}px, 0, 0)`
  }

  save({ x, w })
}

export function syncLiquidGlass(): void {
  const groups = document.querySelectorAll<HTMLElement>('.teq-shell .segmented')
  groups.forEach((group, idx) => {
    let thumb = group.querySelector<HTMLElement>(':scope > .seg-glass-thumb')
    if (!thumb) {
      thumb = document.createElement('span')
      thumb.className = 'seg-glass-thumb'
      thumb.setAttribute('aria-hidden', 'true')
      group.prepend(thumb)
      group.classList.add('has-glass-thumb')
    }

    const active = group.querySelector<HTMLElement>('.seg-btn[aria-pressed="true"]')
    const key = controlKey(group, idx)
    positionThumb(group, thumb, active, segMemory.get(key), rect => {
      segMemory.set(key, rect)
    })
  })
}

function scheduleSync(): void {
  if (rafScheduled) return
  rafScheduled = true
  window.requestAnimationFrame(() => {
    rafScheduled = false
    syncLiquidGlass()
  })
}

export function initLiquidGlass(): void {
  if (installed) {
    scheduleSync()
    return
  }
  installed = true

  const observer = new MutationObserver(() => {
    scheduleSync()
  })
  observer.observe(document.body, {
    childList: true,
    subtree: true,
    attributes: true,
    attributeFilter: ['aria-pressed', 'aria-selected', 'data-tab'],
  })

  window.addEventListener('resize', scheduleSync, { passive: true })
  if (document.fonts?.ready) {
    void document.fonts.ready.then(scheduleSync)
  }
  scheduleSync()
}
