'use strict';

/* Lightbox Figure Viewer & BibTeX Copy */
(() => {
  const dialog = document.querySelector('#lightbox');
  const stage = dialog.querySelector('.light-stage');
  const photo = dialog.querySelector('img');
  let image = photo;
  const minus = dialog.querySelector('[data-zoom="-1"]');
  const plus = dialog.querySelector('[data-zoom="1"]');
  let zoom = 1;

  function sizeImage() {
    const width = image.viewBox?.baseVal.width || image.naturalWidth;
    const height = image.viewBox?.baseVal.height || image.naturalHeight;
    if (!width || !dialog.open) return;
    const fit = Math.min(stage.clientWidth / width, stage.clientHeight / height);
    image.style.width = (width * fit * zoom) + 'px';
    image.style.marginTop = Math.max(0, (stage.clientHeight - height * fit * zoom) / 2) + 'px';
    minus.disabled = zoom <= 1;
    plus.disabled = zoom >= 6;
  }

  function changeZoom(direction, x, y) {
    const bounds = image.getBoundingClientRect();
    const anchorX = (x - bounds.left) / bounds.width;
    const anchorY = (y - bounds.top) / bounds.height;
    zoom = Math.min(6, Math.max(1, zoom * (direction > 0 ? 1.4 : 1 / 1.4)));
    sizeImage();
    const resized = image.getBoundingClientRect();
    stage.scrollLeft += resized.left + anchorX * resized.width - x;
    stage.scrollTop += resized.top + anchorY * resized.height - y;
  }

  document.querySelectorAll('.figure-open').forEach(button => button.addEventListener('click', () => {
    const source = button.querySelector('img, .plot');
    const label = source.alt || source.getAttribute('aria-label');
    dialog.querySelector('#light-title').textContent = label;
    if (source.matches('.plot')) {
      image = source.cloneNode(true);
      stage.replaceChildren(image);
    } else {
      image = photo;
      stage.replaceChildren(photo);
      photo.alt = label;
      photo.src = source.currentSrc || source.src;
    }
    zoom = 1;
    dialog.showModal();
    sizeImage();
    stage.scrollTo(0, 0);
    dialog.querySelector('#close-view').focus();
  }));
  image.addEventListener('load', sizeImage);
  dialog.querySelector('#close-view').addEventListener('click', () => dialog.close());
  for (const control of [minus, plus]) {
    control.addEventListener('click', () => {
      const rect = stage.getBoundingClientRect();
      changeZoom(Number(control.dataset.zoom), rect.left + rect.width / 2, rect.top + rect.height / 2);
    });
  }
  stage.addEventListener('wheel', event => {
    if (!event.deltaY) return;
    event.preventDefault();
    changeZoom(-event.deltaY, event.clientX, event.clientY);
  }, { passive: false });

  let drag;
  stage.addEventListener('pointerdown', event => {
    if (zoom <= 1 || event.pointerType !== 'mouse' || event.button !== 0) return;
    event.preventDefault();
    stage.setPointerCapture(event.pointerId);
    drag = { x: event.clientX, y: event.clientY, left: stage.scrollLeft, top: stage.scrollTop };
  });
  stage.addEventListener('pointermove', event => {
    if (drag) stage.scrollTo(drag.left + drag.x - event.clientX, drag.top + drag.y - event.clientY);
  });
  stage.addEventListener('lostpointercapture', () => { drag = null; });
  window.addEventListener('resize', sizeImage);

  const copy = document.querySelector('#copy-citation');
  const copyLabel = copy.querySelector('[aria-live]');
  let restore;
  copy.addEventListener('click', async () => {
    const code = document.querySelector('#bibtex');
    try {
      await navigator.clipboard.writeText(code.textContent);
    } catch {
      const selection = window.getSelection();
      selection.selectAllChildren(code);
      if (!document.execCommand('copy')) return;
      selection.removeAllRanges();
    }
    copyLabel.textContent = 'Copied!';
    copy.classList.add('is-copied');
    clearTimeout(restore);
    restore = setTimeout(() => {
      copyLabel.textContent = 'Copy BibTeX';
      copy.classList.remove('is-copied');
    }, 1600);
  });
})();

/* Synced Before / After Re-Ranking Videos */
(() => {
  const videos = [...document.querySelectorAll('.sync-video')];
  const toggle = document.querySelector('#motion-toggle');
  const status = document.querySelector('#motion-status');
  if (!videos.length || !toggle) return;
  let userPaused = false;
  let inView = false;
  let epoch = null;
  let pausedAt = 0;

  function align(v, elapsed) {
    if (!Number.isFinite(v.duration) || v.duration <= 0 || v.readyState < 2) return;
    const target = elapsed % v.duration;
    const diff = Math.abs(v.currentTime - target);
    if (Math.min(diff, v.duration - diff) > 0.16) v.currentTime = target;
  }

  function syncPlay() {
    if (userPaused || !inView || document.hidden) {
      videos.forEach(v => v.pause());
      return;
    }
    if (epoch === null) epoch = performance.now() - pausedAt * 1000;
    const elapsed = (performance.now() - epoch) / 1000;
    videos.forEach(v => {
      align(v, elapsed);
      v.play().catch(() => {});
    });
  }

  toggle.addEventListener('click', () => {
    userPaused = !userPaused;
    if (userPaused) {
      pausedAt = epoch === null ? 0 : (performance.now() - epoch) / 1000;
      epoch = null;
      videos.forEach(v => v.pause());
      toggle.textContent = 'Play sync';
      toggle.setAttribute('aria-pressed', 'true');
      if (status) status.textContent = 'Comparison videos paused.';
    } else {
      epoch = performance.now() - pausedAt * 1000;
      toggle.textContent = 'Pause sync';
      toggle.setAttribute('aria-pressed', 'false');
      if (status) status.textContent = 'Comparison videos playing.';
      syncPlay();
    }
  });

  const obs = new IntersectionObserver(entries => {
    inView = entries.some(e => e.isIntersecting);
    syncPlay();
  }, { threshold: 0.12 });
  obs.observe(document.querySelector('.compare-card'));
  document.addEventListener('visibilitychange', syncPlay);
  setInterval(() => {
    if (!userPaused && inView && !document.hidden && epoch !== null) {
      const elapsed = (performance.now() - epoch) / 1000;
      videos.forEach(v => { align(v, elapsed); if (v.paused && !v.error) v.play().catch(() => {}); });
    }
  }, 1000);
})();

/* HF Demo Video Viewport Playback */
(() => {
  const showcase = document.querySelector('#demo .video-showcase');
  const demoVideo = showcase?.querySelector('#showcase-demo-video');
  if (!showcase || !demoVideo) return;
  let inView = false;
  function sync() {
    const modalOpen = document.querySelector('#video-viewer')?.open;
    if (inView && !document.hidden && !modalOpen) demoVideo.play().catch(() => {});
    else demoVideo.pause();
  }
  new IntersectionObserver(entries => {
    inView = entries.some(e => e.isIntersecting);
    sync();
  }, { threshold: 0.15 }).observe(showcase);
  document.addEventListener('visibilitychange', sync);
})();

/* Benchmark Camera Filter */
(() => {
  const buttons = [...document.querySelectorAll('[data-camera]')];
  const panels = [...document.querySelectorAll('[data-camera-panel]')];
  buttons.forEach(btn => btn.addEventListener('click', () => {
    const cam = btn.dataset.camera;
    buttons.forEach(b => b.setAttribute('aria-pressed', String(b === btn)));
    panels.forEach(p => { p.hidden = cam !== 'both' && p.dataset.cameraPanel !== cam; });
  }));
})();

/* Interactive Analysis Tabs */
(() => {
  const tabs = [...document.querySelectorAll('[data-analysis-tab]')];
  const views = [...document.querySelectorAll('[data-analysis-view]')];
  tabs.forEach(btn => btn.addEventListener('click', () => {
    const key = btn.dataset.analysisTab;
    if (key === 'cases' || location.hash === '#qualitative') history.replaceState(history.state, '', key === 'cases' ? '#qualitative' : '#analysis');
    document.querySelector('.analysis-hint').hidden = key === 'cases';
    tabs.forEach(b => {
      const on = b === btn;
      b.setAttribute('aria-pressed', String(on));
      b.setAttribute('aria-selected', String(on));
    });
    views.forEach(v => { v.hidden = v.dataset.analysisView !== key; });
  }));
})();

/* Real-Robot Clip Lazy Autoplay & Modal Viewer */
(() => {
  const cards = [...document.querySelectorAll('.clip-card')];
  const visible = new Set();
  const viewer = document.querySelector('#video-viewer');
  const player = viewer.querySelector('video');
  const speed = viewer.querySelector('select');
  let activeCard;

  function playCard(card) {
    const clip = card.querySelector('video');
    if (viewer.open || document.hidden || !visible.has(card)) {
      clip.pause();
      return;
    }
    if (!clip.hasAttribute('src')) clip.src = card.dataset.file;
    clip.play().catch(() => {});
  }

  const observer = new IntersectionObserver(entries => {
    for (const entry of entries) {
      if (entry.isIntersecting) visible.add(entry.target);
      else visible.delete(entry.target);
      playCard(entry.target);
    }
  });

  for (const card of cards) {
    const clip = card.querySelector('video');
    clip.addEventListener('playing', () => {
      const reveal = () => { if (!clip.paused) clip.classList.add('playing'); };
      if (clip.requestVideoFrameCallback) clip.requestVideoFrameCallback(reveal);
      else reveal();
    });
    clip.addEventListener('pause', () => clip.classList.remove('playing'));
    observer.observe(card);
    card.addEventListener('click', () => {
      activeCard = card;
      viewer.querySelector('#video-group').textContent = card.dataset.group;
      viewer.querySelector('#video-title').textContent = card.dataset.title;
      player.poster = clip.poster;
      player.src = card.dataset.file;
      player.currentTime = clip.currentTime;
      player.playbackRate = Number(speed.value);
      viewer.showModal();
      visible.forEach(playCard);
      viewer.querySelector('#video-close').focus();
      player.play().catch(() => {});
    });
  }

  document.addEventListener('visibilitychange', () => {
    visible.forEach(playCard);
    if (document.hidden) player.pause();
  });
  speed.addEventListener('change', () => { player.playbackRate = Number(speed.value); });
  viewer.querySelector('#video-close').addEventListener('click', () => viewer.close());
  viewer.addEventListener('click', event => { if (event.target === viewer) viewer.close(); });
  viewer.addEventListener('close', () => {
    player.pause();
    player.removeAttribute('src');
    player.load();
    activeCard?.focus({ preventScroll: true });
    visible.forEach(playCard);
  });
})();

/* Scrollspy, Scroll Progress, Reveal & KPI Counters */
(() => {
  const header = document.querySelector('.site-header');
  const links = [...header.querySelectorAll('nav a')];
  const sections = links.map(link => document.querySelector(link.hash));
  let queued = false;

  function updateHeader() {
    queued = false;
    const end = document.documentElement.scrollHeight - innerHeight;
    const progress = Math.max(0, Math.min(1, scrollY / (end || 1)));
    header.style.setProperty('--scroll', progress);
    header.classList.toggle('is-scrolled', scrollY > 20);
    const line = Math.max(header.offsetHeight + 1, 90, innerHeight * .18);
    const current = progress >= .9999 ? sections.at(-1)
      : sections.findLast(section => section && section.getBoundingClientRect().top <= line);
    for (const [i, link] of links.entries()) {
      if (sections[i] === current) link.setAttribute('aria-current', 'location');
      else link.removeAttribute('aria-current');
    }
  }
  function scheduleHeader() {
    if (queued) return;
    queued = true;
    requestAnimationFrame(updateHeader);
  }
  addEventListener('scroll', scheduleHeader, { passive: true });
  addEventListener('resize', scheduleHeader);
  new ResizeObserver(scheduleHeader).observe(document.body);
  updateHeader();

  const reduced = matchMedia('(prefers-reduced-motion: reduce)');
  const panels = document.querySelectorAll(
    '#overview .abstract-card, #overview .compare-card, #demo .video-showcase, #method .paper-figure, #method .method-grid, #method .formula-card, .results-card, .ab-card, .analysis-card, .robot-video-grid, .robot-results-grid, .keyframe-grid, #citation pre'
  );
  const observer = new IntersectionObserver(entries => {
    for (const entry of entries) {
      if (entry.intersectionRatio >= .1) reveal(entry.target);
    }
  }, { threshold: .1 });
  function reveal(panel) {
    panel.classList.add('is-revealed');
    observer.unobserve(panel);
  }
  for (const panel of panels) {
    panel.classList.add('reveal');
    if (reduced.matches) reveal(panel);
    else observer.observe(panel);
  }
  document.addEventListener('focusin', event => {
    const panel = event.target.closest('.reveal:not(.is-revealed)');
    if (panel) reveal(panel);
  });
  reduced.addEventListener('change', () => { if (reduced.matches) panels.forEach(reveal); });

  if (reduced.matches) return;
  const counters = [];
  for (const metric of document.querySelectorAll('.stats dd')) {
    const label = metric.textContent;
    metric.setAttribute('aria-label', label);
    const digits = document.createElement('span');
    digits.setAttribute('aria-hidden', 'true');
    for (const token of label.split(/(\d+(?:\.\d+)?)/)) {
      if (!/^\d/.test(token)) { digits.append(token); continue; }
      const slot = document.createElement('span');
      const number = document.createElement('span');
      slot.className = 'count-slot';
      slot.dataset.end = token;
      slot.append(number);
      digits.append(slot);
      counters.push({ number, target: Number(token), decimals: (token.split('.')[1] || '').length });
    }
    metric.replaceChildren(digits);
  }
  const start = performance.now();
  function count(now) {
    const t = reduced.matches ? 1 : Math.min(1, Math.max(0, (now - start) / 750));
    const eased = 1 - (1 - t) ** 3;
    for (const { number, target, decimals } of counters) number.textContent = (target * eased).toFixed(decimals);
    if (t < 1) requestAnimationFrame(count);
  }
  count(start);
})();

// Share a direct link to the interactive comparison while keeping the tabs visible.
function openQualitative() {
  if (location.hash !== '#qualitative') return;
  document.querySelector('[data-analysis-tab="cases"]').click();
  document.querySelector('.analysis-bar').scrollIntoView({behavior:'instant'});
}
window.addEventListener('hashchange',openQualitative);
openQualitative();
