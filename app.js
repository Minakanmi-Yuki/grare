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

// Warm the stream before the player appears, without fetching it on unrelated sections.
(() => {
  const video = document.querySelector('#showcase-demo-video');
  if (!video) return;
  let visible = false;
  let userPaused = false;
  const warm = new IntersectionObserver(entries => {
    if (!entries.some(entry => entry.isIntersecting)) return;
    warm.disconnect();
    video.preload = 'auto';
  }, { rootMargin: navigator.connection?.saveData ? '0px' : '180px 0px 950px' });

  function sync() {
    if (!visible || document.hidden) video.pause();
    else if (!userPaused) video.play().catch(() => {});
  }
  video.addEventListener('pause', () => {
    if (visible && !document.hidden && !video.ended) userPaused = true;
  });
  video.addEventListener('play', () => { userPaused = false; });
  warm.observe(video);
  new IntersectionObserver(([entry]) => {
    // Start once the player is in view, pause only after it fully leaves.
    if (entry.isIntersecting && entry.intersectionRatio < 0.12) return;
    visible = entry.isIntersecting;
    sync();
  }, { threshold: [0, 0.12] }).observe(video);
  document.addEventListener('visibilitychange', sync);
})();

/* Scrollspy, Scroll Progress, Reveal */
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
    '#overview .abstract-card, #overview .compare-card, #demo .video-showcase, #method .paper-figure, .analysis-view, .keyframe-grid, #citation pre'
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
})();
