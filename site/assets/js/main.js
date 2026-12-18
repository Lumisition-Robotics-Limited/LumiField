/* LumiField Project Page Interactions:
   - Lazy-loaded muted looping robot videos
   - Scroll-driven + clickable 6-step pipeline stage
   - 5-mode pixel-aligned comparison slider
   - Tabbed & filterable gallery with dark-glass lightbox
   - Quickstart tab switcher & clipboard copy buttons
   - Sticky nav active-section observer */
(function () {
  'use strict';

  const MEDIA = window.MEDIA || {};
  const isZh = (document.documentElement.lang || '').toLowerCase().startsWith('zh');
  const reduce = window.matchMedia('(prefers-reduced-motion: reduce)').matches;
  const $ = (s, r) => (r || document).querySelector(s);
  const $$ = (s, r) => Array.from((r || document).querySelectorAll(s));
  const el = (tag, cls, text) => {
    const node = document.createElement(tag);
    if (cls) node.className = cls;
    if (text !== undefined) node.textContent = text;
    return node;
  };

  // ---- Lazy video playback for looping robot showcase cards
  const attachVideo = (v) => {
    if (v.dataset.src && !v.getAttribute('src')) {
      v.muted = true;
      v.src = v.dataset.src;
    }
  };
  const playVideo = (v) => {
    if (!reduce) {
      attachVideo(v);
      v.play().catch(() => {});
    }
  };
  const videoObs = new IntersectionObserver(
    (entries) => {
      entries.forEach((entry) => {
        if (entry.isIntersecting) playVideo(entry.target);
        else entry.target.pause();
      });
    },
    { rootMargin: '160px 0px' }
  );
  $$('video[data-src]').forEach((v) => videoObs.observe(v));

  // ---- Lightbox helper
  const lb = $('#lightbox');
  const openLb = (src, captionText) => {
    if (!lb) return;
    const img = $('img', lb);
    img.src = src;
    img.alt = captionText;
    $('.lb-caption', lb).textContent = captionText;
    lb.showModal();
  };
  const makeClickable = (node, handler) => {
    node.tabIndex = 0;
    node.setAttribute('role', 'button');
    node.addEventListener('click', handler);
    node.addEventListener('keydown', (e) => {
      if (e.key === 'Enter' || e.key === ' ') {
        e.preventDefault();
        handler();
      }
    });
  };

  if (lb) {
    $('.lb-close', lb).addEventListener('click', () => lb.close());
    lb.addEventListener('click', (e) => {
      if (e.target === lb) lb.close();
    });
    $$('[data-lightbox]').forEach((node) => {
      const img = node.tagName === 'IMG' ? node : $('img', node);
      if (!img) return;
      const cap = node.dataset.caption || img.alt || '';
      const fullSrc = node.dataset.full || img.currentSrc || img.src;
      makeClickable(node, () => openLb(fullSrc, cap));
    });
  }

  // ---- 6-step scroll-driven + clickable pipeline stage
  const stage = $('#stage');
  if (stage) {
    const slides = $$('.stage-slide', stage);
    const steps = $$('.step');
    const caption = $('#stage-caption');
    const dotsBox = $('#stage-dots');
    let current = null;

    if (dotsBox) {
      steps.forEach((s) => {
        const btn = el('button', '', '');
        btn.type = 'button';
        btn.setAttribute('aria-label', isZh ? `流程第 ${s.dataset.step} 步` : `Pipeline step ${s.dataset.step}`);
        btn.dataset.step = s.dataset.step;
        btn.addEventListener('click', () => showStep(s.dataset.step));
        dotsBox.append(btn);
      });
    }

    const showStep = (n) => {
      if (n === current) return;
      current = n;
      slides.forEach((img) => img.classList.toggle('on', img.dataset.step === n));
      steps.forEach((s) => s.classList.toggle('active', s.dataset.step === n));
      if (dotsBox) {
        $$('button', dotsBox).forEach((b) => b.classList.toggle('on', b.dataset.step === n));
      }
      const stepEl = steps.find((s) => s.dataset.step === n);
      if (caption && stepEl) {
        caption.textContent = '';
        caption.append(el('b', '', `${n} / ${steps.length}`), ` · ${$('h3', stepEl).textContent}`);
      }
    };

    const stepObs = new IntersectionObserver(
      (entries) => {
        entries.forEach((entry) => {
          if (entry.isIntersecting) showStep(entry.target.dataset.step);
        });
      },
      { rootMargin: '-42% 0px -42% 0px' }
    );
    steps.forEach((s) => {
      stepObs.observe(s);
      s.addEventListener('click', () => showStep(s.dataset.step));
    });
    slides.forEach((img) => {
      img.addEventListener('click', () => {
        if (img.classList.contains('on')) openLb(img.src, img.alt);
      });
    });
    showStep('1');
  }

  // ---- 5-mode interactive comparison slider
  const cmp = $('#compare-slider');
  if (cmp) {
    const COMPARE_MODES = isZh
      ? {
          fakedepth: {
            before: 'media/img/pipeline/fakedepth_rgb.webp',
            after: 'media/img/pipeline/fakedepth_collision.webp',
            left: 'RGB · Fake-Depth 高草视觉层',
            right: 'PhysX · 纯刚体碰撞层',
            caption: '0 px 机身对齐：视觉草丛完全消失，仅保留刚体地形、嵌入石与树干参与 PhysX 碰撞。',
            lightBg: false,
            coverImg: true,
          },
          envelopes: {
            before: 'media/img/pipeline/stage3_field_envelopes.webp',
            after: 'media/img/pipeline/stage4_full_pbr_t0.webp',
            left: '三维语义包络体',
            right: '写实 T0 装配世界',
            caption: '锁定 45° 等轴测视角：对比三维语义场包络体与最终装配的写实野外场景。',
            lightBg: false,
            coverImg: false,
          },
          contours: {
            before: 'media/img/pipeline/stage1_topo_contours.webp',
            after: 'media/img/pipeline/stage4_full_pbr_t0.webp',
            left: '1 m 激光雷达 DEM 等高线',
            right: 'T0 装配野外场景',
            caption: '从 1 m 激光雷达高程先验到多分支步道雕刻与全场景生态装配。',
            lightBg: false,
            coverImg: false,
          },
          clearance: {
            before: 'media/img/pipeline/clearance_reject.webp',
            after: 'media/img/pipeline/clearance_pass.webp',
            left: '检测到刚体入侵',
            right: '净空求解通过',
            caption: '扫掠走廊净空求解器：自动检测并迁移或剔除高于越障阈值的刚体障碍。',
            lightBg: true,
            coverImg: false,
          },
          mutation: {
            before: 'media/img/pipeline/stage4_full_pbr_t0.webp',
            after: 'media/img/pipeline/stage5_t1_mutated.webp',
            left: '常规 T0 场景',
            right: 'T1 动态变异事件',
            caption: 'T0→T1 动态变异：基底高程保持不变，注入倒木路障用于在线绕行重规划。',
            lightBg: false,
            coverImg: false,
          },
        }
      : {
          fakedepth: {
            before: 'media/img/pipeline/fakedepth_rgb.webp',
            after: 'media/img/pipeline/fakedepth_collision.webp',
            left: 'RGB · Fake-Depth Tall Grass',
            right: 'PhysX · Rigid Colliders Only',
            caption: '0 px chassis offset: visual foliage vanishes while rigid terrain, embedded rocks, and trunks stay in PhysX.',
            lightBg: false,
            coverImg: true,
          },
          envelopes: {
            before: 'media/img/pipeline/stage3_field_envelopes.webp',
            after: 'media/img/pipeline/stage4_full_pbr_t0.webp',
            left: 'Semantic Envelopes',
            right: 'Photoreal T0 World',
            caption: 'Locked 45° isometric view: semantic 3D envelopes vs. assembled photoreal outdoor scene.',
            lightBg: false,
            coverImg: false,
          },
          contours: {
            before: 'media/img/pipeline/stage1_topo_contours.webp',
            after: 'media/img/pipeline/stage4_full_pbr_t0.webp',
            left: '1 m LiDAR DEM Contours',
            right: 'Assembled T0 Scene',
            caption: 'From 1 m LiDAR elevation priors to carved multi-branch trails and biome ecology.',
            lightBg: false,
            coverImg: false,
          },
          clearance: {
            before: 'media/img/pipeline/clearance_reject.webp',
            after: 'media/img/pipeline/clearance_pass.webp',
            left: 'Intrusion Detected',
            right: 'Clearance Verified',
            caption: 'Swept-corridor clearance solver: rigid obstacles above step-over height are relocated or rejected.',
            lightBg: true,
            coverImg: false,
          },
          mutation: {
            before: 'media/img/pipeline/stage4_full_pbr_t0.webp',
            after: 'media/img/pipeline/stage5_t1_mutated.webp',
            left: 'Nominal T0 Scene',
            right: 'Mutated T1 Event',
            caption: 'Dynamic T0→T1 mutation: fallen-log blockage injected on bit-exact terrain for online replanning.',
            lightBg: false,
            coverImg: false,
          },
        };

    const range = $('input[type="range"]', cmp);
    const frame = $('.compare-frame', cmp);
    const imgAfter = $('#cmp-after');
    const imgBefore = $('#cmp-before');
    const labelL = $('#cmp-label-l');
    const labelR = $('#cmp-label-r');
    const caption = $('#cmp-caption');

    const updatePos = () => cmp.style.setProperty('--pos', `${range.value}%`);
    range.addEventListener('input', updatePos);
    updatePos();

    $$('#compare-modes button').forEach((btn) => {
      btn.addEventListener('click', () => {
        const cfg = COMPARE_MODES[btn.dataset.mode];
        if (!cfg) return;
        $$('#compare-modes button').forEach((b) => b.setAttribute('aria-pressed', String(b === btn)));
        imgBefore.src = cfg.before;
        imgBefore.alt = cfg.left;
        imgAfter.src = cfg.after;
        imgAfter.alt = cfg.right;
        labelL.textContent = cfg.left;
        labelR.textContent = cfg.right;
        caption.textContent = cfg.caption;
        frame.classList.toggle('light-bg', Boolean(cfg.lightBg));
        frame.classList.toggle('cover-img', Boolean(cfg.coverImg));
      });
    });
  }

  // ---- Interactive tabbed & filterable gallery
  const grid = $('#gallery-grid');
  const biomeFilters = $('#biome-filters');
  let activeTab = 'biomes';
  let biomeView = 'slabs';

  const buildCard = (item, cls, title, meta) => {
    const fig = el('figure', `gcard ${cls}`);
    const img = el('img');
    img.decoding = 'async';
    img.src = item.thumb;
    img.alt = meta ? `${title} — ${meta}` : title;
    const cap = el('figcaption');
    cap.append(el('span', '', title));
    if (meta) cap.append(el('span', 'dim', meta));
    fig.append(img, cap);
    makeClickable(fig, () => openLb(item.src, meta ? `${title} · ${meta}` : title));
    return fig;
  };

  const renderGallery = () => {
    if (!grid) return;
    grid.textContent = '';
    if (biomeFilters) biomeFilters.hidden = activeTab !== 'biomes';
    grid.classList.toggle('cols-4', activeTab === 'assets');

    const pick = (item, key) => (isZh && item[`${key}_zh`]) || item[key];
    if (activeTab === 'biomes') {
      if (biomeView === 'slabs') {
        (MEDIA.biomes || []).forEach((b) => grid.append(buildCard(b, 'contain', pick(b, 'label'), pick(b, 'tag'))));
      } else if (biomeView === 'vistas') {
        (MEDIA.vistas || []).forEach((v) => grid.append(buildCard(v, '', pick(v, 'label'), pick(v, 'tag'))));
      } else {
        (MEDIA.dems || []).forEach((d) => grid.append(buildCard(d, 'dem', pick(d, 'label'), pick(d, 'tag'))));
      }
    } else if (activeTab === 'hazards') {
      (MEDIA.hazards || []).forEach((h) => grid.append(buildCard(h, '', pick(h, 'label'), pick(h, 'tag'))));
    } else if (activeTab === 'assets') {
      (MEDIA.assets || []).forEach((a) => grid.append(buildCard(a, 'asset', pick(a, 'label'), pick(a, 'meta'))));
    } else if (activeTab === 'v01') {
      (MEDIA.v01 || []).forEach((o) => grid.append(buildCard(o, '', pick(o, 'label'), pick(o, 'meta'))));
    }
  };

  $$('#gallery-tabs button').forEach((btn) => {
    btn.addEventListener('click', () => {
      $$('#gallery-tabs button').forEach((b) => b.setAttribute('aria-selected', String(b === btn)));
      activeTab = btn.dataset.tab;
      renderGallery();
    });
  });

  if (biomeFilters) {
    $$('button', biomeFilters).forEach((btn) => {
      btn.addEventListener('click', () => {
        $$('button', biomeFilters).forEach((b) => b.setAttribute('aria-pressed', String(b === btn)));
        biomeView = btn.dataset.view;
        renderGallery();
      });
    });
  }
  renderGallery();

  // ---- Quickstart code tabs
  $$('#code-tabs button').forEach((btn) => {
    btn.addEventListener('click', () => {
      const target = btn.dataset.panel;
      $$('#code-tabs button').forEach((b) => b.setAttribute('aria-selected', String(b === btn)));
      $$('[data-code-panel]').forEach((p) => {
        p.hidden = p.dataset.codePanel !== target;
      });
    });
  });

  // ---- Clipboard copy with fallback for file:// previews
  $$('[data-copy]').forEach((btn) => {
    btn.addEventListener('click', async () => {
      const node = $(`#${btn.dataset.copy}`);
      if (!node) return;
      try {
        await navigator.clipboard.writeText(node.textContent);
      } catch (err) {
        const range = document.createRange();
        range.selectNodeContents(node);
        const sel = window.getSelection();
        sel.removeAllRanges();
        sel.addRange(range);
        document.execCommand('copy');
        sel.removeAllRanges();
      }
      const origLabel = btn.dataset.origLabel || btn.textContent;
      btn.dataset.origLabel = origLabel;
      btn.textContent = isZh ? '已复制' : 'Copied';
      btn.classList.add('done');
      setTimeout(() => {
        btn.textContent = origLabel;
        btn.classList.remove('done');
      }, 1600);
    });
  });

  // ---- Sticky nav active section highlight
  const navLinks = $$('.nav-sections a[href^="#"]');
  const navObs = new IntersectionObserver(
    (entries) => {
      entries.forEach((entry) => {
        if (entry.isIntersecting) {
          navLinks.forEach((a) => a.classList.toggle('active', a.getAttribute('href') === `#${entry.target.id}`));
        }
      });
    },
    { rootMargin: '-38% 0px -54% 0px' }
  );
  navLinks.forEach((a) => {
    const sec = $(a.getAttribute('href'));
    if (sec) navObs.observe(sec);
  });
})();
