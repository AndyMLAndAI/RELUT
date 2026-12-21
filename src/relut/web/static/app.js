(() => {
  "use strict";

  // Repository URL (all CTAs route here)
  const GITHUB_URL = "https://github.com/AndyMLAndAI/RELUT";
  const prefersReduced = window.matchMedia("(prefers-reduced-motion: reduce)").matches;

  document.querySelectorAll("[data-github-link]").forEach((a) => {
    a.setAttribute("href", GITHUB_URL);
  });

  // Authentic Apple Log 2 -> SF_Golden_Test.cube color mappings (27 swatches)
  const LUT_SWATCHES = [
    { name: "Deep Ink", inHex: "#242429", outHex: "#24272A", delta: 0.7 },
    { name: "Brick Shade", inHex: "#572926", outHex: "#523127", delta: 1.8 },
    { name: "Amber Clay", inHex: "#85472E", outHex: "#7F4E30", delta: 1.9 },
    { name: "Pine Shadow", inHex: "#2E4C33", outHex: "#334B39", delta: 1.7 },
    { name: "Alamo Olive", inHex: "#4C7042", outHex: "#536A4C", delta: 2.8 },
    { name: "Moss Light", inHex: "#708F57", outHex: "#768763", delta: 3.3 },
    { name: "Harbor Slate", inHex: "#2E425C", outHex: "#2E4A58", delta: 1.5 },
    { name: "Dusk Blue", inHex: "#47668A", outHex: "#467182", delta: 2.6 },
    { name: "Bay Mist", inHex: "#85A3B8", outHex: "#83ACB1", delta: 2.2 },
    { name: "Crimson Roof", inHex: "#9E3833", outHex: "#8F4A32", delta: 4.4 },
    { name: "Terracotta", inHex: "#B86642", outHex: "#AC7240", delta: 3.3 },
    { name: "Golden Sand", inHex: "#C79E66", outHex: "#C1A16B", delta: 1.7 },
    { name: "Skin Warm", inHex: "#AD8061", outHex: "#A68662", delta: 2.1 },
    { name: "Fog Gray", inHex: "#7A7A78", outHex: "#788078", delta: 1.0 },
    { name: "Warm Paper", inHex: "#C2BDB0", outHex: "#BDC4B1", delta: 1.7 },
    { name: "Teal Tide", inHex: "#387A7A", outHex: "#41797C", delta: 1.6 },
    { name: "Sky Haze", inHex: "#75ADC7", outHex: "#76B5C2", delta: 1.7 },
    { name: "Bright Sky", inHex: "#ADCCDB", outHex: "#ABD4D7", delta: 2.0 },
    { name: "Rose Trim", inHex: "#A36B70", outHex: "#957B6B", delta: 4.5 },
    { name: "Coral Blush", inHex: "#C78A7A", outHex: "#BA9677", delta: 3.7 },
    { name: "Sunset Peach", inHex: "#DBB28F", outHex: "#D2BA91", delta: 2.4 },
    { name: "Sage Leaf", inHex: "#668A70", outHex: "#6C8677", delta: 2.1 },
    { name: "Plum Dusk", inHex: "#614261", outHex: "#575259", delta: 4.4 },
    { name: "Violet Cloud", inHex: "#8A7094", outHex: "#7E8388", delta: 5.6 },
    { name: "Sunlit Stone", inHex: "#DBD1BD", outHex: "#D5D7BF", delta: 1.9 },
    { name: "Pure Cloud", inHex: "#EBEBE6", outHex: "#E4F0E5", delta: 1.6 },
    { name: "Night Cobalt", inHex: "#293352", outHex: "#283C4D", delta: 1.9 },
  ];

  const SCENES = {
    greens: {
      title: "Alamo Square Greens",
      meta: "Frame 647 • 12.4% green pixels • 98.58% match",
      graded: "/static/assets/greens_graded.jpg",
      log: "/static/assets/greens_log.jpg",
      final: "/static/assets/greens_final.jpg",
    },
    palace: {
      title: "Palace of Fine Arts",
      meta: "Frame 485 • skin protected • 99.38% match",
      graded: "/static/assets/palace_graded.jpg",
      log: "/static/assets/palace_log.jpg",
      final: "/static/assets/palace_final.jpg",
    },
    hero: {
      title: "Golden Street",
      meta: "Frame 162 • neutral grays held • 98.99% match",
      graded: "/static/assets/hero_graded.jpg",
      log: "/static/assets/hero_log.jpg",
      final: "/static/assets/hero_final.jpg",
    },
    rotunda: {
      title: "Rotunda Shadows",
      meta: "Frame 404 • shadow clip 24.8% -> 8.2%",
      graded: "/static/assets/rotunda_graded.jpg",
      log: "/static/assets/rotunda_log.jpg",
      final: "/static/assets/rotunda_final.jpg",
    },
  };

  const STAGES = [
    {
      glyph: "L",
      title: "Blind Log reconstruction",
      body: "Rebuilds the camera Log signal behind your graded export using curve & gamut inversion with C1 highlight shoulder expansion. Tested at 97.46% average accuracy on local Apple Log 2 RAW footage.",
      chips: ["APPLE_LOG_2", "BT.2020", "REC.709", "1.5S 4K SEEK"],
    },
    {
      glyph: "S",
      title: "Regularized 33×33×3 solver",
      body: "Samples clean frames across the shot, compares reconstructed Log against the graded frames, and solves a smooth tetrahedral .cube in standard Resolve & FFmpeg [B, G, R] order.",
      chips: ["33x33x3 .CUBE", "TETRAHEDRAL", "20 FRAMES", "LOCAL CPU"],
    },
    {
      glyph: "P",
      title: "MCP rare-color polish loop",
      body: "Your AI agent hunts down the clearest frame containing sparse greens or reds, measures exact HSV/RGB error, applies a damped edit, and auto-reverts anything that lowers fidelity or cohesion.",
      chips: ["14 MCP TOOLS", "KEEP / REVERT", "SKIN SAFE", "CACHE.NPZ"],
    },
  ];

  const PROFILES = {
    apple_log_2: {
      gamut: "Apple Wide Gamut",
      target: "iPhone 17 Pro Log 2",
      flag: "--profile apple_log_2",
      notes: "C1 highlight shoulder expansion with 97.46% average Stage 1 Log inversion on local RAW.",
    },
    apple_log: {
      gamut: "ITU-R BT.2020",
      target: "iPhone 15 / 16 Pro Log",
      flag: "--profile apple_log",
      notes: "Uses the same Apple Log transfer curve mapped directly into BT.2020 primaries.",
    },
    rec709: {
      gamut: "Rec.709 (Display)",
      target: "Standard graded footage",
      flag: "--profile rec709",
      notes: "Outputs a Rec.709-to-Rec.709 creative look LUT to drop straight onto normal footage instead of Log.",
    },
  };

  const INSTALL_CLIENTS = {
    antigravity: {
      label: "Antigravity",
      cmd: "python scripts/setup_relut.py",
      hint: "Registers ~/.gemini/antigravity/mcp_config.json and installs the relut skill. Reload once after running.",
    },
    claude: {
      label: "Claude Code",
      cmd: "python scripts/setup_relut.py",
      hint: "Updates ~/.claude.json (with .bak backup) and copies skills/relut/ into ~/.claude/skills/relut.",
    },
    cursor: {
      label: "Cursor",
      cmd: "python scripts/setup_relut.py --mcp-config ~/.cursor/mcp.json",
      hint: "Adds the relut stdio MCP entry and installs the skill cleanly inside ~/.cursor/skills/relut.",
    },
    cli: {
      label: "Manual CLI",
      cmd: "relut trace graded.mp4 --profile apple_log_2 --out look.cube",
      hint: "No agent needed — runs directly on CPU with Python 3.11+ and FFmpeg.",
    },
  };

  // -------------------------------------------------------------------------
  // 1. Staggered board entrance
  // -------------------------------------------------------------------------
  const tiles = Array.from(document.querySelectorAll(".tile"));
  tiles.forEach((tile, idx) => {
    const delay = prefersReduced ? 0 : 70 + idx * 55;
    setTimeout(() => tile.classList.add("is-entered"), delay);
  });

  // -------------------------------------------------------------------------
  // 2. Pointer-following badge (native cursor remains visible for a11y)
  // -------------------------------------------------------------------------
  const pointerTag = document.getElementById("pointerTag");
  if (pointerTag && window.matchMedia("(hover: hover) and (pointer: fine)").matches && !prefersReduced) {
    let tx = -999, ty = -999, px = -999, py = -999, visible = false;
    window.addEventListener("pointermove", (e) => {
      tx = e.clientX + 16;
      ty = e.clientY + 16;
      const target = e.target.closest("[data-cursor-label]");
      if (target) {
        const isOpenTile = target.classList.contains("is-open");
        const label = isOpenTile ? "" : target.getAttribute("data-cursor-label");
        if (label) {
          pointerTag.textContent = label;
          visible = true;
          pointerTag.classList.add("is-on");
          return;
        }
      }
      visible = false;
      pointerTag.classList.remove("is-on");
    }, { passive: true });

    document.addEventListener("pointerleave", () => {
      visible = false;
      pointerTag.classList.remove("is-on");
    });

    const tick = () => {
      if (visible) {
        px += (tx - px) * 0.25;
        py += (ty - py) * 0.25;
        pointerTag.style.transform = `translate3d(${px.toFixed(1)}px, ${py.toFixed(1)}px, 0)`;
      }
      requestAnimationFrame(tick);
    };
    requestAnimationFrame(tick);
  }

  // -------------------------------------------------------------------------
  // 3. Sliding spring segmented control helper
  // -------------------------------------------------------------------------
  const segSyncers = [];
  function wireSegmented(groupId, onSelect) {
    const group = document.getElementById(groupId);
    if (!group) return;
    const thumb = group.querySelector(".seg-thumb");
    const btns = Array.from(group.querySelectorAll(".seg-btn"));

    const moveThumb = (activeBtn) => {
      if (!thumb || !activeBtn) return;
      const gRect = group.getBoundingClientRect();
      const bRect = activeBtn.getBoundingClientRect();
      if (bRect.width === 0) return;
      thumb.style.width = `${bRect.width}px`;
      thumb.style.transform = `translateX(${bRect.left - gRect.left - 3}px)`;
    };

    const sync = () => {
      const current = btns.find((b) => b.getAttribute("aria-pressed") === "true") || btns[0];
      moveThumb(current);
    };
    segSyncers.push(sync);

    btns.forEach((btn) => {
      btn.addEventListener("click", () => {
        btns.forEach((b) => b.setAttribute("aria-pressed", String(b === btn)));
        moveThumb(btn);
        onSelect(btn);
      });
    });

    requestAnimationFrame(sync);
  }
  window.addEventListener("resize", () => segSyncers.forEach((fn) => fn()));

  // -------------------------------------------------------------------------
  // 4. 6-Tile Expand / Collapse / Keyboard Nav / Hash Sync
  // -------------------------------------------------------------------------
  const board = document.getElementById("board");
  const stageBar = document.getElementById("stageBar");
  const stageCount = document.getElementById("stageCount");
  const prevTileBtn = document.getElementById("prevTileBtn");
  const nextTileBtn = document.getElementById("nextTileBtn");
  const closeTileBtn = document.getElementById("closeTileBtn");
  const brandHomeBtn = document.getElementById("brandHomeBtn");
  const panelJumpLabel = document.getElementById("panelJumpLabel");

  const TILE_NAMES = ["01 MANIFESTO", "02 FRAMES", "03 PIPELINE", "04 PROOF", "05 FORMATS", "06 GITHUB"];
  let activeTile = null;
  let maniSweptOnce = false;

  function openTile(index, updateHash = true) {
    const idx = ((index % 6) + 6) % 6;
    activeTile = idx;
    board.setAttribute("data-active", String(idx));
    stageBar.setAttribute("aria-hidden", "false");
    stageCount.textContent = `0${idx + 1} / 06`;
    panelJumpLabel.textContent = TILE_NAMES[idx];

    tiles.forEach((t, i) => {
      const open = i === idx;
      t.classList.toggle("is-open", open);
      const exp = t.querySelector(".tile-expanded");
      if (exp) exp.setAttribute("aria-hidden", String(!open));
      if (open) {
        const scroller = t.querySelector(".exp-scroll");
        if (scroller) scroller.scrollTop = 0;
      }
    });

    if (updateHash) {
      history.replaceState(null, "", `#0${idx + 1}`);
    }

    // Re-sync segmented thumbs after tile becomes visible
    requestAnimationFrame(() => {
      segSyncers.forEach((fn) => fn());
      if (idx === 2) resizeCubeCanvas();
    });

    // Play kinetic word sweep on Manifesto open
    if (idx === 0 && !maniSweptOnce && !prefersReduced) {
      maniSweptOnce = true;
      const words = Array.from(document.querySelectorAll("#maniBlock .gc-word"));
      words.forEach((w, wi) => {
        setTimeout(() => {
          w.classList.add("gc-swept");
          setTimeout(() => w.classList.remove("gc-swept"), 420);
        }, 120 + wi * 70);
      });
    }
  }

  function closeTile(updateHash = true) {
    activeTile = null;
    board.setAttribute("data-active", "none");
    stageBar.setAttribute("aria-hidden", "true");
    panelJumpLabel.textContent = "INDEX [06]";
    tiles.forEach((t) => {
      t.classList.remove("is-open");
      const exp = t.querySelector(".tile-expanded");
      if (exp) exp.setAttribute("aria-hidden", "true");
    });
    if (updateHash) {
      history.replaceState(null, "", window.location.pathname);
    }
  }

  tiles.forEach((tile, idx) => {
    tile.addEventListener("click", (e) => {
      if (tile.classList.contains("is-open")) return;
      if (e.target.closest("a, button") && !e.target.closest("[data-open-tile]")) return;
      openTile(idx);
    });
    tile.addEventListener("keydown", (e) => {
      if (tile.classList.contains("is-open")) return;
      if (e.key === "Enter" || e.key === " ") {
        e.preventDefault();
        openTile(idx);
      }
    });
  });

  document.querySelectorAll("[data-open-tile]").forEach((btn) => {
    btn.addEventListener("click", (e) => {
      e.stopPropagation();
      openTile(Number(btn.getAttribute("data-open-tile")));
    });
  });

  prevTileBtn.addEventListener("click", () => {
    if (activeTile !== null) openTile(activeTile - 1);
  });
  nextTileBtn.addEventListener("click", () => {
    if (activeTile !== null) openTile(activeTile + 1);
  });
  closeTileBtn.addEventListener("click", () => closeTile());
  brandHomeBtn.addEventListener("click", () => closeTile());

  document.addEventListener("keydown", (e) => {
    const tag = (e.target && e.target.tagName) || "";
    if (tag === "INPUT" || tag === "TEXTAREA" || document.getElementById("lookModal")?.open) return;
    if (activeTile !== null) {
      if (e.key === "Escape") closeTile();
      if (e.key === "ArrowRight") openTile(activeTile + 1);
      if (e.key === "ArrowLeft") openTile(activeTile - 1);
    }
  });

  // Restore hash deep link on load
  const initialHash = window.location.hash.match(/^#0?([1-6])$/);
  if (initialHash) {
    openTile(Number(initialHash[1]) - 1, false);
  }

  // -------------------------------------------------------------------------
  // 5. Top bar Jump Dropdown + Mono/Color Mode Toggle
  // -------------------------------------------------------------------------
  const jumpTrigger = document.getElementById("panelJumpTrigger");
  const jumpMenu = document.getElementById("panelJumpMenu");
  const jumpItems = Array.from(jumpMenu.querySelectorAll(".dd-item"));

  const setJumpOpen = (open) => {
    jumpTrigger.setAttribute("aria-expanded", String(open));
    jumpMenu.classList.toggle("is-open", open);
    if (open) {
      const target = jumpItems[activeTile ?? 0];
      target?.focus();
    }
  };
  jumpTrigger.addEventListener("click", () => {
    setJumpOpen(jumpTrigger.getAttribute("aria-expanded") !== "true");
  });
  jumpItems.forEach((item, i) => {
    item.addEventListener("click", () => {
      setJumpOpen(false);
      openTile(Number(item.getAttribute("data-jump-tile")));
    });
    item.addEventListener("keydown", (e) => {
      if (e.key === "ArrowDown") {
        e.preventDefault();
        jumpItems[(i + 1) % jumpItems.length].focus();
      } else if (e.key === "ArrowUp") {
        e.preventDefault();
        jumpItems[(i - 1 + jumpItems.length) % jumpItems.length].focus();
      } else if (e.key === "Escape") {
        setJumpOpen(false);
        jumpTrigger.focus();
      }
    });
  });
  document.addEventListener("click", (e) => {
    if (!e.target.closest("[data-dropdown]")) setJumpOpen(false);
  });

  const monoToggle = document.getElementById("monoToggle");
  const monoLabel = document.getElementById("monoLabel");
  monoToggle.addEventListener("click", () => {
    const isMono = document.body.classList.toggle("is-mono");
    monoToggle.setAttribute("aria-pressed", String(isMono));
    monoLabel.textContent = isMono ? "COLOR" : "MONO";
  });

  // -------------------------------------------------------------------------
  // 6. Tile 02 — Subtle backdrop cycle + Wipe Comparator + Decoded Crossfade
  // -------------------------------------------------------------------------
  const previewImgs = Array.from(document.querySelectorAll(".tile-preview-strip img"));
  if (previewImgs.length > 1 && !prefersReduced) {
    let pIdx = 0;
    setInterval(() => {
      if (activeTile === 1) return;
      previewImgs[pIdx].classList.remove("is-active");
      pIdx = (pIdx + 1) % previewImgs.length;
      previewImgs[pIdx].classList.add("is-active");
    }, 3600);
  }

  async function crossfadeImage(containerEl, imgEl, nextSrc, nextAlt) {
    if (!imgEl || imgEl.getAttribute("src") === nextSrc) return;
    if (prefersReduced) {
      imgEl.src = nextSrc;
      imgEl.alt = nextAlt;
      return;
    }
    const oldCopy = imgEl.cloneNode(false);
    oldCopy.removeAttribute("id");
    oldCopy.className = "film-fade-copy";
    oldCopy.setAttribute("aria-hidden", "true");
    containerEl.appendChild(oldCopy);

    const pre = new Image();
    pre.src = nextSrc;
    try { await pre.decode(); } catch { /* ignore */ }
    imgEl.src = nextSrc;
    imgEl.alt = nextAlt;

    requestAnimationFrame(() => {
      oldCopy.classList.add("is-fading");
      setTimeout(() => oldCopy.remove(), 260);
    });
  }

  let curScene = "greens";
  let curMode = "final";
  const leftWrap = document.getElementById("heroLeftWrap");
  const rightWrap = document.getElementById("heroRightWrap");
  const leftImg = document.getElementById("heroLeftImg");
  const rightImg = document.getElementById("heroRightImg");
  const rightTag = document.getElementById("heroRightTag");
  const heroMeta = document.getElementById("heroMeta");
  const heroRange = document.getElementById("heroRange");
  const heroHandle = document.getElementById("heroHandle");
  const heroFrame = document.getElementById("heroCompFrame");

  function updateComparator() {
    const s = SCENES[curScene];
    heroMeta.textContent = s.meta;
    rightTag.textContent = curMode === "log" ? "RECONSTRUCTED LOG" : "SF_GOLDEN_TEST.CUBE";
    crossfadeImage(leftWrap, leftImg, s.graded, `Original graded ${s.title}`);
    crossfadeImage(rightWrap, rightImg, curMode === "log" ? s.log : s.final, `${s.title} ${curMode}`);
  }
  function setSplit(pct) {
    const v = Math.max(0, Math.min(100, pct));
    rightWrap.style.clipPath = `inset(0 0 0 ${v}%)`;
    heroHandle.style.left = `${v}%`;
    heroRange.value = String(Math.round(v));
  }
  heroRange.addEventListener("input", () => setSplit(Number(heroRange.value)));

  // Pointer-cancel-safe drag anywhere inside frame
  let dragging = false;
  const splitFromEvent = (e) => {
    const rect = heroFrame.getBoundingClientRect();
    setSplit(((e.clientX - rect.left) / rect.width) * 100);
  };
  heroFrame.addEventListener("pointerdown", (e) => {
    dragging = true;
    heroFrame.setPointerCapture?.(e.pointerId);
    splitFromEvent(e);
  });
  heroFrame.addEventListener("pointermove", (e) => {
    if (dragging) splitFromEvent(e);
  });
  const endDrag = () => { dragging = false; };
  heroFrame.addEventListener("pointerup", endDrag);
  heroFrame.addEventListener("pointercancel", endDrag);
  heroFrame.addEventListener("lostpointercapture", endDrag);

  wireSegmented("sceneSeg", (btn) => {
    curScene = btn.getAttribute("data-scene");
    updateComparator();
  });
  wireSegmented("modeSeg", (btn) => {
    curMode = btn.getAttribute("data-mode");
    updateComparator();
  });
  updateComparator();
  setSplit(50);

  // Side-by-side frame zoom modal
  const modal = document.getElementById("lookModal");
  const modalTitle = document.getElementById("lookModalTitle");
  const modalGraded = document.getElementById("lookModalGraded");
  const modalFinal = document.getElementById("lookModalFinal");
  document.querySelectorAll("[data-open-look]").forEach((btn) => {
    btn.addEventListener("click", () => {
      const s = SCENES[btn.getAttribute("data-open-look")];
      modalTitle.textContent = `${s.title} — ${s.meta}`;
      modalGraded.src = s.graded;
      modalGraded.alt = `Original graded ${s.title}`;
      modalFinal.src = s.final;
      modalFinal.alt = `Re-graded ${s.title}`;
      modal.showModal();
    });
  });
  document.getElementById("lookModalClose").addEventListener("click", () => modal.close());
  modal.addEventListener("click", (e) => {
    if (e.target === modal) modal.close();
  });

  // -------------------------------------------------------------------------
  // 7. Tile 03 — Pipeline Stage Switcher + Interactive 3D .cube Lattice Canvas
  // -------------------------------------------------------------------------
  const pipeGiant = document.getElementById("pipeGiant");
  const pipeTitle = document.getElementById("pipeTitle");
  const pipeBody = document.getElementById("pipeBody");
  const pipeChips = document.getElementById("pipeChips");
  let activeStageIdx = 0;

  wireSegmented("stageSeg", (btn) => {
    activeStageIdx = Number(btn.getAttribute("data-stage"));
    const st = STAGES[activeStageIdx];
    pipeGiant.textContent = st.glyph;
    pipeTitle.textContent = st.title;
    pipeBody.textContent = st.body;
    pipeChips.innerHTML = st.chips.map((c) => `<span>${c}</span>`).join("");
  });

  const cubeCanvas = document.getElementById("cubeCanvas");
  const cubeCtx = cubeCanvas?.getContext("2d");
  let rotY = 0.65, rotX = 0.42, targetRotY = 0.65, targetRotX = 0.42;

  function resizeCubeCanvas() {
    if (!cubeCanvas || !cubeCtx) return;
    const dpr = Math.min(window.devicePixelRatio || 1, 2);
    const rect = cubeCanvas.getBoundingClientRect();
    if (rect.width === 0 || rect.height === 0) return;
    cubeCanvas.width = Math.round(rect.width * dpr);
    cubeCanvas.height = Math.round(rect.height * dpr);
    cubeCtx.setTransform(dpr, 0, 0, dpr, 0, 0);
  }
  window.addEventListener("resize", resizeCubeCanvas);

  cubeCanvas?.parentElement?.addEventListener("pointermove", (e) => {
    const r = cubeCanvas.getBoundingClientRect();
    targetRotY = ((e.clientX - r.left) / r.width - 0.5) * 2.2;
    targetRotX = ((e.clientY - r.top) / r.height - 0.5) * 1.4;
  });

  // Precompute 4x4x4 lattice points representing the 33x33x3 LUT grid
  const cubePts = [];
  for (let x = 0; x < 4; x++) {
    for (let y = 0; y < 4; y++) {
      for (let z = 0; z < 4; z++) {
        cubePts.push({
          x: x / 3 - 0.5,
          y: y / 3 - 0.5,
          z: z / 3 - 0.5,
          r: Math.round((x / 3) * 255),
          g: Math.round((y / 3) * 255),
          b: Math.round((z / 3) * 255),
        });
      }
    }
  }

  function drawCube(ts) {
    if (cubeCanvas && cubeCtx && activeTile === 2) {
      const w = cubeCanvas.clientWidth;
      const h = cubeCanvas.clientHeight;
      if (w > 0 && h > 0) {
        if (cubeCanvas.width === 0) resizeCubeCanvas();
        if (!prefersReduced) {
          targetRotY += 0.0025;
        }
        rotY += (targetRotY - rotY) * 0.08;
        rotX += (targetRotX - rotX) * 0.08;

        const cosY = Math.cos(rotY), sinY = Math.sin(rotY);
        const cosX = Math.cos(rotX), sinX = Math.sin(rotX);
        const scale = Math.min(w, h) * 0.56;
        const cx = w / 2, cy = h / 2;
        const warp = activeStageIdx === 2 ? Math.sin(ts * 0.002) * 0.08 : activeStageIdx === 1 ? 0.05 : 0;

        cubeCtx.clearRect(0, 0, w, h);

        // Project points
        const proj = cubePts.map((p) => {
          let px = p.x + warp * p.y;
          let py = p.y - warp * p.z * 0.5;
          let pz = p.z;
          const x1 = px * cosY - pz * sinY;
          const z1 = px * sinY + pz * cosY;
          const y2 = py * cosX - z1 * sinX;
          const z2 = py * sinX + z1 * cosX;
          const depth = 2.6 / (2.6 + z2);
          return { sx: cx + x1 * scale * depth, sy: cy + y2 * scale * depth, z: z2, r: p.r, g: p.g, b: p.b, depth };
        });

        // Subtle outer bounding cube edges
        cubeCtx.strokeStyle = "rgba(255,255,255,0.18)";
        cubeCtx.lineWidth = 1;
        for (let i = 0; i < 64; i++) {
          const x = Math.floor(i / 16), y = Math.floor((i % 16) / 4), z = i % 4;
          if (x < 3 && (y === 0 || y === 3) && (z === 0 || z === 3)) {
            const j = (x + 1) * 16 + y * 4 + z;
            cubeCtx.beginPath(); cubeCtx.moveTo(proj[i].sx, proj[i].sy); cubeCtx.lineTo(proj[j].sx, proj[j].sy); cubeCtx.stroke();
          }
          if (y < 3 && (x === 0 || x === 3) && (z === 0 || z === 3)) {
            const j = x * 16 + (y + 1) * 4 + z;
            cubeCtx.beginPath(); cubeCtx.moveTo(proj[i].sx, proj[i].sy); cubeCtx.lineTo(proj[j].sx, proj[j].sy); cubeCtx.stroke();
          }
          if (z < 3 && (x === 0 || x === 3) && (y === 0 || y === 3)) {
            const j = x * 16 + y * 4 + (z + 1);
            cubeCtx.beginPath(); cubeCtx.moveTo(proj[i].sx, proj[i].sy); cubeCtx.lineTo(proj[j].sx, proj[j].sy); cubeCtx.stroke();
          }
        }

        // Sort back-to-front dots
        const mono = document.body.classList.contains("is-mono");
        proj.sort((a, b) => b.z - a.z).forEach((p) => {
          const sz = Math.max(3, 6.5 * p.depth);
          if (mono) {
            const lum = Math.round(0.299 * p.r + 0.587 * p.g + 0.114 * p.b);
            cubeCtx.fillStyle = `rgb(${lum},${lum},${lum})`;
          } else {
            cubeCtx.fillStyle = `rgb(${p.r},${p.g},${p.b})`;
          }
          cubeCtx.fillRect(p.sx - sz / 2, p.sy - sz / 2, sz, sz);
        });
      }
    }
    requestAnimationFrame(drawCube);
  }
  requestAnimationFrame(drawCube);

  // -------------------------------------------------------------------------
  // 8. Tile 04 — 27-Swatch Matrix + Mini Strip + Filterable Ledger
  // -------------------------------------------------------------------------
  const miniStrip = document.getElementById("miniSwatchStrip");
  LUT_SWATCHES.slice(3, 12).forEach((sw) => {
    const d = document.createElement("span");
    d.className = "mini-sw";
    d.style.background = `linear-gradient(90deg, ${sw.inHex} 50%, ${sw.outHex} 50%)`;
    miniStrip.appendChild(d);
  });

  const swatchGrid = document.getElementById("swatchGrid");
  const swatchInspector = document.getElementById("swatchInspector");
  let activeSwatchIdx = 4; // Alamo Olive

  function renderSwatchInspector(idx) {
    const sw = LUT_SWATCHES[idx];
    swatchInspector.innerHTML =
      `<strong>${sw.name}</strong>` +
      `<span class="sw-pair"><span class="sw-chip" style="background:${sw.inHex}"></span>${sw.inHex} &rarr; <span class="sw-chip" style="background:${sw.outHex}"></span>${sw.outHex}</span>` +
      `<span class="mono" style="font-size:12px;color:#CFCFCF;">&Delta;E ${sw.delta.toFixed(1)}</span>`;
  }

  LUT_SWATCHES.forEach((sw, idx) => {
    const btn = document.createElement("button");
    btn.type = "button";
    btn.className = "swatch-btn" + (idx === activeSwatchIdx ? " is-active" : "");
    btn.setAttribute("aria-label", `${sw.name}: ${sw.inHex} to ${sw.outHex}`);
    btn.innerHTML = `<span style="background:${sw.inHex}"></span><span style="background:${sw.outHex}"></span>`;
    const select = () => {
      activeSwatchIdx = idx;
      swatchGrid.querySelectorAll(".swatch-btn").forEach((b, bi) => b.classList.toggle("is-active", bi === idx));
      renderSwatchInspector(idx);
    };
    btn.addEventListener("mouseenter", select);
    btn.addEventListener("focus", select);
    btn.addEventListener("click", select);
    swatchGrid.appendChild(btn);
  });
  renderSwatchInspector(activeSwatchIdx);

  wireSegmented("ledgerSeg", (btn) => {
    const filter = btn.getAttribute("data-filter");
    document.querySelectorAll("#ledgerList .ledger-row").forEach((row) => {
      const show = filter === "all" || row.getAttribute("data-verdict") === filter;
      row.classList.toggle("is-hidden", !show);
    });
  });

  // -------------------------------------------------------------------------
  // 9. Tile 05 — Profile Spec Switcher + Smooth FAQ Accordion
  // -------------------------------------------------------------------------
  const specGamut = document.getElementById("specGamut");
  const specTarget = document.getElementById("specTarget");
  const specFlag = document.getElementById("specFlag");
  const specNotes = document.getElementById("specNotes");
  wireSegmented("profileSeg", (btn) => {
    const p = PROFILES[btn.getAttribute("data-profile")];
    specGamut.textContent = p.gamut;
    specTarget.textContent = p.target;
    specFlag.textContent = p.flag;
    specNotes.textContent = p.notes;
  });

  document.querySelectorAll(".faq-trigger").forEach((trig) => {
    trig.addEventListener("click", () => {
      const expanded = trig.getAttribute("aria-expanded") === "true";
      const target = document.getElementById(trig.getAttribute("aria-controls"));
      trig.setAttribute("aria-expanded", String(!expanded));
      target.classList.toggle("is-open", !expanded);
    });
  });

  // -------------------------------------------------------------------------
  // 10. Tile 06 — Custom Client Dropdown + Animated Checkmark Copy Button
  // -------------------------------------------------------------------------
  const csTrigger = document.getElementById("csTrigger");
  const csLabel = document.getElementById("csLabel");
  const csListbox = document.getElementById("csListbox");
  const csOptions = Array.from(csListbox.querySelectorAll(".cs-option"));
  const cmdText = document.getElementById("cmdText");
  const clientHint = document.getElementById("clientHint");
  const copyCmdBtn = document.getElementById("copyCmdBtn");
  const copyCmdIcon = document.getElementById("copyCmdIcon");
  const copyCmdText = document.getElementById("copyCmdText");

  const COPY_SVG = `<svg width="15" height="15" viewBox="0 0 16 16" fill="none"><rect x="5.5" y="5.5" width="7.5" height="7.5" stroke="currentColor" stroke-width="1.5"/><path d="M10.5 5.5V3.5H3V11H5.5" stroke="currentColor" stroke-width="1.5"/></svg>`;
  const CHECK_SVG = `<svg width="15" height="15" viewBox="0 0 16 16" fill="none"><path class="copy-check-path" d="M3 8.5L6.5 12L13 4.5" stroke="currentColor" stroke-width="2" stroke-linecap="square"/></svg>`;

  let selectedClient = "antigravity";

  function setClientOpen(open) {
    csTrigger.setAttribute("aria-expanded", String(open));
    csListbox.classList.toggle("is-open", open);
  }
  function pickClient(val) {
    selectedClient = val;
    const info = INSTALL_CLIENTS[val];
    csLabel.textContent = info.label;
    csOptions.forEach((o) => o.setAttribute("aria-selected", String(o.getAttribute("data-value") === val)));
    cmdText.classList.add("is-swapping");
    setTimeout(() => {
      cmdText.textContent = info.cmd;
      cmdText.classList.remove("is-swapping");
    }, 120);
    clientHint.textContent = info.hint;
    setClientOpen(false);
  }

  csTrigger.addEventListener("click", (e) => {
    e.stopPropagation();
    setClientOpen(csTrigger.getAttribute("aria-expanded") !== "true");
  });
  csTrigger.addEventListener("keydown", (e) => {
    const idx = csOptions.findIndex((o) => o.getAttribute("data-value") === selectedClient);
    if (e.key === "ArrowDown") {
      e.preventDefault();
      pickClient(csOptions[(idx + 1) % csOptions.length].getAttribute("data-value"));
    } else if (e.key === "ArrowUp") {
      e.preventDefault();
      pickClient(csOptions[(idx - 1 + csOptions.length) % csOptions.length].getAttribute("data-value"));
    } else if (e.key === "Escape") {
      setClientOpen(false);
    }
  });
  csOptions.forEach((opt) => {
    opt.addEventListener("click", (e) => {
      e.stopPropagation();
      pickClient(opt.getAttribute("data-value"));
      csTrigger.focus();
    });
  });
  document.addEventListener("click", (e) => {
    if (!e.target.closest("#clientSelect")) setClientOpen(false);
  });

  let copyTimer = null;
  copyCmdBtn.addEventListener("click", async () => {
    const cmd = INSTALL_CLIENTS[selectedClient].cmd;
    try {
      await navigator.clipboard.writeText(cmd);
    } catch {
      const ta = document.createElement("textarea");
      ta.value = cmd;
      document.body.appendChild(ta);
      ta.select();
      document.execCommand("copy");
      ta.remove();
    }
    copyCmdBtn.classList.add("is-copied");
    copyCmdIcon.innerHTML = CHECK_SVG;
    copyCmdText.textContent = "Copied";
    clearTimeout(copyTimer);
    copyTimer = setTimeout(() => {
      copyCmdBtn.classList.remove("is-copied");
      copyCmdIcon.innerHTML = COPY_SVG;
      copyCmdText.textContent = "Copy";
    }, 1800);
  });
})();
