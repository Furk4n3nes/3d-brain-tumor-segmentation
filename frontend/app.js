import * as THREE from "three";
import { OrbitControls } from "three/addons/controls/OrbitControls.js";
import { GLTFLoader } from "three/addons/loaders/GLTFLoader.js";
import { EffectComposer } from "three/addons/postprocessing/EffectComposer.js";
import { RenderPass } from "three/addons/postprocessing/RenderPass.js";
import { UnrealBloomPass } from "three/addons/postprocessing/UnrealBloomPass.js";
import { OutputPass } from "three/addons/postprocessing/OutputPass.js";

// Global State
const state = {
  currentSlide: 0,
  totalSlides: 9,
  presentationData: null,
  demoPatients: [],
  showAllEpochs: false,
  currentAnalysis: null,
  pulseEnabled: true,
  autoRotateEnabled: true,
  brainOpacity: 0.22,
  sliceAbortController: null,
  lossChartInstance: null,
  diceChartInstance: null,
  layers: {
    brain_shell: null,
    tumor_edema: null,
    tumor_core: null,
    tumor_enhancing: null,
  },
  materials: {
    brain: null,
    edema: null,
    core: null,
    enhancing: null,
  },
};

// ============================================================================
// Three.js 3D Studio Scene Setup (PRESERVED 100% INTACT)
// ============================================================================
const container = document.getElementById("three-canvas-container");
const scene = new THREE.Scene();

const camera = new THREE.PerspectiveCamera(42, 1, 0.05, 50);
const DEFAULT_CAM_POS = new THREE.Vector3(0.0, 0.35, 3.15);
camera.position.copy(DEFAULT_CAM_POS);

const renderer = new THREE.WebGLRenderer({
  antialias: true,
  alpha: true,
  powerPreference: "high-performance",
});
renderer.setPixelRatio(Math.min(window.devicePixelRatio || 1, 2));
renderer.toneMapping = THREE.ACESFilmicToneMapping;
renderer.toneMappingExposure = 1.1;
container.appendChild(renderer.domElement);

const composer = new EffectComposer(renderer);
const renderPass = new RenderPass(scene, camera);
composer.addPass(renderPass);

const bloomPass = new UnrealBloomPass(
  new THREE.Vector2(container.clientWidth || 800, container.clientHeight || 600),
  0.52,
  0.42,
  0.62
);
composer.addPass(bloomPass);

const outputPass = new OutputPass();
composer.addPass(outputPass);

const controls = new OrbitControls(camera, renderer.domElement);
controls.enableDamping = true;
controls.dampingFactor = 0.06;
controls.enablePan = false;
controls.minDistance = 1.4;
controls.maxDistance = 6.5;
controls.autoRotate = state.autoRotateEnabled;
controls.autoRotateSpeed = 1.15;

const ambientLight = new THREE.AmbientLight(0xdbeafe, 0.55);
scene.add(ambientLight);

const keyLight = new THREE.DirectionalLight(0xffffff, 1.35);
keyLight.position.set(3.5, 4.0, 3.5);
scene.add(keyLight);

const rimLightCool = new THREE.DirectionalLight(0x93c5fd, 1.15);
rimLightCool.position.set(-4.0, 2.2, -3.0);
scene.add(rimLightCool);

const rimLightWarm = new THREE.PointLight(0xffb703, 0.9, 10);
rimLightWarm.position.set(1.8, -2.2, 2.2);
scene.add(rimLightWarm);

const brainGroup = new THREE.Group();
brainGroup.rotation.x = -Math.PI / 2;
scene.add(brainGroup);

const gltfLoader = new GLTFLoader();

function resizeThree() {
  const width = container.clientWidth || 640;
  const height = container.clientHeight || 520;
  if (width <= 0 || height <= 0) return;
  camera.aspect = width / height;
  camera.updateProjectionMatrix();
  renderer.setSize(width, height);
  composer.setSize(width, height);
  bloomPass.setSize(width, height);
}

const resizeObserver = new ResizeObserver(() => resizeThree());
resizeObserver.observe(container);
resizeThree();

const clock = new THREE.Clock();
function animate() {
  requestAnimationFrame(animate);
  const t = clock.getElapsedTime();

  if (state.materials.enhancing) {
    if (state.pulseEnabled) {
      const wave = 0.5 + 0.5 * Math.sin(t * 2.6);
      state.materials.enhancing.emissiveIntensity = 0.6 + wave * 1.2;
    } else {
      state.materials.enhancing.emissiveIntensity = 1.0;
    }
  }

  if (state.materials.core) {
    if (state.pulseEnabled) {
      const wave = 0.5 + 0.5 * Math.sin(t * 2.6 - 0.8);
      state.materials.core.emissiveIntensity = 0.45 + wave * 0.35;
    } else {
      state.materials.core.emissiveIntensity = 0.55;
    }
  }

  controls.autoRotate = state.autoRotateEnabled;
  controls.update();
  composer.render();
}
animate();

function clearCurrentScene() {
  while (brainGroup.children.length > 0) {
    const child = brainGroup.children[0];
    child.traverse((obj) => {
      if (obj.isMesh) {
        if (obj.geometry) obj.geometry.dispose();
        if (obj.material) {
          if (Array.isArray(obj.material)) obj.material.forEach((m) => m.dispose());
          else obj.material.dispose();
        }
      }
    });
    brainGroup.remove(child);
  }
  state.layers = { brain_shell: null, tumor_edema: null, tumor_core: null, tumor_enhancing: null };
  state.materials = { brain: null, edema: null, core: null, enhancing: null };
}

function loadMeshGLB(meshUrl) {
  return new Promise((resolve, reject) => {
    gltfLoader.load(
      meshUrl,
      (gltf) => {
        clearCurrentScene();

        const brainMat = new THREE.MeshPhysicalMaterial({
          color: 0xcbd5e1,
          transparent: true,
          opacity: state.brainOpacity,
          roughness: 0.25,
          metalness: 0.05,
          clearcoat: 0.35,
          clearcoatRoughness: 0.2,
          depthWrite: false,
          side: THREE.DoubleSide,
        });

        const edemaMat = new THREE.MeshPhysicalMaterial({
          color: 0x10b981,
          emissive: 0x059669,
          emissiveIntensity: 0.28,
          transparent: true,
          opacity: 0.42,
          roughness: 0.32,
          metalness: 0.05,
          depthWrite: false,
          side: THREE.DoubleSide,
        });

        const coreMat = new THREE.MeshStandardMaterial({
          color: 0xef233c,
          emissive: 0x991b1b,
          emissiveIntensity: 0.55,
          roughness: 0.3,
          metalness: 0.1,
        });

        const enhancingMat = new THREE.MeshStandardMaterial({
          color: 0xffb703,
          emissive: 0xff6b00,
          emissiveIntensity: 1.2,
          roughness: 0.2,
          metalness: 0.15,
        });

        state.materials = { brain: brainMat, edema: edemaMat, core: coreMat, enhancing: enhancingMat };

        gltf.scene.traverse((obj) => {
          if (!obj.isMesh) return;
          if (obj.geometry) obj.geometry.computeVertexNormals();
          const name = (obj.name || obj.parent?.name || "").toLowerCase();

          if (name.includes("brain_shell")) {
            obj.material = brainMat;
            obj.renderOrder = 3;
            state.layers.brain_shell = obj;
          } else if (name.includes("tumor_edema")) {
            obj.material = edemaMat;
            obj.renderOrder = 2;
            state.layers.tumor_edema = obj;
          } else if (name.includes("tumor_core")) {
            obj.material = coreMat;
            obj.renderOrder = 1;
            state.layers.tumor_core = obj;
          } else if (name.includes("tumor_enhancing")) {
            obj.material = enhancingMat;
            obj.renderOrder = 0;
            state.layers.tumor_enhancing = obj;
          }
        });

        brainGroup.add(gltf.scene);
        syncLayerVisibility();
        resetCamera();
        document.getElementById("studio-empty").classList.add("hidden");
        resolve();
      },
      undefined,
      (err) => reject(err)
    );
  });
}

function syncLayerVisibility() {
  const map = [
    ["toggle-brain", "brain_shell"],
    ["toggle-edema", "tumor_edema"],
    ["toggle-core", "tumor_core"],
    ["toggle-enhancing", "tumor_enhancing"],
  ];
  for (const [inputId, layerKey] of map) {
    const el = document.getElementById(inputId);
    const mesh = state.layers[layerKey];
    if (mesh) mesh.visible = el.checked;
  }
}

function resetCamera() {
  camera.position.copy(DEFAULT_CAM_POS);
  controls.target.set(0, 0, 0);
  controls.update();
}

// ============================================================================
// 9-Slide Presentation Deck Engine
// ============================================================================
const slides = Array.from(document.querySelectorAll(".slide"));
state.totalSlides = slides.length;

function assignStaggerIndices() {
  slides.forEach((slide) => {
    slide.querySelectorAll(".stagger-item").forEach((el, idx) => {
      el.style.setProperty("--stagger-i", String(idx));
    });
  });
}

function buildSlideDotsAndOverview() {
  const dotsWrap = document.getElementById("slide-dots");
  const overviewGrid = document.getElementById("overview-grid");
  dotsWrap.innerHTML = "";
  overviewGrid.innerHTML = "";

  slides.forEach((slide, idx) => {
    const title = slide.dataset.title || `Slayt ${idx + 1}`;
    const cat = slide.dataset.category || "";
    const numStr = String(idx + 1).padStart(2, "0");

    const dot = document.createElement("button");
    dot.type = "button";
    dot.className = `slide-dot${idx === 0 ? " active" : ""}`;
    dot.dataset.tooltip = `${numStr}. ${title}`;
    dot.setAttribute("aria-label", `Slayt ${idx + 1}: ${title}`);
    dot.addEventListener("click", () => goToSlide(idx));
    dotsWrap.appendChild(dot);

    const ov = document.createElement("button");
    ov.type = "button";
    ov.className = `overview-item${idx === 0 ? " active" : ""}`;
    ov.dataset.slideIdx = String(idx);
    ov.innerHTML = `
      <span class="ov-num">SLAYT ${numStr}</span>
      <span class="ov-title">${title}</span>
      <span class="ov-cat">${cat}</span>
    `;
    ov.addEventListener("click", () => {
      toggleOverviewModal(false);
      goToSlide(idx);
    });
    overviewGrid.appendChild(ov);
  });
}

function goToSlide(index) {
  const target = Math.max(0, Math.min(index, state.totalSlides - 1));
  const prev = state.currentSlide;

  slides.forEach((slide, idx) => {
    slide.classList.remove("active", "exit-left");
    if (idx < target) slide.classList.add("exit-left");
    if (idx === target) {
      slide.classList.add("active");
      slide.scrollTop = 0;
    }
  });

  state.currentSlide = target;
  const activeSlide = slides[target];

  document.getElementById("topbar-category").textContent = activeSlide.dataset.category || "";
  document.getElementById("slide-counter").textContent =
    `${String(target + 1).padStart(2, "0")} / ${String(state.totalSlides).padStart(2, "0")}`;
  const pct = ((target + 1) / state.totalSlides) * 100;
  document.getElementById("deck-progress-fill").style.width = `${pct}%`;

  document.querySelectorAll(".nav-pill").forEach((pill) => {
    const [start, end] = (pill.dataset.range || "0-0").split("-").map(Number);
    pill.classList.toggle("active", target >= start && target <= end);
  });

  document.querySelectorAll(".slide-dot").forEach((dot, idx) => {
    dot.classList.toggle("active", idx === target);
  });
  document.querySelectorAll(".overview-item").forEach((ov, idx) => {
    ov.classList.toggle("active", idx === target);
  });
  document.getElementById("btn-prev-slide").disabled = target === 0;
  document.getElementById("btn-next-slide").disabled = target === state.totalSlides - 1;

  if (target === 5) {
    requestAnimationFrame(() => {
      if (state.lossChartInstance) state.lossChartInstance.resize();
      if (state.diceChartInstance) state.diceChartInstance.resize();
      window.dispatchEvent(new Event("resize"));
    });
  }

  if (target === 8) {
    requestAnimationFrame(() => {
      resizeThree();
      window.dispatchEvent(new Event("resize"));
      setTimeout(() => resizeThree(), 120);
    });
  }

  if (target === 0 && prev !== 0) {
    animateSlide1KPIs();
  }
}

function toggleOverviewModal(forceState) {
  const modal = document.getElementById("overview-modal");
  const shouldOpen = typeof forceState === "boolean" ? forceState : modal.classList.contains("hidden");
  modal.classList.toggle("hidden", !shouldOpen);
}

function toggleEpochModal(forceState) {
  const modal = document.getElementById("epoch-modal");
  const shouldOpen = typeof forceState === "boolean" ? forceState : modal.classList.contains("hidden");
  modal.classList.toggle("hidden", !shouldOpen);
}

function toggleBrowserFullscreen() {
  if (!document.fullscreenElement) {
    document.documentElement.requestFullscreen?.().catch(() => {});
  } else {
    document.exitFullscreen?.().catch(() => {});
  }
}

function isEditableOrRangeFocused() {
  const el = document.activeElement;
  if (!el) return false;
  const tag = el.tagName;
  return tag === "INPUT" || tag === "TEXTAREA" || tag === "SELECT" || el.isContentEditable;
}

function setupDeckNavigation() {
  assignStaggerIndices();
  buildSlideDotsAndOverview();

  document.getElementById("btn-prev-slide").addEventListener("click", () => goToSlide(state.currentSlide - 1));
  document.getElementById("btn-next-slide").addEventListener("click", () => goToSlide(state.currentSlide + 1));

  document.querySelectorAll("[data-goto]").forEach((btn) => {
    btn.addEventListener("click", () => goToSlide(Number(btn.dataset.goto)));
  });

  document.querySelectorAll("[data-inspect-patient]").forEach((btn) => {
    btn.addEventListener("click", () => {
      const pid = btn.dataset.inspectPatient;
      goToSlide(8);
      const demoBtn = document.querySelector(`.demo-btn[data-patient-id="${pid}"]`);
      runDemoPrediction(pid, demoBtn);
    });
  });

  document.getElementById("btn-overview-grid").addEventListener("click", () => toggleOverviewModal());
  document.getElementById("btn-close-overview").addEventListener("click", () => toggleOverviewModal(false));
  document.getElementById("overview-modal").addEventListener("click", (e) => {
    if (e.target.id === "overview-modal") toggleOverviewModal(false);
  });

  document.getElementById("btn-open-epoch-modal").addEventListener("click", () => toggleEpochModal(true));
  document.getElementById("btn-close-epoch-modal").addEventListener("click", () => toggleEpochModal(false));
  document.getElementById("epoch-modal").addEventListener("click", (e) => {
    if (e.target.id === "epoch-modal") toggleEpochModal(false);
  });

  document.getElementById("btn-browser-fullscreen").addEventListener("click", toggleBrowserFullscreen);

  document.addEventListener("keydown", (e) => {
    const overviewOpen = !document.getElementById("overview-modal").classList.contains("hidden");
    const epochOpen = !document.getElementById("epoch-modal").classList.contains("hidden");

    if (e.key === "Escape") {
      if (document.body.classList.contains("studio-fullscreen")) {
        document.body.classList.remove("studio-fullscreen");
        document.getElementById("btn-studio-fullscreen").textContent = "⛶ Tam Ekran";
        setTimeout(resizeThree, 60);
        return;
      }
      if (epochOpen) {
        toggleEpochModal(false);
        return;
      }
      toggleOverviewModal();
      return;
    }

    if (isEditableOrRangeFocused()) return;

    if (e.key === "g" || e.key === "G") {
      e.preventDefault();
      toggleOverviewModal();
      return;
    }

    if (e.key === "f" || e.key === "F") {
      e.preventDefault();
      toggleBrowserFullscreen();
      return;
    }

    if (overviewOpen || epochOpen) return;

    if (e.key === "ArrowRight" || e.key === "PageDown") {
      e.preventDefault();
      goToSlide(state.currentSlide + 1);
    } else if (e.key === "ArrowLeft" || e.key === "PageUp") {
      e.preventDefault();
      goToSlide(state.currentSlide - 1);
    } else if (e.key === "Home") {
      e.preventDefault();
      goToSlide(0);
    } else if (e.key === "End") {
      e.preventDefault();
      goToSlide(state.totalSlides - 1);
    }
  });
}

function animateSlide1KPIs() {
  const ids = ["kpi-mean-dice", "kpi-wt-dice", "kpi-tc-dice", "kpi-et-dice"];
  ids.forEach((id) => {
    const el = document.getElementById(id);
    if (!el) return;
    const target = parseFloat(el.dataset.target || el.textContent);
    if (Number.isNaN(target)) return;
    const duration = 650;
    const start = performance.now();
    const step = (now) => {
      const p = Math.min(1, (now - start) / duration);
      const eased = 1 - Math.pow(1 - p, 3);
      el.textContent = (target * eased).toFixed(4);
      if (p < 1) requestAnimationFrame(step);
      else el.textContent = target.toFixed(4);
    };
    requestAnimationFrame(step);
  });
}

// Slide 4: Interactive 5-Sequence Guide
const SEQUENCE_DATA = {
  flair: {
    badge: "BOS Baskılanmış Ödem Sekansı",
    title: "FLAIR (_flair.nii.gz)",
    target: "Birincil Hedef: WT (Ödem)",
    desc: "Beyin-omurilik sıvısı (BOS) baskılanmış T2 sekansıdır. Normal beyin sıvısı kararırken yalnızca tümör kaynaklı <strong>Ödem (ED)</strong> parlak kalır; <strong>Tüm Tümör (WT)</strong> sınırının belirlenmesinde birincil kaynaktır.",
    hl: [
      ["Parlak Görünen", "Tümör Çevresi Ödem (ED)"],
      ["Koyu Görünen", "Normal BOS / Ventriküller"],
      ["Klinik Rol", "Maksimum Lezyon Yayılımı"],
    ],
  },
  t1ce: {
    badge: "Gadolinyum Kontrastlı Sekans",
    title: "T1ce (_t1ce.nii.gz)",
    target: "Birincil Hedef: ET & NCR",
    desc: "Damar yolundan Gadolinyum kontrast maddesi verildikten sonra çekilen T1 görüntüsüdür. Kan-beyin bariyerinin bozulduğu <strong>Aktif Tümör (ET)</strong> halkasını parlak beyaz, içindeki damarsız <strong>Nekrotik Çekirdeği (NCR)</strong> ise koyu gösterir.",
    hl: [
      ["Parlak Görünen", "Aktif Tümör Çeperi (ET)"],
      ["Koyu Görünen", "Nekrotik Çekirdek (NCR)"],
      ["Klinik Rol", "Cerrahi Çekirdek Sınırı"],
    ],
  },
  t1: {
    badge: "Yüksek Çözünürlüklü Anatomik Harita",
    title: "T1 (_t1.nii.gz)",
    target: "Birincil Hedef: Yapısal Anatomi",
    desc: "Kontrastsız temel anatomik MR sekansıdır. Gri ve beyaz cevher sınırlarını en net şekilde gösterir; sıvılar koyu görünür. Beyindeki yapısal kitle etkisini ve orta hat kaymasını değerlendirmede referans görevi görür.",
    hl: [
      ["Parlak Görünen", "Beyaz Cevher & Yağ Dokusu"],
      ["Koyu Görünen", "BOS, Ödem & Kistik Alanlar"],
      ["Klinik Rol", "Anatomik Kitle Etkisi"],
    ],
  },
  t2: {
    badge: "Sıvı Hassas Sekans",
    title: "T2 (_t2.nii.gz)",
    target: "Birincil Hedef: Sıvı & Kaba Yayılım",
    desc: "Su içeriği yüksek tüm yapıları (ödem, kist, beyin-omurilik sıvısı) parlak göstererek lezyonun kaba yayılımını ve dokudaki sıvı artışını ortaya çıkarır. FLAIR ile birlikte ödemin doğrulanmasını güçlendirir.",
    hl: [
      ["Parlak Görünen", "Ödem, Kist ve BOS"],
      ["Koyu Görünen", "Sağlıklı Beyaz Cevher"],
      ["Klinik Rol", "Kaba Lezyon & Sıvı Haritası"],
    ],
  },
  seg: {
    badge: "Uzman Etiketi / Yapay Zekâ Çıktısı",
    title: "SEG (_seg.nii.gz)",
    target: "Sınıflar: 0 · 1 (NCR) · 2 (ED) · 4→3 (ET)",
    desc: "Her vokselin tümör alt bölge sınıfını tutan 3B segmentasyon maskesidir. Eğitimde nöroradyolog cevabı (Ground Truth) olarak kullanılır; canlı tahminde ise <strong>modele verilmez</strong>, 3B U-Net tarafından sıfırdan üretilir.",
    hl: [
      ["Etiket 1 & 2", "NCR (Çekirdek) & ED (Ödem)"],
      ["Etiket 4→3", "ET (Aktif Tümör Halkası)"],
      ["Canlı Kullanım", "Modelin Ürettiği 5. Dosya"],
    ],
  },
};

function setupSequenceTabs() {
  const tabs = document.querySelectorAll(".seq-tab");
  tabs.forEach((tab) => {
    tab.addEventListener("click", () => {
      const item = SEQUENCE_DATA[tab.dataset.seq];
      if (!item) return;

      tabs.forEach((t) => {
        const isActive = t === tab;
        t.classList.toggle("active", isActive);
        t.setAttribute("aria-selected", String(isActive));
      });

      document.getElementById("seq-detail-badge").textContent = item.badge;
      document.getElementById("seq-detail-title").textContent = item.title;
      document.getElementById("seq-detail-target").textContent = item.target;
      document.getElementById("seq-detail-desc").innerHTML = item.desc;
      document.getElementById("seq-detail-highlights").innerHTML = item.hl
        .map(([k, v]) => `<div class="seq-hl-item"><span>${k}</span><strong>${v}</strong></div>`)
        .join("");
    });
  });
}

// ============================================================================
// Presentation Data & Chart.js Rendering
// ============================================================================
async function loadPresentationData() {
  try {
    const res = await fetch("/api/presentation-data");
    if (!res.ok) throw new Error("Sunum verisi yüklenemedi.");
    const data = await res.json();
    state.presentationData = data;
    renderMetadata(data);
    renderCharts(data);
    renderMilestones(data);
    renderEpochTable(data);
    animateSlide1KPIs();
  } catch (err) {
    console.error("Presentation data error:", err);
  }
}

function renderMetadata(data) {
  const m = data.metadata || {};
  if (m.project_title) document.getElementById("project-title").textContent = m.project_title;
  if (m.project_subtitle) document.getElementById("project-subtitle").textContent = m.project_subtitle;

  const history = data.training_history || [];
  const validRows = history.filter((r) => r.mean_dice !== null && r.mean_dice !== undefined);
  let best = m.best_metrics || {};
  if (validRows.length > 0) {
    best = validRows.reduce((acc, cur) => (cur.mean_dice > acc.mean_dice ? cur : acc), validRows[0]);
  }
  if (best.mean_dice != null) {
    const setKpi = (id, val) => {
      const el = document.getElementById(id);
      if (!el) return;
      el.dataset.target = Number(val).toFixed(4);
      el.textContent = Number(val).toFixed(4);
    };
    setKpi("kpi-mean-dice", best.mean_dice);
    setKpi("kpi-wt-dice", best.dice_wt);
    setKpi("kpi-tc-dice", best.dice_tc);
    setKpi("kpi-et-dice", best.dice_et);
    document.getElementById("kpi-best-epoch").textContent = `Epoch ${best.epoch} · En İyi Model`;
  }

  document.getElementById("training-source-badge").textContent =
    data.training_source === "training_log.csv"
      ? "Canlı Veri: training_log.csv (50 Epoch)"
      : "Kaynak: model_metadata.json";

  const ts = data.test_summary;
  if (ts) {
    document.getElementById("test-summary-title").textContent =
      `Bağımsız Test Seti Performansı — ${ts.count} Görülmemiş Hasta`;
    document.getElementById("test-mean-dice").textContent = ts.mean_dice.toFixed(4);
    document.getElementById("test-median-dice").textContent = ts.median_dice.toFixed(4);
    document.getElementById("test-sub-dice").textContent =
      `${ts.mean_wt.toFixed(3)} / ${ts.mean_tc.toFixed(3)} / ${ts.mean_et.toFixed(3)}`;
    document.getElementById("test-above-90").textContent =
      `%${ts.above_90_pct} (≥0.90) · %${ts.above_80_pct} (≥0.80)`;
  }
}

function renderCharts(data) {
  const history = data.training_history || [];
  if (history.length === 0) return;

  const epochs = history.map((r) => `E${r.epoch}`);
  const losses = history.map((r) => r.train_loss);
  const valRows = history.filter((r) => r.mean_dice !== null && r.mean_dice !== undefined);
  const valEpochs = valRows.map((r) => `E${r.epoch}`);

  const commonOptions = {
    responsive: true,
    maintainAspectRatio: false,
    interaction: { mode: "index", intersect: false },
    plugins: {
      legend: {
        labels: { color: "#1E242B", font: { family: "Inter", size: 11, weight: 600 }, usePointStyle: true },
      },
    },
    scales: {
      x: { grid: { color: "rgba(229, 221, 208, 0.55)" }, ticks: { color: "#5A6472", maxTicksLimit: 12 } },
      y: { grid: { color: "rgba(229, 221, 208, 0.55)" }, ticks: { color: "#5A6472" } },
    },
  };

  if (state.lossChartInstance) state.lossChartInstance.destroy();
  if (state.diceChartInstance) state.diceChartInstance.destroy();

  state.lossChartInstance = new Chart(document.getElementById("lossChart"), {
    type: "line",
    data: {
      labels: epochs,
      datasets: [
        {
          label: "Train DiceCE Loss",
          data: losses,
          borderColor: "#183A63",
          backgroundColor: "rgba(24, 58, 99, 0.12)",
          fill: true,
          tension: 0.32,
          pointRadius: 2.2,
          borderWidth: 2.4,
        },
      ],
    },
    options: commonOptions,
  });

  state.diceChartInstance = new Chart(document.getElementById("diceChart"), {
    type: "line",
    data: {
      labels: valEpochs,
      datasets: [
        { label: "Mean Dice", data: valRows.map((r) => r.mean_dice), borderColor: "#183A63", backgroundColor: "#183A63", borderWidth: 2.6, tension: 0.3, pointRadius: 2.8 },
        { label: "WT (Toplam Tümör)", data: valRows.map((r) => r.dice_wt), borderColor: "#10B981", backgroundColor: "#10B981", borderWidth: 2, tension: 0.3, pointRadius: 2.2 },
        { label: "TC (Çekirdek)", data: valRows.map((r) => r.dice_tc), borderColor: "#EF233C", backgroundColor: "#EF233C", borderWidth: 2, tension: 0.3, pointRadius: 2.2 },
        { label: "ET (Aktif Tümör)", data: valRows.map((r) => r.dice_et), borderColor: "#C87D32", backgroundColor: "#C87D32", borderWidth: 2, tension: 0.3, pointRadius: 2.2 },
      ],
    },
    options: {
      ...commonOptions,
      scales: { ...commonOptions.scales, y: { ...commonOptions.scales.y, min: 0, max: 1.0 } },
    },
  });
}

function renderMilestones(data) {
  const grid = document.getElementById("milestones-grid");
  const milestones = data.metadata?.milestones || [];
  grid.innerHTML = "";

  milestones.forEach((m, idx) => {
    const isBest = idx === milestones.length - 1;
    const card = document.createElement("div");
    card.className = `milestone-card${isBest ? " best" : ""}`;
    card.innerHTML = `
      <div class="milestone-top">
        <span class="milestone-epoch">Epoch ${m.epoch}${isBest ? " ★" : ""}</span>
        <span class="milestone-dice">Dice ${Number(m.mean_dice).toFixed(4)}</span>
      </div>
      <div class="milestone-sub">
        Loss: ${Number(m.train_loss).toFixed(4)} · WT ${Number(m.dice_wt).toFixed(3)} · TC ${Number(m.dice_tc).toFixed(3)} · ET ${Number(m.dice_et).toFixed(3)}
      </div>
      <p class="milestone-note">${m.note || ""}</p>
    `;
    grid.appendChild(card);
  });
}

function renderEpochTable(data) {
  const tbody = document.getElementById("epoch-table-body");
  const history = data.training_history || [];
  const rows = state.showAllEpochs
    ? history
    : history.filter((r) => r.mean_dice !== null && r.mean_dice !== undefined);

  const validRows = history.filter((r) => r.mean_dice !== null && r.mean_dice !== undefined);
  const bestEpoch =
    validRows.length > 0
      ? validRows.reduce((a, b) => (b.mean_dice > a.mean_dice ? b : a), validRows[0]).epoch
      : null;

  tbody.innerHTML = rows
    .map((r) => {
      const fmt = (v) => (v === null || v === undefined ? "—" : Number(v).toFixed(4));
      const lr = r.lr === null || r.lr === undefined ? "—" : Number(r.lr).toExponential(2);
      const isBest = r.epoch === bestEpoch;
      return `
        <tr class="${isBest ? "row-best" : ""}">
          <td>Epoch ${r.epoch}${isBest ? " (En İyi)" : ""}</td>
          <td>${fmt(r.train_loss)}</td>
          <td>${fmt(r.mean_dice)}</td>
          <td>${fmt(r.dice_wt)}</td>
          <td>${fmt(r.dice_tc)}</td>
          <td>${fmt(r.dice_et)}</td>
          <td>${lr}</td>
        </tr>
      `;
    })
    .join("");
}

// ============================================================================
// Demo Patients & Live Inference
// ============================================================================
async function loadDemoPatients() {
  const listEl = document.getElementById("demo-patients-list");
  const quickSwitch = document.getElementById("slice-quick-switch");
  try {
    const res = await fetch("/api/demo-patients");
    const data = await res.json();
    const patients = data.patients || [];
    state.demoPatients = patients;

    if (patients.length === 0) {
      listEl.innerHTML = `<div class="muted-text">demo_patients/ klasöründe geçerli hasta bulunamadı.</div>`;
      return;
    }

    listEl.innerHTML = "";
    quickSwitch.innerHTML = "";

    patients.forEach((p) => {
      const btn = document.createElement("button");
      btn.type = "button";
      btn.className = "demo-btn";
      btn.dataset.patientId = p.patient_id;
      const refText = p.reference_scores
        ? `Test Dice: ${p.reference_scores.test_mean_dice.toFixed(4)} (WT ${p.reference_scores.test_dice_wt.toFixed(2)})`
        : "4 MR Sekansı Hazır (FLAIR, T1ce, T1, T2)";

      btn.innerHTML = `
        <div class="demo-btn-top">
          <span class="demo-id">${p.patient_id}</span>
          <span class="demo-tag">${p.cached ? "Önbellekte" : "Canlı Test"}</span>
        </div>
        <div class="demo-meta">${refText}</div>
      `;
      btn.addEventListener("click", () => runDemoPrediction(p.patient_id, btn));
      listEl.appendChild(btn);

      const qBtn = document.createElement("button");
      qBtn.type = "button";
      qBtn.className = "quick-pt-btn";
      qBtn.dataset.quickPatient = p.patient_id;
      qBtn.textContent = p.patient_id.replace("BraTS2021_", "#");
      qBtn.title = `${p.patient_id} kesitlerini yükle`;
      qBtn.addEventListener("click", () => runDemoPrediction(p.patient_id, btn));
      quickSwitch.appendChild(qBtn);
    });
  } catch (err) {
    listEl.innerHTML = `<div class="muted-text">Demo hastaları yüklenirken hata oluştu.</div>`;
    console.error(err);
  }
}

let stageTimer = null;
function showLoading(title) {
  const overlay = document.getElementById("studio-loading");
  document.getElementById("loading-title").textContent = title;
  overlay.classList.remove("hidden");

  const stages = overlay.querySelectorAll(".stage");
  let idx = 0;
  stages.forEach((s, i) => s.classList.toggle("active", i === 0));

  clearInterval(stageTimer);
  stageTimer = setInterval(() => {
    idx = Math.min(idx + 1, stages.length - 1);
    stages.forEach((s, i) => s.classList.toggle("active", i <= idx));
  }, 1800);
}

function hideLoading() {
  clearInterval(stageTimer);
  document.getElementById("studio-loading").classList.add("hidden");
}

function setLabStatus(text) {
  document.getElementById("lab-status-pill").textContent = text;
}

async function runDemoPrediction(patientId, clickedBtn) {
  document.querySelectorAll(".demo-btn").forEach((b) => {
    b.classList.toggle("active", b.dataset.patientId === patientId);
  });
  document.querySelectorAll(".quick-pt-btn").forEach((b) => {
    b.classList.toggle("active", b.dataset.quickPatient === patientId);
  });

  setLabStatus(`${patientId} analiz ediliyor…`);
  showLoading(`${patientId} — 3B U-Net Tahmini & Mesh Üretimi`);

  try {
    const res = await fetch(`/api/predict/demo/${encodeURIComponent(patientId)}`, { method: "POST" });
    if (!res.ok) {
      const errData = await res.json().catch(() => ({}));
      throw new Error(errData.detail || `HTTP ${res.status}`);
    }
    const result = await res.json();
    await applyAnalysisResult(result);
    const targetBtn = clickedBtn || document.querySelector(`.demo-btn[data-patient-id="${patientId}"]`);
    if (targetBtn) {
      const tag = targetBtn.querySelector(".demo-tag");
      if (tag) tag.textContent = "Önbellekte";
    }
  } catch (err) {
    setLabStatus(`Hata: ${err.message}`);
    alert(`Analiz sırasında hata oluştu: ${err.message}`);
  } finally {
    hideLoading();
  }
}

async function applyAnalysisResult(result) {
  state.currentAnalysis = result;

  document.getElementById("studio-patient-name").textContent =
    `${result.patient_label} · WT ${result.volumes_ml.wt.toFixed(2)} mL`;

  await loadMeshGLB(result.mesh_url);

  document.getElementById("res-wt-ml").textContent = `${result.volumes_ml.wt.toFixed(2)} mL`;
  document.getElementById("res-ed-ml").textContent = `Ödem (ED): ${result.volumes_ml.ed.toFixed(2)} mL`;
  document.getElementById("res-tc-ml").textContent = `${result.volumes_ml.tc.toFixed(2)} mL`;
  document.getElementById("res-ncr-ml").textContent = `Nekrotik (NCR): ${result.volumes_ml.ncr.toFixed(2)} mL`;
  document.getElementById("res-et-ml").textContent = `${result.volumes_ml.et.toFixed(2)} mL`;
  document.getElementById("res-dims").textContent =
    `${result.dimensions_mm.x} × ${result.dimensions_mm.y} × ${result.dimensions_mm.z} mm`;
  document.getElementById("res-time").textContent = `${result.inference_sec.toFixed(2)} sn`;
  document.getElementById("res-device").textContent =
    `${result.cached ? "Önbellekten · " : ""}Cihaz: ${String(result.device).toUpperCase()}`;

  document.getElementById("results-panel").classList.remove("hidden");

  document.getElementById("slice-patient-summary").innerHTML =
    `Aktif Hasta: <strong>${result.patient_label}</strong> · WT ${result.volumes_ml.wt.toFixed(2)} mL · TC ${result.volumes_ml.tc.toFixed(2)} mL · ET ${result.volumes_ml.et.toFixed(2)} mL`;
  document.getElementById("slice-empty-state").classList.add("hidden");
  document.getElementById("slice-content-card").classList.remove("hidden");

  const slider = document.getElementById("slice-z-slider");
  slider.min = 0;
  slider.max = Math.max(0, result.num_slices - 1);
  slider.value = result.best_slice_z;

  await loadAxialSlice(result.analysis_id, result.best_slice_z);

  setLabStatus(
    `${result.patient_label} tamamlandı (${result.cached ? "önbellek" : `${result.inference_sec} sn`})`
  );
}

async function loadAxialSlice(analysisId, zIndex) {
  if (state.sliceAbortController) state.sliceAbortController.abort();
  state.sliceAbortController = new AbortController();

  try {
    const res = await fetch(`/api/slice/${encodeURIComponent(analysisId)}/${zIndex}`, {
      signal: state.sliceAbortController.signal,
    });
    if (!res.ok) return;
    const data = await res.json();
    document.getElementById("slice-z-label").textContent = `${data.z_index} / ${data.num_slices - 1}`;
    document.getElementById("img-slice-flair").src = data.flair;
    document.getElementById("img-slice-t1ce").src = data.t1ce;
    document.getElementById("img-slice-overlay").src = data.overlay;
  } catch (err) {
    if (err.name !== "AbortError") console.error("Slice fetch error:", err);
  }
}

function setupUploadForm() {
  const form = document.getElementById("upload-form");
  const slots = form.querySelectorAll(".drop-slot");

  slots.forEach((slot) => {
    const input = slot.querySelector("input[type='file']");
    const nameEl = slot.querySelector(".slot-name");

    const updateLabel = () => {
      if (input.files && input.files.length > 0) {
        nameEl.textContent = input.files[0].name;
        slot.classList.add("filled");
      } else {
        nameEl.textContent = "Dosya seç veya bırak";
        slot.classList.remove("filled");
      }
    };

    input.addEventListener("change", updateLabel);
    slot.addEventListener("dragover", (e) => { e.preventDefault(); slot.classList.add("dragover"); });
    slot.addEventListener("dragleave", () => slot.classList.remove("dragover"));
    slot.addEventListener("drop", (e) => {
      e.preventDefault();
      slot.classList.remove("dragover");
      if (e.dataTransfer?.files?.length) {
        input.files = e.dataTransfer.files;
        updateLabel();
      }
    });
  });

  form.addEventListener("submit", async (e) => {
    e.preventDefault();
    const formData = new FormData(form);
    const btn = document.getElementById("btn-run-upload");
    btn.disabled = true;
    setLabStatus("Yüklenen 4 MR sekansı analiz ediliyor…");
    showLoading("Özel MR Vakası — 3B U-Net Tahmini & Mesh Üretimi");

    try {
      const res = await fetch("/api/predict/upload", { method: "POST", body: formData });
      if (!res.ok) {
        const errData = await res.json().catch(() => ({}));
        throw new Error(errData.detail || `HTTP ${res.status}`);
      }
      const result = await res.json();
      document.querySelectorAll(".demo-btn, .quick-pt-btn").forEach((b) => b.classList.remove("active"));
      await applyAnalysisResult(result);
    } catch (err) {
      setLabStatus(`Hata: ${err.message}`);
      alert(`Yükleme analizi başarısız: ${err.message}`);
    } finally {
      btn.disabled = false;
      hideLoading();
    }
  });
}

function setupControls() {
  const opacitySlider = document.getElementById("brain-opacity-slider");
  const opacityVal = document.getElementById("brain-opacity-val");
  opacitySlider.addEventListener("input", () => {
    const pct = Number(opacitySlider.value);
    opacityVal.textContent = `${pct}%`;
    state.brainOpacity = pct / 100;
    if (state.materials.brain) {
      state.materials.brain.opacity = state.brainOpacity;
      state.materials.brain.needsUpdate = true;
    }
  });

  ["toggle-brain", "toggle-edema", "toggle-core", "toggle-enhancing"].forEach((id) => {
    document.getElementById(id).addEventListener("change", syncLayerVisibility);
  });

  const btnPulse = document.getElementById("btn-pulse");
  btnPulse.addEventListener("click", () => {
    state.pulseEnabled = !state.pulseEnabled;
    btnPulse.classList.toggle("active", state.pulseEnabled);
  });

  const btnAutoRotate = document.getElementById("btn-autorotate");
  btnAutoRotate.addEventListener("click", () => {
    state.autoRotateEnabled = !state.autoRotateEnabled;
    btnAutoRotate.classList.toggle("active", state.autoRotateEnabled);
  });

  document.getElementById("btn-reset-cam").addEventListener("click", resetCamera);

  document.getElementById("btn-studio-fullscreen").addEventListener("click", () => {
    const active = document.body.classList.toggle("studio-fullscreen");
    document.getElementById("btn-studio-fullscreen").textContent = active ? "✕ Çık" : "⛶ Tam Ekran";
    setTimeout(resizeThree, 60);
  });

  const btnEpochs = document.getElementById("btn-toggle-all-epochs");
  btnEpochs.addEventListener("click", () => {
    state.showAllEpochs = !state.showAllEpochs;
    btnEpochs.textContent = state.showAllEpochs
      ? "Yalnızca Doğrulama Epoch'larını Göster"
      : "Tüm 50 Epoch'u Göster";
    if (state.presentationData) renderEpochTable(state.presentationData);
  });

  let sliceDebounce = null;
  const sliceSlider = document.getElementById("slice-z-slider");
  sliceSlider.addEventListener("input", () => {
    if (!state.currentAnalysis) return;
    const z = Number(sliceSlider.value);
    document.getElementById("slice-z-label").textContent = `${z} / ${state.currentAnalysis.num_slices - 1}`;
    clearTimeout(sliceDebounce);
    sliceDebounce = setTimeout(() => loadAxialSlice(state.currentAnalysis.analysis_id, z), 45);
  });

  document.getElementById("btn-best-slice").addEventListener("click", () => {
    if (!state.currentAnalysis) return;
    const bestZ = state.currentAnalysis.best_slice_z;
    sliceSlider.value = bestZ;
    loadAxialSlice(state.currentAnalysis.analysis_id, bestZ);
  });
}

// Slide 8: Doctor vs. Model Comparison Tabs
const DIFF_CASES = {
  "01374": {
    patientId: "BraTS2021_01374",
    img: "/static/assets/compare_01374.jpg",
    statTitle: "Gerçek 140.46 mL vs. Tahmin 142.20 mL (+%1.2 Fark)",
    statDesc:
      "<strong>WT: 0.976 · TC: 0.988 · ET: 0.962</strong>. Tümör çekirdeği ve kontrast tutan aktif halka doktor çizimiyle neredeyse birebir örtüşmektedir.",
    whyTitle: "Yüksek Kontrast ve Keskin Sınırlar",
    whyDesc:
      "T1ce sekansında Gadolinyum tutan aktif çeper parlak ve net, FLAIR'da ise ödem dokusu sağlıklı beyinden keskin şekilde ayrılıyor. Bu sayede 3B U-Net 5. panelde neredeyse tamamen <strong>Yeşil (TP)</strong> üretiyor.",
    clinicalTitle: "Yalnızca Milimetrik Kenar Geçişleri",
    clinicalDesc:
      "Fark haritasında görülen çok ince mavi (FP) ve kırmızı (FN) pikseller yalnızca 1–2 mm'lik dış ödem sınır geçişlerindedir; cerrahi planlama ve hacim takibi açısından klinik eşdeğerlik taşır.",
  },
  "01502": {
    patientId: "BraTS2021_01502",
    img: "/static/assets/compare_01502.jpg",
    statTitle: "Gerçek 74.87 mL vs. Tahmin 41.62 mL (Dice 0.4591)",
    statDesc:
      "<strong>WT: 0.629 · TC: 0.748 · ET: 0.000</strong>. Kontrast tutmayan (non-enhancing) ve aktif tümör (ET) içermeyen zorlu bir sınır vakasıdır.",
    whyTitle: "Düşük Kontrast ve Soluk Ödem Sınırı",
    whyDesc:
      "T1ce'de parlak halka yoktur ve FLAIR'daki ödem sağlıklı beyaz cevhere çok yakın gri tonlardadır. Model çekirdeği (TC: 0.748) büyük ölçüde yakalasa da soluk çevresel ödemin bir kısmını kaçırarak <strong>Kırmızı (FN / Eksik)</strong> alan oluşturmuştur.",
    clinicalTitle: "Akademik Şeffaflık & Geliştirme Alanı",
    clinicalDesc:
      "Bu vaka, 3B U-Net'in kontrast tutmayan düşük dereceli gliomalardaki sınırlarını dürüstçe ortaya koyar; bu tip vakalarda radyolog onayı (human-in-the-loop) kritik önem taşır.",
  },
};

function setupDiffComparisonTabs() {
  const tabs = document.querySelectorAll(".diff-tab");
  tabs.forEach((tab) => {
    tab.addEventListener("click", () => {
      const c = DIFF_CASES[tab.dataset.diffCase];
      if (!c) return;
      tabs.forEach((t) => {
        const active = t === tab;
        t.classList.toggle("active", active);
        t.setAttribute("aria-selected", String(active));
      });
      document.getElementById("diff-case-img").src = c.img;
      document.getElementById("diff-stat-title").textContent = c.statTitle;
      document.getElementById("diff-stat-desc").innerHTML = c.statDesc;
      document.getElementById("diff-why-title").textContent = c.whyTitle;
      document.getElementById("diff-why-desc").innerHTML = c.whyDesc;
      document.getElementById("diff-clinical-title").textContent = c.clinicalTitle;
      document.getElementById("diff-clinical-desc").innerHTML = c.clinicalDesc;
      document.getElementById("btn-diff-inspect-3d").dataset.inspectPatient = c.patientId;
    });
  });
}

// Initialize App
setupDeckNavigation();
setupSequenceTabs();
setupDiffComparisonTabs();
setupControls();
setupUploadForm();
loadPresentationData();
loadDemoPatients();

// Optional URL query params for direct slide/case links (e.g. ?slide=7&diff=01502&patient=BraTS2021_01313)
const urlParams = new URLSearchParams(window.location.search);
const initialSlide = Number(urlParams.get("slide") ?? 0);
goToSlide(Number.isNaN(initialSlide) ? 0 : initialSlide);

const initialDiff = urlParams.get("diff");
if (initialDiff && DIFF_CASES[initialDiff]) {
  document.querySelector(`.diff-tab[data-diff-case="${initialDiff}"]`)?.click();
}

const initialPatient = urlParams.get("patient");
if (initialPatient) {
  setTimeout(() => runDemoPrediction(initialPatient, null), 250);
}
