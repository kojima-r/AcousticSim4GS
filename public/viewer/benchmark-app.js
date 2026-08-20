(() => {
  "use strict";

  const bundle = window.ACOUSTIC_SIM_DATA;
  const canvas = document.getElementById("viewport");
  if (!bundle) {
    document.getElementById("statusText").textContent = "scene data missing";
    return;
  }

  const scenes = Array.isArray(bundle.scenes) ? bundle.scenes : [bundle];
  const ctx = canvas.getContext("2d", {alpha: false});
  const colors = ["#5ad8a6", "#f4a949", "#6ab8ff", "#dc75ee", "#fb7185", "#e8d35f"];
  const state = {
    yaw: -.72, pitch: .50, zoom: 1, panX: 0, panY: 0,
    drag: false, shifted: false, lastX: 0, lastY: 0,
    selected: 0, density: .7, nearClip: 0, pulse: 0,
  };
  let data = scenes[0];
  let center = [0, 0, 0];
  let span = 1;

  function setGeometryBounds() {
    center = data.bounds.min.map((value, axis) => (value + data.bounds.max[axis]) / 2);
    span = Math.max(1e-6, ...data.bounds.max.map((value, axis) => value - data.bounds.min[axis]));
  }

  function fit() {
    const ratio = Math.min(devicePixelRatio || 1, 2);
    const rect = canvas.getBoundingClientRect();
    canvas.width = Math.max(1, rect.width * ratio);
    canvas.height = Math.max(1, rect.height * ratio);
    ctx.setTransform(ratio, 0, 0, ratio, 0, 0);
  }

  function project(point) {
    const x = point[0] - center[0];
    const y = point[1] - center[1];
    const z = point[2] - center[2];
    const cy = Math.cos(state.yaw), sy = Math.sin(state.yaw);
    const cp = Math.cos(state.pitch), sp = Math.sin(state.pitch);
    const rotatedX = cy * x - sy * y;
    const rotatedY0 = sy * x + cy * y;
    const rotatedY = cp * rotatedY0 - sp * z;
    const depth = sp * rotatedY0 + cp * z;
    const rect = canvas.getBoundingClientRect();
    const scale = Math.min(rect.width, rect.height) * .68 / span * state.zoom;
    const perspective = 1 / (1 + depth / (span * 3.2));
    return [
      rect.width / 2 + state.panX + rotatedX * scale * perspective,
      rect.height / 2 + state.panY + rotatedY * scale * perspective,
      depth,
      perspective,
    ];
  }

  function line(points, color, width = 1, dash = []) {
    ctx.beginPath();
    points.forEach((point, index) => {
      const projected = project(point);
      if (index) ctx.lineTo(projected[0], projected[1]);
      else ctx.moveTo(projected[0], projected[1]);
    });
    ctx.strokeStyle = color;
    ctx.lineWidth = width;
    ctx.setLineDash(dash);
    ctx.stroke();
    ctx.setLineDash([]);
  }

  function dot(point, radius, fill, stroke) {
    const projected = project(point);
    ctx.beginPath();
    ctx.arc(projected[0], projected[1], radius * projected[3], 0, Math.PI * 2);
    ctx.fillStyle = fill;
    ctx.fill();
    if (stroke) {
      ctx.strokeStyle = stroke;
      ctx.lineWidth = 1;
      ctx.stroke();
    }
  }

  function room() {
    const low = data.bounds.min, high = data.bounds.max;
    const vertices = [
      [low[0], low[1], low[2]], [high[0], low[1], low[2]],
      [high[0], high[1], low[2]], [low[0], high[1], low[2]],
      [low[0], low[1], high[2]], [high[0], low[1], high[2]],
      [high[0], high[1], high[2]], [low[0], high[1], high[2]],
    ];
    [[0,1],[1,2],[2,3],[3,0],[4,5],[5,6],[6,7],[7,4],[0,4],[1,5],[2,6],[3,7]]
      .forEach(edge => line([vertices[edge[0]], vertices[edge[1]]], "#283230"));
  }

  function gaussianColor(gaussian, index) {
    const color = gaussian.colors?.[index];
    return color
      ? `rgb(${Math.round(color[0] * 255)},${Math.round(color[1] * 255)},${Math.round(color[2] * 255)})`
      : colors[gaussian.cluster[index] % colors.length];
  }

  function detailedGaussian(gaussian, index, projected) {
    const basis = gaussian.basis?.[index];
    if (!basis) return false;
    const point = gaussian.centers[index], scale = gaussian.scales[index];
    const axisU = point.map((value, axis) => value + basis[axis][0] * scale[0]);
    const axisV = point.map((value, axis) => value + basis[axis][1] * scale[1]);
    const projectedU = project(axisU), projectedV = project(axisV);
    const ux = projectedU[0] - projected[0], uy = projectedU[1] - projected[1];
    const vx = projectedV[0] - projected[0], vy = projectedV[1] - projected[1];
    const covarianceXX = ux * ux + vx * vx;
    const covarianceXY = ux * uy + vx * vy;
    const covarianceYY = uy * uy + vy * vy;
    const trace = covarianceXX + covarianceYY;
    const delta = Math.sqrt(Math.max(0, (covarianceXX - covarianceYY) ** 2 + 4 * covarianceXY ** 2));
    const major = Math.max(0, (trace + delta) / 2);
    const minor = Math.max(0, (trace - delta) / 2);
    const radiusX = Math.max(.45, Math.min(80, 2 * Math.sqrt(major)));
    const radiusY = Math.max(.35, Math.min(80, 2 * Math.sqrt(minor)));
    const angle = .5 * Math.atan2(2 * covarianceXY, covarianceXX - covarianceYY);
    ctx.save();
    ctx.fillStyle = gaussianColor(gaussian, index);
    ctx.globalAlpha = .06 + .20 * gaussian.confidence[index];
    ctx.beginPath();
    ctx.ellipse(projected[0], projected[1], radiusX, radiusY, angle, 0, Math.PI * 2);
    ctx.fill();
    ctx.globalAlpha = .18 + .28 * gaussian.confidence[index];
    ctx.strokeStyle = gaussianColor(gaussian, index);
    ctx.lineWidth = .55;
    ctx.stroke();
    ctx.restore();
    return true;
  }

  function clipDepth() {
    // Near clipping: hide splats closer to the camera than this depth so
    // the room interior stays visible. 0% keeps everything.
    return state.nearClip > 0 ? span * (2 * state.nearClip - 1) : -Infinity;
  }

  function gaussians() {
    if (!document.getElementById("showGaussians").checked) return;
    const gaussian = data.gaussians;
    const step = Math.max(1, Math.round(1 / Math.max(.01, state.density)));
    const clip = clipDepth();
    const order = [];
    for (let index = 0; index < gaussian.centers.length; index += step) {
      const projected = project(gaussian.centers[index]);
      if (projected[2] < clip) continue;
      order.push([projected[2], index, projected]);
    }
    const detailed = document.getElementById("gaussianMode").value === "detailed";
    order.sort((a, b) => a[0] - b[0]).forEach(([, index, projected]) => {
      if (detailed && detailedGaussian(gaussian, index, projected)) return;
      const alpha = .16 + .5 * gaussian.confidence[index];
      const color = gaussian.colors?.[index];
      ctx.fillStyle = color
        ? `rgba(${Math.round(color[0] * 255)},${Math.round(color[1] * 255)},${Math.round(color[2] * 255)},${alpha})`
        : colors[gaussian.cluster[index] % colors.length] + Math.round(alpha * 255).toString(16).padStart(2, "0");
      const radius = Math.max(1, Math.min(4, 2.2 * projected[3] * state.zoom));
      ctx.fillRect(projected[0] - radius / 2, projected[1] - radius / 2, radius, radius);
    });
    if (document.getElementById("showNormals").checked) {
      for (let index = 0; index < gaussian.centers.length; index += Math.max(step, 12)) {
        const point = gaussian.centers[index], normal = gaussian.normals[index];
        if (project(point)[2] < clip) continue;
        line([point, point.map((value, axis) => value + normal[axis] * .15)], "#64837a", .7);
      }
    }
  }

  function paths() {
    if (!document.getElementById("showRays").checked) return;
    data.paths.forEach((path, index) => {
      const selected = index === state.selected;
      const rayColor = path.order === 0 ? "#b9f6df" : path.diffuse ? "#c98bff" : "#f7a84d";
      line(path.vertices, rayColor, selected ? 2.6 : 1, selected ? [] : [3, 4]);
      if (path.order > 0) dot(path.vertices[1], selected ? 5 : 3, rayColor, "#191e1d");
      if (document.getElementById("animatePulse").checked) {
        const lengths = [];
        const total = path.vertices.slice(1).reduce((sum, point, segment) => {
          const previous = path.vertices[segment];
          const length = Math.hypot(...point.map((value, axis) => value - previous[axis]));
          lengths.push(length);
          return sum + length;
        }, 0);
        let target = ((state.pulse * 1.6 + path.id * .13) % 1) * total;
        let point = path.vertices[0];
        for (let segment = 0; segment < lengths.length; segment++) {
          if (target <= lengths[segment]) {
            const a = path.vertices[segment], b = path.vertices[segment + 1];
            const ratio = target / lengths[segment];
            point = a.map((value, axis) => value + (b[axis] - value) * ratio);
            break;
          }
          target -= lengths[segment];
        }
        dot(point, selected ? 4 : 2, path.order === 0 ? "#e8fff6" : "#ffd093");
      }
    });
    dot(data.source, 7, "#f7a84d", "#fff0d9");
    dot(data.receiver, 7, "#53b7ff", "#dbf2ff");
  }

  function render(timestamp = 0) {
    state.pulse = timestamp / 1000;
    const rect = canvas.getBoundingClientRect();
    ctx.fillStyle = "#0a0e0d";
    ctx.fillRect(0, 0, rect.width, rect.height);
    const gradient = ctx.createRadialGradient(rect.width * .5, rect.height * .42, 0, rect.width * .5, rect.height * .42, rect.width * .7);
    gradient.addColorStop(0, "rgba(36,58,51,.25)");
    gradient.addColorStop(1, "rgba(5,8,7,0)");
    ctx.fillStyle = gradient;
    ctx.fillRect(0, 0, rect.width, rect.height);
    room();
    gaussians();
    paths();
    requestAnimationFrame(render);
  }

  function selectPath(index) {
    if (!data.paths.length) return;
    state.selected = Math.min(index, data.paths.length - 1);
    const path = data.paths[state.selected];
    document.querySelectorAll(".path-item").forEach((item, itemIndex) => item.classList.toggle("active", itemIndex === state.selected));
    document.getElementById("selectedName").textContent = path.order === 0 ? "Direct sound" : `${path.diffuse ? "Diffuse" : "Reflection"} ${path.id}`;
    document.getElementById("selectedCluster").textContent = path.order === 0 ? "No reflection" : `Surface cluster ${path.clusters.join(" → ")}`;
    document.getElementById("selectedToa").textContent = path.arrivalMs.toFixed(2) + " ms";
    document.getElementById("selectedLength").textContent = path.lengthM.toFixed(3) + " m";
    document.getElementById("selectedDirection").textContent = path.direction.map(value => (value >= 0 ? "+" : "") + value.toFixed(2)).join("  ");
    const maximum = Math.max(1e-12, ...path.bandGains);
    document.getElementById("spectrum").innerHTML = path.bandGains.map((value, band) => `<div class="bar" title="${data.bandsHz[band]} Hz: ${value.toExponential(3)}"><i style="height:${Math.max(3, value / maximum * 58)}px"></i><span>${data.bandsHz[band] >= 1000 ? data.bandsHz[band] / 1000 + "k" : data.bandsHz[band]}</span></div>`).join("");
  }

  function updateBenchmark() {
    const benchmark = data.benchmark;
    const ids = ["benchmarkThroughput", "benchmarkSoftHit", "benchmarkRir", "benchmarkHitRate", "benchmarkMemory", "benchmarkLoad"];
    if (!benchmark) {
      ids.forEach(id => document.getElementById(id).textContent = "n/a");
      document.getElementById("benchmarkConditions").textContent = "not measured";
      return;
    }
    document.getElementById("benchmarkThroughput").textContent = Math.round(benchmark.raysPerSecond).toLocaleString();
    document.getElementById("benchmarkSoftHit").textContent = benchmark.softHitMsMean.toFixed(2);
    document.getElementById("benchmarkRir").textContent = benchmark.rirUpdateMs.toFixed(3);
    document.getElementById("benchmarkHitRate").textContent = (benchmark.hitRate * 100).toFixed(1);
    document.getElementById("benchmarkMemory").textContent = benchmark.geometryMemoryMB.toFixed(2);
    document.getElementById("benchmarkLoad").textContent = benchmark.sceneLoadMs.toFixed(2);
    document.getElementById("benchmarkConditions").textContent = `${benchmark.device.toUpperCase()} · ${benchmark.rays} rays × ${benchmark.repeats}`;
  }

  function activateScene(index) {
    data = scenes[index];
    setGeometryBounds();
    Object.assign(state, {selected: 0, yaw: -.72, pitch: .50, zoom: 1, panX: 0, panY: 0});
    document.getElementById("statusText").textContent = (data.label || "scene") + " ready";
    document.getElementById("sceneDescription").textContent = data.description || "";
    document.getElementById("gaussianCount").textContent = data.gaussians.totalCount.toLocaleString();
    const pathSelection = data.pathSelection || {simulatedCount: data.paths.length, displayedCount: data.paths.length};
    const displayedPaths = pathSelection.displayedCount, simulatedPaths = pathSelection.simulatedCount;
    document.getElementById("pathCount").textContent = displayedPaths === simulatedPaths ? displayedPaths : `${displayedPaths}/${simulatedPaths}`;
    document.getElementById("pathCount").title = `${displayedPaths} displayed from ${simulatedPaths} simulated paths`;
    document.getElementById("maxToa").textContent = data.paths.length ? Math.max(...data.paths.map(path => path.arrivalMs)).toFixed(1) + "ms" : "—";
    document.getElementById("pathBadge").textContent = `${displayedPaths} / ${simulatedPaths} visible`;
    document.getElementById("pathList").innerHTML = data.paths.map((path, pathIndex) => `<div class="path-item ${path.order === 0 ? "direct" : ""}" data-path="${pathIndex}"><i${path.diffuse ? ' style="background:#c98bff"' : ""}></i><div><strong>${path.order === 0 ? "Direct sound" : (path.diffuse ? "Diffuse " : "Reflection ") + path.id}</strong><small>${path.lengthM.toFixed(2)} m · order ${path.order}${path.diffuse ? " · 拡散" : ""}</small></div><b>${path.arrivalMs.toFixed(2)} ms</b></div>`).join("");
    updateBenchmark();
    selectPath(0);
  }

  function setup() {
    const selector = document.getElementById("sceneSelect");
    selector.innerHTML = scenes.map((scene, index) => `<option value="${index}">${scene.label || `Scene ${index + 1}`}</option>`).join("");
    selector.addEventListener("change", () => activateScene(Number(selector.value)));
    document.getElementById("pathList").addEventListener("click", event => {
      const item = event.target.closest(".path-item");
      if (item) selectPath(Number(item.dataset.path));
    });
    const nearClip = document.getElementById("nearClip");
    nearClip.addEventListener("input", () => {
      state.nearClip = Number(nearClip.value) / 100;
      document.getElementById("nearClipValue").value = nearClip.value + "%";
    });
    const density = document.getElementById("density");
    density.addEventListener("input", () => {
      state.density = Number(density.value) / 100;
      document.getElementById("densityValue").value = density.value + "%";
    });
    document.getElementById("resetView").onclick = () => Object.assign(state, {yaw: -.72, pitch: .50, zoom: 1, panX: 0, panY: 0});
    const requestedMode = new URLSearchParams(window.location.search).get("mode");
    if (requestedMode === "detailed" || requestedMode === "points")
      document.getElementById("gaussianMode").value = requestedMode;
    const requested = Number(new URLSearchParams(window.location.search).get("scene") || 0);
    const initial = Number.isInteger(requested) && requested >= 0 && requested < scenes.length
      ? requested : 0;
    selector.value = String(initial);
    activateScene(initial);
  }

  canvas.addEventListener("pointerdown", event => {
    state.drag = true; state.shifted = event.shiftKey;
    state.lastX = event.clientX; state.lastY = event.clientY;
    canvas.setPointerCapture(event.pointerId);
  });
  canvas.addEventListener("pointermove", event => {
    if (!state.drag) return;
    const dx = event.clientX - state.lastX, dy = event.clientY - state.lastY;
    state.lastX = event.clientX; state.lastY = event.clientY;
    if (state.shifted) { state.panX += dx; state.panY += dy; }
    else { state.yaw += dx * .006; state.pitch = Math.max(-1.35, Math.min(1.35, state.pitch + dy * .006)); }
  });
  canvas.addEventListener("pointerup", () => state.drag = false);
  canvas.addEventListener("wheel", event => {
    event.preventDefault();
    state.zoom = Math.max(.35, Math.min(4, state.zoom * Math.exp(-event.deltaY * .001)));
  }, {passive: false});
  window.addEventListener("resize", fit);
  fit();
  setup();
  render(0);
})();
