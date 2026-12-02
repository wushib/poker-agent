"use strict";

const $ = (id) => document.getElementById(id);
const STREET_LABELS = {
  preflop: "翻牌前",
  flop: "翻牌",
  turn: "转牌",
  river: "河牌",
  showdown: "摊牌 / 结算",
};
const ACTION_LABELS = {
  fold: "弃牌",
  check: "过牌",
  call: "跟注",
  raise: "加注",
  allin: "全下",
  small_blind: "小盲",
  big_blind: "大盲",
  deal_3: "发翻牌",
  deal_1: "发牌",
  payout: "结算",
};
const POSITION_ORDER = ["UTG", "HJ", "CO", "BTN", "SB", "BB"];

const state = {
  hands: [],
  summary: {},
  source: "",
  handIndex: 0,
  stepIndex: 0,
  reviewMode: false,
  playTimer: null,
};

function number(value, fallback = 0) {
  const parsed = Number(value);
  return Number.isFinite(parsed) ? parsed : fallback;
}

function escapeHtml(value) {
  return String(value ?? "")
    .replaceAll("&", "&amp;")
    .replaceAll("<", "&lt;")
    .replaceAll(">", "&gt;")
    .replaceAll('"', "&quot;")
    .replaceAll("'", "&#039;");
}

function percent(numerator, denominator) {
  return denominator ? `${(100 * numerator / denominator).toFixed(1)}%` : "—";
}

function percentile(values, q) {
  if (!values.length) return null;
  const sorted = [...values].sort((a, b) => a - b);
  return sorted[Math.max(0, Math.ceil(q * sorted.length) - 1)];
}

function actionKind(action) {
  const value = String(action || "").toLowerCase();
  if (value.startsWith("raise")) return "raise";
  if (["allin", "all-in", "all_in"].includes(value)) return "allin";
  return value;
}

function formatAction(event) {
  if (!event) return "—";
  const kind = actionKind(event.action);
  const label = ACTION_LABELS[kind] || event.action || event.event_type || "事件";
  if (event.amount_to_bb !== null && event.amount_to_bb !== undefined) {
    return `${label}到 ${number(event.amount_to_bb).toFixed(1)}bb`;
  }
  return label;
}

function cardHtml(card, hidden = false) {
  if (hidden || !card) return '<span class="card hidden-card">◆</span>';
  const encodedRank = String(card).slice(0, -1).toUpperCase();
  const rank = escapeHtml(encodedRank === "T" ? "10" : encodedRank);
  const suitCode = String(card).slice(-1).toLowerCase();
  const suits = { s: "♠", h: "♥", d: "♦", c: "♣" };
  const red = suitCode === "h" || suitCode === "d" ? " red" : "";
  return `<span class="card${red}">${rank}${suits[suitCode] || ""}</span>`;
}

function eventPositions(hand) {
  const positions = {};
  for (const event of hand.events || []) {
    if (event.actor_seat && event.position) positions[event.actor_seat] = event.position;
  }
  for (let i = 0; i < number(hand.config?.num_players, 6); i += 1) {
    positions[`P${i}`] ||= POSITION_ORDER[i] || `S${i}`;
  }
  return positions;
}

function deriveTable(hand, stepIndex) {
  const starting = number(hand.config?.starting_stack_bb, 100);
  const seats = {};
  const positions = eventPositions(hand);
  Object.keys(positions).forEach((seat) => {
    seats[seat] = { stack: starting, folded: false, action: "等待", position: positions[seat] };
  });
  let pot = 0;
  let board = [];
  const events = hand.events || [];
  for (let i = 0; i <= stepIndex && i < events.length; i += 1) {
    const event = events[i];
    if (Array.isArray(event.board) && event.board.length) board = event.board;
    pot = number(event.pot_after_bb, pot);
    if (event.actor_seat) {
      seats[event.actor_seat] ||= { stack: starting, folded: false, action: "等待", position: event.position || event.actor_seat };
      if (event.stack_after_bb !== null && event.stack_after_bb !== undefined) {
        seats[event.actor_seat].stack = number(event.stack_after_bb, starting);
      }
      seats[event.actor_seat].action = formatAction(event);
      if (actionKind(event.action) === "fold") seats[event.actor_seat].folded = true;
    }
    if (event.event_type === "settlement") {
      Object.entries(hand.final_stacks_bb || {}).forEach(([seat, stack]) => {
        if (seats[seat]) seats[seat].stack = number(stack);
      });
    }
  }
  return { seats, pot, board, positions };
}

function currentHand() {
  return state.hands[state.handIndex];
}

function currentEvent() {
  return currentHand()?.events?.[state.stepIndex] || null;
}

function computeMetrics(hands) {
  const completed = hands.filter((hand) => (hand.events || []).some((event) => event.event_type === "settlement"));
  const modelEvents = hands.flatMap((hand) => (hand.events || []).filter((event) => event.source === "model"));
  const fallbacks = modelEvents.filter((event) => event.used_fallback);
  const latencies = modelEvents.map((event) => number(event.decision_latency_ms, NaN)).filter(Number.isFinite);
  const conserved = completed.filter((hand) => hand.audit?.chip_conservation === true);
  const truncations = modelEvents.filter((event) => event.input_truncated).length;
  return {
    completed: completed.length,
    modelEvents,
    fallbacks: fallbacks.length,
    latencies,
    conserved: conserved.length,
    truncations,
  };
}

function renderStats() {
  const metrics = computeMetrics(state.hands);
  $("completionRate").textContent = percent(metrics.completed, state.hands.length);
  $("completionDetail").textContent = `${metrics.completed} / ${state.hands.length} 手牌完成结算`;
  $("rawValidRate").textContent = percent(metrics.modelEvents.length - metrics.fallbacks, metrics.modelEvents.length);
  $("rawValidDetail").textContent = `${metrics.modelEvents.length - metrics.fallbacks} / ${metrics.modelEvents.length} 次可直接执行`;
  $("fallbackRate").textContent = percent(metrics.fallbacks, metrics.modelEvents.length);
  $("fallbackDetail").textContent = `${metrics.fallbacks} 次确定性兜底`;
  $("chipConservation").textContent = percent(metrics.conserved, metrics.completed);
  $("chipDetail").textContent = `${metrics.conserved} / ${metrics.completed} 手检查通过`;
  const average = metrics.latencies.length
    ? metrics.latencies.reduce((sum, value) => sum + value, 0) / metrics.latencies.length
    : null;
  $("latencyAvg").textContent = average === null ? "—" : `${average.toFixed(1)} ms`;
  const p95 = percentile(metrics.latencies, 0.95);
  $("latencyP95").textContent = p95 === null ? "无模型耗时记录" : `P95 ${p95.toFixed(1)} ms`;
  $("truncationCount").textContent = String(metrics.truncations);
  $("truncationDetail").textContent = metrics.truncations ? "需要检查上下文上限" : "所有模型输入均完整";
}

function renderHandPicker() {
  $("handSelect").innerHTML = state.hands.map((hand, index) => {
    const modelSeat = hand.model_seat || "—";
    const winner = (hand.winners || []).join(", ") || "—";
    return `<option value="${index}">Hand #${escapeHtml(hand.hand_id)} · Agent ${escapeHtml(modelSeat)} · Winner ${escapeHtml(winner)}</option>`;
  }).join("");
  $("handSelect").value = String(state.handIndex);
}

function renderTable() {
  const hand = currentHand();
  const event = currentEvent();
  if (!hand) return;
  const table = deriveTable(hand, state.stepIndex);
  const holeCards = hand.private_audit?.hole_cards || {};
  $("streetBadge").textContent = STREET_LABELS[event?.street] || "等待开始";
  $("potValue").textContent = `${table.pot.toFixed(1)}bb`;
  $("currentEventText").textContent = event
    ? `${event.position || event.actor_seat || "引擎"} · ${formatAction(event)}`
    : "等待事件";
  $("boardCards").innerHTML = table.board.map((card) => cardHtml(card)).join("") || '<span class="muted">公共牌尚未发出</span>';

  const orderedSeats = Object.keys(table.seats).sort((a, b) => {
    return POSITION_ORDER.indexOf(table.positions[a]) - POSITION_ORDER.indexOf(table.positions[b]);
  });
  $("seatLayer").innerHTML = orderedSeats.map((seat) => {
    const info = table.seats[seat];
    const reveal = state.reviewMode || seat === hand.model_seat;
    const cards = holeCards[seat] || [];
    const classes = ["seat"];
    if (seat === event?.actor_seat) classes.push("active");
    if (info.folded) classes.push("folded");
    if (seat === hand.model_seat) classes.push("model-seat");
    const cardsHtml = cards.length
      ? cards.map((card) => cardHtml(card, !reveal)).join("")
      : `${cardHtml(null, true)}${cardHtml(null, true)}`;
    return `<div class="${classes.join(" ")}" data-pos="${escapeHtml(info.position)}">
      <div class="seat-head"><strong>${escapeHtml(info.position)} · ${escapeHtml(seat)}</strong><span class="seat-stack">${info.stack.toFixed(1)}bb</span></div>
      <div class="cards">${cardsHtml}</div>
      <div class="seat-action">${escapeHtml(info.action)}</div>
    </div>`;
  }).join("");

  $("privacyBanner").innerHTML = state.reviewMode
    ? "<span>👁 复盘视角</span> 本手结束后可查看全部底牌；这些数据从未进入模型输入"
    : "<span>🔒 玩家视角</span> 仅显示 Agent 当时可见的手牌与已发公共牌";
}

function stringifyModelInput(modelInput) {
  if (!modelInput) return "当前步骤不是模型决策。";
  if (typeof modelInput === "string") return modelInput;
  const parts = [];
  if (modelInput.instruction) parts.push(`【指令】\n${modelInput.instruction}`);
  if (modelInput.input) parts.push(`【输入】\n${modelInput.input}`);
  return parts.length ? parts.join("\n\n") : JSON.stringify(modelInput, null, 2);
}

function renderDecision() {
  const event = currentEvent();
  const visible = event?.visible_state;
  $("detailStreet").textContent = STREET_LABELS[event?.street] || "—";
  $("detailActor").textContent = event?.actor_seat ? `${event.position || "—"} · ${event.actor_seat}` : "引擎事件";
  $("detailLegal").textContent = visible?.legal_actions?.join(" / ") || "—";
  $("detailRaw").textContent = event?.raw_output ?? "—";
  $("detailParsed").textContent = event?.raw_output == null
    ? "—"
    : event.used_fallback ? "解析失败或动作非法" : formatAction(event);
  $("detailExecuted").textContent = formatAction(event);
  $("detailFallback").textContent = event?.used_fallback ? "是 ⚠" : "否";
  $("detailFallback").className = event?.used_fallback ? "danger-text" : "success-text";
  $("detailLatency").textContent = event?.decision_latency_ms == null ? "—" : `${number(event.decision_latency_ms).toFixed(1)} ms`;
  $("detailTokens").textContent = event?.input_tokens == null
    ? "—"
    : `${event.input_tokens} tokens · ${event.input_truncated ? "发生截断" : "未截断"}`;
  $("decisionSource").textContent = event?.source || "engine";
  $("decisionSource").className = `source-badge${String(event?.source).startsWith("scripted") ? " scripted" : ""}`;
  $("modelInput").textContent = stringifyModelInput(event?.model_input);
  $("fallbackReason").classList.toggle("hidden", !event?.used_fallback);
  $("fallbackReason").textContent = event?.used_fallback ? `兜底原因：${event.fallback_reason || "原始输出无法解析或不合法"}` : "";
}

function renderTimeline() {
  const hand = currentHand();
  const events = hand?.events || [];
  $("stepRange").max = String(Math.max(0, events.length - 1));
  $("stepRange").value = String(state.stepIndex);
  $("stepCounter").textContent = events.length ? `${state.stepIndex + 1} / ${events.length}` : "0 / 0";
  $("timeline").innerHTML = events.map((event, index) => {
    const classes = ["timeline-step"];
    if (event.source === "model") classes.push("model");
    if (index === state.stepIndex) classes.push("active");
    const title = `${STREET_LABELS[event.street] || event.street} · ${event.position || "引擎"} · ${formatAction(event)}`;
    return `<button class="${classes.join(" ")}" type="button" data-step="${index}" title="${escapeHtml(title)}">${index + 1}</button>`;
  }).join("");
  const activeStep = $("timeline").querySelector(".active");
  if (activeStep) {
    $("timeline").scrollLeft = Math.max(0, activeStep.offsetLeft - $("timeline").clientWidth / 2);
  }

  $("actionLog").innerHTML = events.map((event, index) => {
    const current = index === state.stepIndex ? " current" : "";
    return `<div class="log-row${current}" data-step="${index}">
      <span>#${index + 1}</span>
      <span>${escapeHtml(STREET_LABELS[event.street] || event.street)}</span>
      <strong>${escapeHtml(event.position || event.actor_seat || "引擎")}</strong>
      <span>${escapeHtml(formatAction(event))}</span>
      <span class="log-source">${escapeHtml(event.source)}</span>
    </div>`;
  }).join("");
  const currentRow = $("actionLog").querySelector(".current");
  if (currentRow) {
    $("actionLog").scrollTop = Math.max(0, currentRow.offsetTop - $("actionLog").clientHeight / 2);
  }
}

function renderSettlement() {
  const hand = currentHand();
  if (!hand) return;
  const starting = number(hand.config?.starting_stack_bb, 100);
  const rows = Object.entries(hand.final_stacks_bb || {}).map(([seat, stack]) => {
    const value = number(stack);
    const net = value - starting;
    const marker = seat === hand.model_seat ? " · AGENT" : "";
    return `<div><span>${escapeHtml(seat)}${marker}</span> <strong>${value.toFixed(1)}bb</strong> <span class="muted">(${net >= 0 ? "+" : ""}${net.toFixed(1)})</span></div>`;
  }).join("");
  $("settlement").innerHTML = `<div>胜者：<strong>${escapeHtml((hand.winners || []).join(", ") || "—")}</strong></div>
    <div>筹码守恒：<strong>${hand.audit?.chip_conservation ? "通过 ✓" : "失败 ✕"}</strong></div>
    <div>牌面唯一性：<strong>${hand.audit?.cards_unique ? "通过 ✓" : "失败 ✕"}</strong></div>
    <hr>${rows}`;
  const verified = hand.audit?.chip_conservation && hand.audit?.cards_unique;
  $("replayAuditBadge").textContent = verified ? "回放审计通过" : "回放审计异常";
  $("replayAuditBadge").className = `audit-badge${verified ? "" : " failed"}`;
}

function renderProfitChart() {
  const svg = $("profitChart");
  if (!state.hands.length) return;
  let cumulative = 0;
  const values = [0];
  state.hands.forEach((hand) => {
    const starting = number(hand.config?.starting_stack_bb, 100);
    cumulative += number(hand.final_stacks_bb?.[hand.model_seat], starting) - starting;
    values.push(cumulative);
  });
  const width = 800;
  const height = 220;
  const pad = 34;
  const min = Math.min(0, ...values);
  const max = Math.max(0, ...values);
  const span = Math.max(1, max - min);
  const x = (index) => pad + index * (width - 2 * pad) / Math.max(1, values.length - 1);
  const y = (value) => height - pad - (value - min) * (height - 2 * pad) / span;
  const points = values.map((value, index) => `${x(index)},${y(value)}`).join(" ");
  const area = `${pad},${height - pad} ${points} ${width - pad},${height - pad}`;
  svg.innerHTML = `<line x1="${pad}" y1="${y(0)}" x2="${width - pad}" y2="${y(0)}" stroke="rgba(255,255,255,.18)" stroke-dasharray="5 5" />
    <polygon points="${area}" fill="rgba(43,214,143,.08)" />
    <polyline points="${points}" fill="none" stroke="#2bd68f" stroke-width="3" stroke-linejoin="round" />
    <circle cx="${x(values.length - 1)}" cy="${y(values.at(-1))}" r="5" fill="#f2c56d" />
    <text x="${pad}" y="20" fill="#8fa89b" font-size="11">${max.toFixed(1)}bb</text>
    <text x="${pad}" y="${height - 8}" fill="#8fa89b" font-size="11">${min.toFixed(1)}bb</text>
    <text x="${width - pad}" y="20" text-anchor="end" fill="#f2c56d" font-size="12">最终 ${values.at(-1).toFixed(1)}bb</text>`;
}

function renderActionDistribution() {
  const events = computeMetrics(state.hands).modelEvents;
  const counts = { fold: 0, check: 0, call: 0, raise: 0, allin: 0 };
  events.forEach((event) => { counts[actionKind(event.action)] = (counts[actionKind(event.action)] || 0) + 1; });
  const max = Math.max(1, ...Object.values(counts));
  $("actionDistribution").innerHTML = Object.entries(counts).map(([action, count]) => {
    return `<div class="dist-row"><span>${ACTION_LABELS[action] || action}</span><div class="dist-track"><div class="dist-fill" style="width:${100 * count / max}%"></div></div><strong>${count}</strong></div>`;
  }).join("");
}

function renderAll() {
  renderStats();
  renderHandPicker();
  renderTable();
  renderDecision();
  renderTimeline();
  renderSettlement();
  renderProfitChart();
  renderActionDistribution();
  $("playerViewBtn").classList.toggle("active", !state.reviewMode);
  $("reviewViewBtn").classList.toggle("active", state.reviewMode);
  const hand = currentHand();
  $("runMeta").textContent = `· ${state.hands.length} 手牌 · 当前 Hand #${hand?.hand_id ?? "—"}`;
  $("dataSourceLabel").textContent = `数据源：${state.source || "本地数据"}`;
}

function setStep(index) {
  const count = currentHand()?.events?.length || 0;
  state.stepIndex = Math.max(0, Math.min(number(index), Math.max(0, count - 1)));
  renderTable();
  renderDecision();
  renderTimeline();
}

function stopPlayback() {
  if (state.playTimer) window.clearInterval(state.playTimer);
  state.playTimer = null;
  $("playBtn").textContent = "▶";
  $("playBtn").setAttribute("aria-label", "播放");
}

function togglePlayback() {
  if (state.playTimer) {
    stopPlayback();
    return;
  }
  const events = currentHand()?.events || [];
  if (state.stepIndex >= events.length - 1) setStep(0);
  $("playBtn").textContent = "Ⅱ";
  $("playBtn").setAttribute("aria-label", "暂停");
  state.playTimer = window.setInterval(() => {
    if (state.stepIndex >= events.length - 1) {
      stopPlayback();
    } else {
      setStep(state.stepIndex + 1);
    }
  }, number($("speedSelect").value, 700));
}

function loadPayload(payload, sourceLabel) {
  const hands = Array.isArray(payload) ? payload : payload?.hands;
  if (!Array.isArray(hands) || !hands.length) throw new Error("文件中没有可识别的手牌记录");
  stopPlayback();
  state.hands = hands;
  state.summary = payload?.summary || {};
  state.source = sourceLabel || payload?.source || "本地导入";
  state.handIndex = 0;
  state.stepIndex = 0;
  $("runStatus").textContent = "回放数据已载入";
  renderAll();
}

function parseImportedFile(text) {
  const trimmed = text.trim();
  if (!trimmed) throw new Error("文件为空");
  if (trimmed.startsWith("[") || trimmed.startsWith("{")) {
    try {
      const parsed = JSON.parse(trimmed);
      if (Array.isArray(parsed) || parsed.hands) return parsed;
      if (parsed.events) return { hands: [parsed] };
    } catch (error) {
      if (!trimmed.includes("\n")) throw error;
    }
  }
  return { hands: trimmed.split(/\r?\n/).filter(Boolean).map((line) => JSON.parse(line)) };
}

function bindEvents() {
  $("handSelect").addEventListener("change", (event) => {
    stopPlayback();
    state.handIndex = number(event.target.value);
    state.stepIndex = 0;
    renderAll();
  });
  $("playerViewBtn").addEventListener("click", () => { state.reviewMode = false; renderTable(); renderAll(); });
  $("reviewViewBtn").addEventListener("click", () => { state.reviewMode = true; renderTable(); renderAll(); });
  $("prevBtn").addEventListener("click", () => { stopPlayback(); setStep(state.stepIndex - 1); });
  $("nextBtn").addEventListener("click", () => { stopPlayback(); setStep(state.stepIndex + 1); });
  $("playBtn").addEventListener("click", togglePlayback);
  $("stepRange").addEventListener("input", (event) => { stopPlayback(); setStep(event.target.value); });
  $("speedSelect").addEventListener("change", () => { if (state.playTimer) { stopPlayback(); togglePlayback(); } });
  $("timeline").addEventListener("click", (event) => {
    const button = event.target.closest("[data-step]");
    if (button) { stopPlayback(); setStep(button.dataset.step); }
  });
  $("actionLog").addEventListener("click", (event) => {
    const row = event.target.closest("[data-step]");
    if (row) { stopPlayback(); setStep(row.dataset.step); }
  });
  $("copyInputBtn").addEventListener("click", async () => {
    try {
      await navigator.clipboard.writeText($("modelInput").textContent);
      $("copyInputBtn").textContent = "已复制";
      window.setTimeout(() => { $("copyInputBtn").textContent = "复制"; }, 1200);
    } catch (_) {
      $("copyInputBtn").textContent = "复制失败";
    }
  });
  $("fileInput").addEventListener("change", async (event) => {
    const file = event.target.files?.[0];
    if (!file) return;
    try {
      loadPayload(parseImportedFile(await file.text()), file.name);
    } catch (error) {
      $("runStatus").textContent = `导入失败：${error.message}`;
    } finally {
      event.target.value = "";
    }
  });
  document.addEventListener("keydown", (event) => {
    if (["INPUT", "SELECT", "TEXTAREA"].includes(document.activeElement?.tagName)) return;
    if (event.key === "ArrowLeft") { stopPlayback(); setStep(state.stepIndex - 1); }
    if (event.key === "ArrowRight") { stopPlayback(); setStep(state.stepIndex + 1); }
    if (event.key === " ") { event.preventDefault(); togglePlayback(); }
  });
}

function boot() {
  bindEvents();
  try {
    loadPayload(window.POKER_DASHBOARD_DATA, window.POKER_DASHBOARD_DATA?.source || "内置回放");
  } catch (error) {
    $("runStatus").textContent = `无法载入数据：${error.message}`;
    $("runMeta").textContent = "请点击“导入 JSONL”选择 Agent 运行记录";
  }
}

document.addEventListener("DOMContentLoaded", boot);
