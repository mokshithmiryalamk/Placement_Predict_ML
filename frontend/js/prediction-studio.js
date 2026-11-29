/**
 * Placement Prediction Research Console - Prediction Studio
 * Stage 2: 8-Feature Profile Builder, Live FastAPI LightGBM Inference & Exploratory Heuristic
 * Strictly separates genuine ML inference from the client-side exploratory factor score.
 */

(function () {
  'use strict';

  const SUPPORTED_BRANCHES = ['CSE', 'IT', 'ECE', 'EEE', 'Mechanical', 'Civil'];

  const IMPLEMENTED_RESPONSE_SCHEMA = {
    status: 'success',
    model_version: 'LightGBM_Classifier_v1',
    predicted_class: 'integer (0: Not Placed, 1: Placed)',
    predicted_label: "string ('Not Placed' | 'Placed')",
    class_probability: 'float (probability of returned predicted_class)',
    placement_probability: 'float (probability of class 1: Placed)',
    schema_version: '1.0.0'
  };

  // Documented Baseline Default Profile
  const DEFAULT_PROFILE = {
    name: 'Default Balanced Baseline',
    branch: 'CSE',
    college_tier: '2',
    cgpa: 7.50,
    backlogs: 0,
    coding_skill_score: 70,
    communication_skill_score: 70,
    internships_count: 1,
    projects_count: 2
  };

  // Sample Profile Presets
  const PRESETS = {
    high: {
      name: 'High Experience Profile',
      branch: 'CSE',
      college_tier: '1',
      cgpa: 8.65,
      backlogs: 0,
      coding_skill_score: 88,
      communication_skill_score: 82,
      internships_count: 3,
      projects_count: 5
    },
    balanced: {
      name: 'Balanced Profile',
      branch: 'IT',
      college_tier: '2',
      cgpa: 7.45,
      backlogs: 1,
      coding_skill_score: 65,
      communication_skill_score: 68,
      internships_count: 1,
      projects_count: 2
    },
    atRisk: {
      name: 'At-Risk / Low Experience',
      branch: 'Mechanical',
      college_tier: '3',
      cgpa: 6.20,
      backlogs: 3,
      coding_skill_score: 42,
      communication_skill_score: 50,
      internships_count: 0,
      projects_count: 1
    }
  };

  // State object mirroring the 8 features (initialized to High Experience Preset)
  const state = { ...PRESETS.high };

  // Live inference lifecycle state
  let controlsBound = false;
  let isRequestInFlight = false;
  let activeAbortController = null;
  let requestSeq = 0;
  let hasCompletedPrediction = false;

  /**
   * Transparent Heuristic Factor Calculation (Preserved Unchanged)
   * Linear composite index strictly bounded between 0 and 100 based on SHAP feature weights.
   * Explicitly labeled as an exploratory readiness score, NOT a model prediction probability.
   */
  function calculateHeuristicIndex() {
    let backlogScore = 30;
    if (state.backlogs === 1) backlogScore = 18;
    else if (state.backlogs === 2) backlogScore = 8;
    else if (state.backlogs >= 3) backlogScore = Math.max(0, 4 - state.backlogs);

    const internshipScore = Math.min(20, state.internships_count * 5);
    const projectScore = Math.min(15, state.projects_count * 3);
    const codingScore = (state.coding_skill_score / 100) * 15;
    const commScore = (state.communication_skill_score / 100) * 10;

    const cgpaNormalized = Math.max(0, Math.min(1, (state.cgpa - 5.0) / 5.0));
    const cgpaScore = cgpaNormalized * 8;
    const tierScore = state.college_tier === '1' ? 2 : (state.college_tier === '2' ? 1 : 0.5);

    const totalScore = Math.round(backlogScore + internshipScore + projectScore + codingScore + commScore + cgpaScore + tierScore);
    const clampedScore = Math.max(5, Math.min(98, totalScore));

    return {
      total: clampedScore,
      breakdown: {
        backlogs: Math.round(backlogScore),
        internships: Math.round(internshipScore),
        projects: Math.round(projectScore),
        coding: Math.round(codingScore),
        comm: Math.round(commScore),
        academics: Math.round(cgpaScore + tierScore)
      }
    };
  }

  /**
   * Build exact 8-feature JSON payload matching src/api/schemas.py
   */
  function buildPredictPayload() {
    return {
      branch: String(state.branch),
      college_tier: parseInt(state.college_tier, 10),
      cgpa: Number(parseFloat(state.cgpa).toFixed(2)),
      backlogs: parseInt(state.backlogs, 10),
      coding_skill_score: Number(state.coding_skill_score),
      communication_skill_score: Number(state.communication_skill_score),
      internships_count: parseInt(state.internships_count, 10),
      projects_count: parseInt(state.projects_count, 10)
    };
  }

  /**
   * Client-side validation matching backend Pydantic constraints
   */
  function validatePayload(payload) {
    if (!SUPPORTED_BRANCHES.includes(payload.branch)) {
      return 'Selected branch is not among the 6 supported categories.';
    }
    if (!Number.isInteger(payload.college_tier) || payload.college_tier < 1 || payload.college_tier > 3) {
      return 'College tier must be an integer between 1 and 3.';
    }
    if (!Number.isFinite(payload.cgpa) || payload.cgpa < 5.0 || payload.cgpa > 10.0) {
      return 'CGPA must be a finite number between 5.00 and 10.00.';
    }
    if (!Number.isInteger(payload.backlogs) || payload.backlogs < 0 || payload.backlogs > 5) {
      return 'Active backlogs must be an integer between 0 and 5.';
    }
    if (!Number.isFinite(payload.coding_skill_score) || payload.coding_skill_score < 0 || payload.coding_skill_score > 100) {
      return 'Coding assessment score must be between 0 and 100.';
    }
    if (!Number.isFinite(payload.communication_skill_score) || payload.communication_skill_score < 0 || payload.communication_skill_score > 100) {
      return 'Communication score must be between 0 and 100.';
    }
    if (!Number.isInteger(payload.internships_count) || payload.internships_count < 0 || payload.internships_count > 8) {
      return 'Internships count must be an integer between 0 and 8.';
    }
    if (!Number.isInteger(payload.projects_count) || payload.projects_count < 0 || payload.projects_count > 9) {
      return 'Projects count must be an integer between 0 and 9.';
    }
    return null;
  }

  /**
   * Validate backend response contract
   */
  function validateApiResponse(data) {
    if (!data || typeof data !== 'object') return false;
    if (data.status !== 'success') return false;
    if (typeof data.model_version !== 'string' || !data.model_version) return false;
    if (data.predicted_class !== 0 && data.predicted_class !== 1) return false;
    if (data.predicted_label !== 'Placed' && data.predicted_label !== 'Not Placed') return false;
    if (typeof data.class_probability !== 'number' || !Number.isFinite(data.class_probability) || data.class_probability < 0 || data.class_probability > 1) return false;
    if (typeof data.placement_probability !== 'number' || !Number.isFinite(data.placement_probability) || data.placement_probability < 0 || data.placement_probability > 1) return false;
    if (typeof data.schema_version !== 'string' || !data.schema_version) return false;
    return true;
  }

  function formatPercent(prob) {
    return `${(prob * 100).toFixed(2)}% (${prob.toFixed(6)})`;
  }

  function setMlStatus(mode, badgeText, timeText) {
    const bar = document.getElementById('ml-status-bar');
    const textEl = document.getElementById('ml-status-text');
    const timeEl = document.getElementById('ml-status-time');
    if (bar) {
      bar.classList.remove('is-loading', 'is-success', 'is-stale', 'is-error');
      if (mode) bar.classList.add(`is-${mode}`);
    }
    if (textEl) textEl.textContent = badgeText;
    if (timeEl) timeEl.textContent = timeText;
  }

  function setLoadingState(loading) {
    isRequestInFlight = loading;
    const btn = document.getElementById('btn-test-profile');
    if (btn) {
      btn.disabled = loading;
      btn.setAttribute('aria-busy', loading ? 'true' : 'false');
      btn.innerHTML = loading
        ? '<span class="btn-action-icon" aria-hidden="true">⏳</span> Running Inference...'
        : '<span class="btn-action-icon" aria-hidden="true">⚡</span> Test Candidate Profile';
    }
  }

  function hideErrorBox() {
    const box = document.getElementById('ml-error-box');
    const msg = document.getElementById('ml-error-msg');
    if (box) box.hidden = true;
    if (msg) msg.textContent = '';
  }

  function showErrorBox(message) {
    const box = document.getElementById('ml-error-box');
    const msg = document.getElementById('ml-error-msg');
    if (msg) msg.textContent = message;
    if (box) box.hidden = false;
  }

  function renderPredictionResult(data) {
    const labelEl = document.getElementById('ml-predicted-label');
    const classSubEl = document.getElementById('ml-predicted-class-sub');
    const placementProbEl = document.getElementById('ml-placement-prob');
    const classProbEl = document.getElementById('ml-class-prob');
    const versionEl = document.getElementById('ml-model-version-val');
    const schemaEl = document.getElementById('ml-schema-version-sub');
    const modelBadgeEl = document.getElementById('ml-model-badge');
    const outcomeTile = labelEl ? labelEl.closest('.ml-metric-tile--outcome') : null;
    const staleEl = document.getElementById('ml-stale-notice');

    if (staleEl) staleEl.hidden = true;
    hideErrorBox();

    if (labelEl) labelEl.textContent = data.predicted_label;
    if (classSubEl) classSubEl.textContent = `Class ${data.predicted_class} (0 = Not Placed, 1 = Placed)`;
    if (placementProbEl) placementProbEl.textContent = formatPercent(data.placement_probability);
    if (classProbEl) classProbEl.textContent = formatPercent(data.class_probability);
    if (versionEl) versionEl.textContent = data.model_version;
    if (schemaEl) schemaEl.textContent = `Schema v${data.schema_version}`;
    if (modelBadgeEl) modelBadgeEl.textContent = data.model_version;

    if (outcomeTile) {
      outcomeTile.classList.remove('is-placed', 'is-not-placed');
      outcomeTile.classList.add(data.predicted_class === 1 ? 'is-placed' : 'is-not-placed');
    }

    const respBadge = document.getElementById('api-response-badge');
    const respLabel = document.getElementById('api-response-mode-label');
    const respCode = document.getElementById('api-json-response');
    if (respBadge) respBadge.textContent = 'Latest Server Response (JSON)';
    if (respLabel) respLabel.textContent = 'Live API Output';
    if (respCode) respCode.textContent = JSON.stringify(data, null, 2);

    hasCompletedPrediction = true;
    const now = new Date();
    const timeStr = now.toLocaleTimeString([], { hour: '2-digit', minute: '2-digit', second: '2-digit' });
    setMlStatus('success', 'LIVE INFERENCE COMPLETE', `Evaluated at ${timeStr}`);
  }

  function resetLivePredictionPanel() {
    const labelEl = document.getElementById('ml-predicted-label');
    const classSubEl = document.getElementById('ml-predicted-class-sub');
    const placementProbEl = document.getElementById('ml-placement-prob');
    const classProbEl = document.getElementById('ml-class-prob');
    const versionEl = document.getElementById('ml-model-version-val');
    const schemaEl = document.getElementById('ml-schema-version-sub');
    const outcomeTile = labelEl ? labelEl.closest('.ml-metric-tile--outcome') : null;
    const staleEl = document.getElementById('ml-stale-notice');

    if (staleEl) staleEl.hidden = true;
    hideErrorBox();

    if (labelEl) labelEl.textContent = '—';
    if (classSubEl) classSubEl.textContent = 'Awaiting live inference';
    if (placementProbEl) placementProbEl.textContent = '—';
    if (classProbEl) classProbEl.textContent = '—';
    if (versionEl) versionEl.textContent = '—';
    if (schemaEl) schemaEl.textContent = 'Stateless FastAPI endpoint';
    if (outcomeTile) outcomeTile.classList.remove('is-placed', 'is-not-placed');

    const respBadge = document.getElementById('api-response-badge');
    const respLabel = document.getElementById('api-response-mode-label');
    const respCode = document.getElementById('api-json-response');
    if (respBadge) respBadge.textContent = 'Response Schema (v1.0.0)';
    if (respLabel) respLabel.textContent = 'Implemented Contract';
    if (respCode) respCode.textContent = JSON.stringify(IMPLEMENTED_RESPONSE_SCHEMA, null, 2);

    hasCompletedPrediction = false;
    setMlStatus('', 'READY FOR LIVE INFERENCE', 'Click Test Candidate Profile');
  }

  /**
   * Cancel any in-flight request and mark previous predictions outdated on profile edit
   */
  function invalidateLivePrediction() {
    requestSeq += 1;
    if (activeAbortController) {
      activeAbortController.abort();
      activeAbortController = null;
    }
    if (isRequestInFlight) {
      setLoadingState(false);
    }
    hideErrorBox();

    const staleEl = document.getElementById('ml-stale-notice');
    if (hasCompletedPrediction) {
      if (staleEl) staleEl.hidden = false;
      setMlStatus('stale', 'OUTDATED RESULT — PROFILE MODIFIED', 'Click Test Candidate Profile to update');
    } else {
      if (staleEl) staleEl.hidden = true;
      setMlStatus('', 'READY FOR LIVE INFERENCE', 'Click Test Candidate Profile');
    }
  }

  /**
   * Execute live POST /api/v1/predict request against FastAPI backend
   */
  async function runLivePrediction() {
    if (isRequestInFlight) return;

    const payload = buildPredictPayload();
    const validationError = validatePayload(payload);
    if (validationError) {
      setMlStatus('error', 'INPUT VALIDATION ERROR', 'Check profile fields');
      showErrorBox(validationError);
      return;
    }

    const config = window.PlacementConfig;
    const predictUrl = config && typeof config.getApiUrl === 'function'
      ? config.getApiUrl('predict')
      : null;

    if (!predictUrl) {
      setMlStatus('error', 'BACKEND URL NOT CONFIGURED', 'Live inference unavailable');
      showErrorBox('Production inference API URL is not configured yet. Local development expects http://127.0.0.1:8000.');
      return;
    }

    const timeoutMs = (config && config.REQUEST_TIMEOUT_MS) || 45000;
    const mySeq = ++requestSeq;
    const controller = new AbortController();
    activeAbortController = controller;
    let timedOut = false;

    const timeoutId = setTimeout(() => {
      timedOut = true;
      controller.abort();
    }, timeoutMs);

    hideErrorBox();
    const staleEl = document.getElementById('ml-stale-notice');
    if (staleEl) staleEl.hidden = true;

    setLoadingState(true);
    setMlStatus('loading', 'RUNNING LIVE INFERENCE…', 'Waiting for FastAPI response (cold starts may take ~30s)');

    try {
      const response = await fetch(predictUrl, {
        method: 'POST',
        headers: {
          'Content-Type': 'application/json',
          'Accept': 'application/json'
        },
        body: JSON.stringify(payload),
        signal: controller.signal
      });

      if (mySeq !== requestSeq) return;

      let data = null;
      try {
        data = await response.json();
      } catch (parseErr) {
        data = null;
      }

      if (mySeq !== requestSeq) return;

      if (!response.ok) {
        if (response.status === 422) {
          const detailMsg = data && Array.isArray(data.detail) && data.detail[0]?.msg
            ? `Validation rejected by server: ${data.detail[0].msg}`
            : 'Input validation rejected by server (HTTP 422).';
          setMlStatus('error', 'VALIDATION ERROR (422)', 'Correct inputs and retry');
          showErrorBox(detailMsg);
          return;
        }
        if (response.status === 503) {
          setMlStatus('error', 'MODEL UNAVAILABLE (503)', 'Backend model not ready');
          showErrorBox('The backend inference model is currently unavailable (HTTP 503). Please retry shortly.');
          return;
        }
        setMlStatus('error', `SERVER ERROR (${response.status})`, 'Inference failed');
        showErrorBox(`Backend returned an unexpected error (HTTP ${response.status}).`);
        return;
      }

      if (!validateApiResponse(data)) {
        setMlStatus('error', 'INVALID API RESPONSE', 'Schema verification failed');
        showErrorBox('Received an invalid response structure from the inference server.');
        return;
      }

      renderPredictionResult(data);
    } catch (err) {
      if (mySeq !== requestSeq) return;

      if (err && err.name === 'AbortError') {
        if (timedOut) {
          setMlStatus('error', 'REQUEST TIMED OUT', `Exceeded ${Math.round(timeoutMs / 1000)}s limit`);
          showErrorBox('The inference request timed out. The backend may be waking up from a cold start—please retry.');
        }
        return;
      }

      setMlStatus('error', 'BACKEND UNREACHABLE', 'Live inference unavailable');
      showErrorBox('Unable to reach the FastAPI inference server. Ensure the backend is running and retry.');
    } finally {
      clearTimeout(timeoutId);
      if (mySeq === requestSeq) {
        activeAbortController = null;
        setLoadingState(false);
      }
    }
  }

  /**
   * Update Form Inputs with Current State
   */
  function syncFormInputs() {
    const branchSelect = document.getElementById('input-branch');
    if (branchSelect) branchSelect.value = state.branch;

    const tierRadios = document.querySelectorAll('input[name="input-tier"]');
    tierRadios.forEach((r) => {
      r.checked = r.value === state.college_tier;
    });

    const cgpaInput = document.getElementById('input-cgpa');
    const cgpaSlider = document.getElementById('slider-cgpa');
    if (cgpaInput) cgpaInput.value = state.cgpa.toFixed(2);
    if (cgpaSlider) cgpaSlider.value = state.cgpa;

    const backlogsInput = document.getElementById('input-backlogs');
    if (backlogsInput) {
      backlogsInput.value = state.backlogs;
      backlogsInput.setAttribute('aria-valuenow', state.backlogs);
    }

    const codingInput = document.getElementById('input-coding');
    const codingSlider = document.getElementById('slider-coding');
    if (codingInput) codingInput.value = state.coding_skill_score;
    if (codingSlider) codingSlider.value = state.coding_skill_score;

    const commInput = document.getElementById('input-comm');
    const commSlider = document.getElementById('slider-comm');
    if (commInput) commInput.value = state.communication_skill_score;
    if (commSlider) commSlider.value = state.communication_skill_score;

    const internshipsInput = document.getElementById('input-internships');
    if (internshipsInput) {
      internshipsInput.value = state.internships_count;
      internshipsInput.setAttribute('aria-valuenow', state.internships_count);
    }

    const projectsInput = document.getElementById('input-projects');
    if (projectsInput) {
      projectsInput.value = state.projects_count;
      projectsInput.setAttribute('aria-valuenow', state.projects_count);
    }
  }

  /**
   * Update Heuristic Exploration Display
   */
  function updateExplorationDisplay(isManualTest = false, customStatusText = null) {
    const res = calculateHeuristicIndex();

    const scoreValEl = document.getElementById('heuristic-score-val');
    const scoreFillEl = document.getElementById('heuristic-score-fill');
    const scoreTierEl = document.getElementById('heuristic-tier-label');

    if (scoreValEl) scoreValEl.textContent = res.total;
    if (scoreFillEl) {
      const circ = 2 * Math.PI * 45;
      const offset = circ - (res.total / 100) * circ;
      scoreFillEl.style.strokeDashoffset = offset;
    }

    let tierLabel = 'Lower Readiness Band (Exploratory)';
    let tierColor = 'var(--color-warning)';
    let bandPillText = 'Developing Readiness';

    if (res.total >= 75) {
      tierLabel = 'High Readiness Band (Exploratory)';
      tierColor = 'var(--color-success)';
      bandPillText = 'High Readiness';
    } else if (res.total >= 50) {
      tierLabel = 'Moderate Readiness Band (Exploratory)';
      tierColor = 'var(--color-accent-hover)';
      bandPillText = 'Moderate Readiness';
    }

    if (scoreTierEl) {
      scoreTierEl.textContent = tierLabel;
      scoreTierEl.style.color = tierColor;
    }

    const bd = res.breakdown;
    setBarWidth('bar-bd-backlogs', (bd.backlogs / 30) * 100, `${bd.backlogs} / 30 pts`);
    setBarWidth('bar-bd-internships', (bd.internships / 20) * 100, `${bd.internships} / 20 pts`);
    setBarWidth('bar-bd-projects', (bd.projects / 15) * 100, `${bd.projects} / 15 pts`);
    setBarWidth('bar-bd-coding', (bd.coding / 15) * 100, `${bd.coding} / 15 pts`);
    setBarWidth('bar-bd-comm', (bd.comm / 10) * 100, `${bd.comm} / 10 pts`);
    setBarWidth('bar-bd-academics', (bd.academics / 10) * 100, `${bd.academics} / 10 pts`);

    const summaryCard = document.getElementById('eval-summary-card');
    const summaryPill = document.getElementById('eval-summary-band-pill');
    const summaryDesc = document.getElementById('eval-summary-desc');

    if (summaryPill) summaryPill.textContent = bandPillText;

    if (summaryDesc) {
      let topFactor = 'Backlogs Clearance';
      let topPts = bd.backlogs;
      if (bd.internships > topPts) { topFactor = 'Internships Experience'; topPts = bd.internships; }
      if (bd.projects > topPts) { topFactor = 'Projects Portfolio'; topPts = bd.projects; }
      if (bd.coding > topPts) { topFactor = 'Coding Skill Score'; topPts = bd.coding; }

      let growthNote = '';
      if (state.backlogs > 0) {
        growthNote = `Active backlogs (${state.backlogs}) impose a notable point deduction.`;
      } else if (state.internships_count === 0) {
        growthNote = 'Adding verified industry internships would maximize practical factor points.';
      } else if (state.projects_count < 2) {
        growthNote = 'Expanding hands-on technical project portfolio would strengthen readiness.';
      } else if (state.coding_skill_score < 60) {
        growthNote = 'Improving coding assessment score would elevate technical factor weight.';
      } else {
        growthNote = 'Candidate demonstrates well-rounded experiential and academic attributes.';
      }

      summaryDesc.textContent = `Profile evaluated: Primary factor is ${topFactor} (+${topPts} pts). ${growthNote} (Client-side heuristic simulation based on SHAP weights, not trained ML inference).`;
    }

    const statusBar = document.getElementById('eval-status-bar');
    const statusTimestamp = document.getElementById('eval-status-timestamp');
    if (statusTimestamp) {
      if (customStatusText) {
        statusTimestamp.textContent = customStatusText;
      } else if (isManualTest) {
        const now = new Date();
        const timeStr = now.toLocaleTimeString([], { hour: '2-digit', minute: '2-digit', second: '2-digit' });
        statusTimestamp.textContent = `Evaluated at ${timeStr} (Manual Test)`;
      } else {
        statusTimestamp.textContent = 'Live Evaluation Synchronized';
      }
    }

    if (isManualTest && statusBar && summaryCard) {
      statusBar.classList.add('is-evaluating');
      summaryCard.classList.add('is-highlighted');
      setTimeout(() => {
        statusBar.classList.remove('is-evaluating');
        summaryCard.classList.remove('is-highlighted');
      }, 700);
    }

    updateApiJsonPreview();
  }

  function setBarWidth(id, pct, label) {
    const bar = document.getElementById(id);
    if (bar) {
      bar.style.width = `${Math.min(100, Math.max(0, pct))}%`;
      const valEl = bar.closest('.factor-row')?.querySelector('.factor-row__val');
      if (valEl) valEl.textContent = label;
    }
  }

  /**
   * Live JSON Request Preview for POST /api/v1/predict
   */
  function updateApiJsonPreview() {
    const codeEl = document.getElementById('api-json-request');
    if (!codeEl) return;
    codeEl.textContent = JSON.stringify(buildPredictPayload(), null, 2);
  }

  /**
   * Reset candidate profile to documented baseline default
   */
  function resetProfile() {
    requestSeq += 1;
    if (activeAbortController) {
      activeAbortController.abort();
      activeAbortController = null;
    }
    if (isRequestInFlight) {
      setLoadingState(false);
    }

    Object.assign(state, DEFAULT_PROFILE);
    syncFormInputs();
    clearActivePresets();
    resetLivePredictionPanel();
    updateExplorationDisplay(false, 'Reset to baseline default profile');
  }

  function clearActivePresets() {
    document.querySelectorAll('.preset-pill-btn').forEach((b) => b.classList.remove('is-active'));
  }

  function fallbackCopyText(text, buttonEl) {
    try {
      const textarea = document.createElement('textarea');
      textarea.value = text;
      textarea.style.position = 'fixed';
      textarea.style.opacity = '0';
      textarea.style.left = '-9999px';
      document.body.appendChild(textarea);
      textarea.focus();
      textarea.select();
      const success = document.execCommand('copy');
      document.body.removeChild(textarea);

      if (success) {
        showCopyFeedback(buttonEl);
      }
    } catch (err) {
      console.warn('Fallback copy failed:', err);
    }
  }

  function showCopyFeedback(buttonEl) {
    if (!buttonEl) return;
    const originalText = buttonEl.textContent;
    buttonEl.textContent = '✓ Copied!';
    buttonEl.classList.add('is-copied');
    setTimeout(() => {
      buttonEl.textContent = originalText;
      buttonEl.classList.remove('is-copied');
    }, 1800);
  }

  function onProfileEdited() {
    clearActivePresets();
    invalidateLivePrediction();
    updateExplorationDisplay();
  }

  /**
   * Setup Event Listeners for Profile Controls & Presets
   */
  function setupControls() {
    if (controlsBound) return;
    controlsBound = true;

    document.querySelectorAll('.preset-pill-btn').forEach((btn) => {
      btn.addEventListener('click', () => {
        const key = btn.getAttribute('data-preset');
        if (PRESETS[key]) {
          Object.assign(state, PRESETS[key]);
          syncFormInputs();
          invalidateLivePrediction();
          updateExplorationDisplay(false, `Loaded ${PRESETS[key].name}`);

          document.querySelectorAll('.preset-pill-btn').forEach((b) => b.classList.remove('is-active'));
          btn.classList.add('is-active');
        }
      });
    });

    const testBtn = document.getElementById('btn-test-profile');
    if (testBtn) {
      testBtn.addEventListener('click', () => {
        updateExplorationDisplay(true);
        runLivePrediction();
      });
    }

    const retryBtn = document.getElementById('btn-retry-predict');
    if (retryBtn) {
      retryBtn.addEventListener('click', () => {
        runLivePrediction();
      });
    }

    const resetBtn = document.getElementById('btn-reset-profile');
    if (resetBtn) {
      resetBtn.addEventListener('click', () => {
        resetProfile();
      });
    }

    const branchSelect = document.getElementById('input-branch');
    if (branchSelect) {
      branchSelect.addEventListener('change', (e) => {
        state.branch = e.target.value;
        onProfileEdited();
      });
    }

    document.querySelectorAll('input[name="input-tier"]').forEach((r) => {
      r.addEventListener('change', (e) => {
        if (e.target.checked) {
          state.college_tier = e.target.value;
          onProfileEdited();
        }
      });
    });

    const cgpaInput = document.getElementById('input-cgpa');
    const cgpaSlider = document.getElementById('slider-cgpa');
    if (cgpaSlider && cgpaInput) {
      cgpaSlider.addEventListener('input', (e) => {
        state.cgpa = parseFloat(e.target.value);
        cgpaInput.value = state.cgpa.toFixed(2);
        onProfileEdited();
      });
      const handleCgpaChange = (e) => {
        const v = parseFloat(e.target.value);
        if (isNaN(v)) return;
        state.cgpa = Math.max(5.0, Math.min(10.0, v));
        cgpaSlider.value = state.cgpa;
        onProfileEdited();
      };
      cgpaInput.addEventListener('input', handleCgpaChange);
      cgpaInput.addEventListener('change', (e) => {
        handleCgpaChange(e);
        cgpaInput.value = state.cgpa.toFixed(2);
      });
    }

    const backlogsInput = document.getElementById('input-backlogs');
    const backlogsInc = document.getElementById('btn-backlogs-inc');
    const backlogsDec = document.getElementById('btn-backlogs-dec');
    if (backlogsInput && backlogsInc && backlogsDec) {
      const incBacklogs = () => {
        if (state.backlogs < 5) {
          state.backlogs++;
          backlogsInput.value = state.backlogs;
          backlogsInput.setAttribute('aria-valuenow', state.backlogs);
          onProfileEdited();
        }
      };
      const decBacklogs = () => {
        if (state.backlogs > 0) {
          state.backlogs--;
          backlogsInput.value = state.backlogs;
          backlogsInput.setAttribute('aria-valuenow', state.backlogs);
          onProfileEdited();
        }
      };

      backlogsInc.addEventListener('click', incBacklogs);
      backlogsDec.addEventListener('click', decBacklogs);

      backlogsInput.addEventListener('keydown', (e) => {
        if (e.key === 'ArrowUp') {
          e.preventDefault();
          incBacklogs();
        } else if (e.key === 'ArrowDown') {
          e.preventDefault();
          decBacklogs();
        }
      });
      backlogsInput.addEventListener('change', (e) => {
        let v = parseInt(e.target.value, 10);
        if (isNaN(v)) v = 0;
        state.backlogs = Math.max(0, Math.min(5, v));
        backlogsInput.value = state.backlogs;
        backlogsInput.setAttribute('aria-valuenow', state.backlogs);
        onProfileEdited();
      });
    }

    const codingInput = document.getElementById('input-coding');
    const codingSlider = document.getElementById('slider-coding');
    if (codingSlider && codingInput) {
      codingSlider.addEventListener('input', (e) => {
        state.coding_skill_score = parseInt(e.target.value, 10);
        codingInput.value = state.coding_skill_score;
        onProfileEdited();
      });
      const handleCodingChange = (e) => {
        const v = parseInt(e.target.value, 10);
        if (isNaN(v)) return;
        state.coding_skill_score = Math.max(0, Math.min(100, v));
        codingSlider.value = state.coding_skill_score;
        onProfileEdited();
      };
      codingInput.addEventListener('input', handleCodingChange);
      codingInput.addEventListener('change', (e) => {
        handleCodingChange(e);
        codingInput.value = state.coding_skill_score;
      });
    }

    const commInput = document.getElementById('input-comm');
    const commSlider = document.getElementById('slider-comm');
    if (commSlider && commInput) {
      commSlider.addEventListener('input', (e) => {
        state.communication_skill_score = parseInt(e.target.value, 10);
        commInput.value = state.communication_skill_score;
        onProfileEdited();
      });
      const handleCommChange = (e) => {
        const v = parseInt(e.target.value, 10);
        if (isNaN(v)) return;
        state.communication_skill_score = Math.max(0, Math.min(100, v));
        commSlider.value = state.communication_skill_score;
        onProfileEdited();
      };
      commInput.addEventListener('input', handleCommChange);
      commInput.addEventListener('change', (e) => {
        handleCommChange(e);
        commInput.value = state.communication_skill_score;
      });
    }

    const internshipsInput = document.getElementById('input-internships');
    const internshipsInc = document.getElementById('btn-internships-inc');
    const internshipsDec = document.getElementById('btn-internships-dec');
    if (internshipsInput && internshipsInc && internshipsDec) {
      const incInternships = () => {
        if (state.internships_count < 8) {
          state.internships_count++;
          internshipsInput.value = state.internships_count;
          internshipsInput.setAttribute('aria-valuenow', state.internships_count);
          onProfileEdited();
        }
      };
      const decInternships = () => {
        if (state.internships_count > 0) {
          state.internships_count--;
          internshipsInput.value = state.internships_count;
          internshipsInput.setAttribute('aria-valuenow', state.internships_count);
          onProfileEdited();
        }
      };

      internshipsInc.addEventListener('click', incInternships);
      internshipsDec.addEventListener('click', decInternships);

      internshipsInput.addEventListener('keydown', (e) => {
        if (e.key === 'ArrowUp') {
          e.preventDefault();
          incInternships();
        } else if (e.key === 'ArrowDown') {
          e.preventDefault();
          decInternships();
        }
      });
      internshipsInput.addEventListener('change', (e) => {
        let v = parseInt(e.target.value, 10);
        if (isNaN(v)) v = 0;
        state.internships_count = Math.max(0, Math.min(8, v));
        internshipsInput.value = state.internships_count;
        internshipsInput.setAttribute('aria-valuenow', state.internships_count);
        onProfileEdited();
      });
    }

    const projectsInput = document.getElementById('input-projects');
    const projectsInc = document.getElementById('btn-projects-inc');
    const projectsDec = document.getElementById('btn-projects-dec');
    if (projectsInput && projectsInc && projectsDec) {
      const incProjects = () => {
        if (state.projects_count < 9) {
          state.projects_count++;
          projectsInput.value = state.projects_count;
          projectsInput.setAttribute('aria-valuenow', state.projects_count);
          onProfileEdited();
        }
      };
      const decProjects = () => {
        if (state.projects_count > 0) {
          state.projects_count--;
          projectsInput.value = state.projects_count;
          projectsInput.setAttribute('aria-valuenow', state.projects_count);
          onProfileEdited();
        }
      };

      projectsInc.addEventListener('click', incProjects);
      projectsDec.addEventListener('click', decProjects);

      projectsInput.addEventListener('keydown', (e) => {
        if (e.key === 'ArrowUp') {
          e.preventDefault();
          incProjects();
        } else if (e.key === 'ArrowDown') {
          e.preventDefault();
          decProjects();
        }
      });
      projectsInput.addEventListener('change', (e) => {
        let v = parseInt(e.target.value, 10);
        if (isNaN(v)) v = 0;
        state.projects_count = Math.max(0, Math.min(9, v));
        projectsInput.value = state.projects_count;
        projectsInput.setAttribute('aria-valuenow', state.projects_count);
        onProfileEdited();
      });
    }

    const copyBtn = document.getElementById('btn-copy-json');
    if (copyBtn) {
      copyBtn.addEventListener('click', () => {
        const codeEl = document.getElementById('api-json-request');
        if (!codeEl) return;
        const text = codeEl.textContent;

        if (navigator.clipboard && navigator.clipboard.writeText) {
          navigator.clipboard.writeText(text)
            .then(() => showCopyFeedback(copyBtn))
            .catch(() => fallbackCopyText(text, copyBtn));
        } else {
          fallbackCopyText(text, copyBtn);
        }
      });
    }
  }

  /**
   * Initialization
   */
  function init() {
    syncFormInputs();
    updateExplorationDisplay();
    setupControls();
  }

  document.addEventListener('DOMContentLoaded', init);

  // Export for testing
  const root = typeof window !== 'undefined' ? window : (typeof global !== 'undefined' ? global : this);
  root.PredictionStudio = {
    init: init,
    state: state,
    calculateHeuristicIndex: calculateHeuristicIndex,
    buildPredictPayload: buildPredictPayload,
    validatePayload: validatePayload,
    validateApiResponse: validateApiResponse,
    runLivePrediction: runLivePrediction,
    presets: PRESETS,
    defaultProfile: DEFAULT_PROFILE,
    resetProfile: resetProfile,
    testProfile: () => {
      updateExplorationDisplay(true);
      return runLivePrediction();
    }
  };
})();
