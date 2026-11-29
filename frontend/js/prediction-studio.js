/**
 * Placement Prediction Research Console - Prediction Studio
 * Stage 4: 8-Feature Profile Builder, Heuristic Exploration Sandbox & Live API Inspector
 * Strictly distinguishes heuristic factor exploration from genuine ML inference.
 */

(function () {
  'use strict';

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

  /**
   * Transparent Heuristic Factor Calculation
   * Linear composite index strictly bounded between 0 and 100 based on SHAP feature weights.
   * Explicitly labeled as an exploratory readiness score, NOT a model prediction probability.
   * 
   * DIRECTIONAL ASSUMPTION DOCUMENTATION:
   * Mean Absolute SHAP values quantify feature attribution magnitude only, not polarity,
   * directionality or causality. For this interactive client-side exploration tool, intuitive
   * user-facing directional assumptions are applied (treating higher technical skills,
   * internships, projects, and zero backlogs as positive contributors).
   * This formula does NOT execute a trained model and is NOT a validated prediction.
   */
  function calculateHeuristicIndex() {
    // 1. Backlogs penalty (weight: ~30 pts)
    // 0 backlogs = 30 pts, 1 = 18 pts, 2 = 8 pts, 3+ = 0 pts
    let backlogScore = 30;
    if (state.backlogs === 1) backlogScore = 18;
    else if (state.backlogs === 2) backlogScore = 8;
    else if (state.backlogs >= 3) backlogScore = Math.max(0, 4 - state.backlogs);

    // 2. Practical Experience (Internships & Projects) (weight: ~35 pts)
    // Internships (0-8 max, capped at 4 for scoring): max 20 pts (5 pts per internship up to 4)
    const internshipScore = Math.min(20, state.internships_count * 5);
    // Projects (0-9 max, capped at 5 for scoring): max 15 pts (3 pts per project up to 5)
    const projectScore = Math.min(15, state.projects_count * 3);

    // 3. Technical & Soft Skills (Coding & Comm) (weight: ~25 pts)
    // Coding Score (0-100): max 15 pts
    const codingScore = (state.coding_skill_score / 100) * 15;
    // Communication Score (0-100): max 10 pts
    const commScore = (state.communication_skill_score / 100) * 10;

    // 4. Academic Baseline (CGPA & Tier) (weight: ~10 pts)
    // CGPA normalized (5.0 to 10.0 scale): max 8 pts
    const cgpaNormalized = Math.max(0, Math.min(1, (state.cgpa - 5.0) / 5.0));
    const cgpaScore = cgpaNormalized * 8;
    // College Tier (Tier 1 = 2 pts, Tier 2 = 1 pt, Tier 3 = 0.5 pt): max 2 pts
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
   * @param {boolean} [isManualTest=false] - Whether triggered explicitly by "Test Candidate Profile" button
   * @param {string} [customStatusText=null] - Optional override for status indicator
   */
  function updateExplorationDisplay(isManualTest = false, customStatusText = null) {
    const res = calculateHeuristicIndex();

    // Score ring / gauge
    const scoreValEl = document.getElementById('heuristic-score-val');
    const scoreFillEl = document.getElementById('heuristic-score-fill');
    const scoreTierEl = document.getElementById('heuristic-tier-label');

    if (scoreValEl) scoreValEl.textContent = res.total;
    if (scoreFillEl) {
      // 283 is circumference of r=45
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

    // Breakdown bars
    const bd = res.breakdown;
    setBarWidth('bar-bd-backlogs', (bd.backlogs / 30) * 100, `${bd.backlogs} / 30 pts`);
    setBarWidth('bar-bd-internships', (bd.internships / 20) * 100, `${bd.internships} / 20 pts`);
    setBarWidth('bar-bd-projects', (bd.projects / 15) * 100, `${bd.projects} / 15 pts`);
    setBarWidth('bar-bd-coding', (bd.coding / 15) * 100, `${bd.coding} / 15 pts`);
    setBarWidth('bar-bd-comm', (bd.comm / 10) * 100, `${bd.comm} / 10 pts`);
    setBarWidth('bar-bd-academics', (bd.academics / 10) * 100, `${bd.academics} / 10 pts`);

    // Analyze Factor Contribution for Simulation Summary Box
    const summaryCard = document.getElementById('eval-summary-card');
    const summaryPill = document.getElementById('eval-summary-band-pill');
    const summaryDesc = document.getElementById('eval-summary-desc');

    if (summaryPill) summaryPill.textContent = bandPillText;

    if (summaryDesc) {
      // Determine strongest factor
      let topFactor = 'Backlogs Clearance';
      let topPts = bd.backlogs;
      if (bd.internships > topPts) { topFactor = 'Internships Experience'; topPts = bd.internships; }
      if (bd.projects > topPts) { topFactor = 'Projects Portfolio'; topPts = bd.projects; }
      if (bd.coding > topPts) { topFactor = 'Coding Skill Score'; topPts = bd.coding; }

      // Determine growth / recommendation note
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

    // Evaluation Status Bar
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

    // Visual Flash / Pulse Feedback
    if (isManualTest && statusBar && summaryCard) {
      statusBar.classList.add('is-evaluating');
      summaryCard.classList.add('is-highlighted');
      setTimeout(() => {
        statusBar.classList.remove('is-evaluating');
        summaryCard.classList.remove('is-highlighted');
      }, 700);
    }

    // Live API JSON Preview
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

    const payload = {
      branch: state.branch,
      college_tier: parseInt(state.college_tier, 10),
      cgpa: parseFloat(state.cgpa.toFixed(2)),
      backlogs: parseInt(state.backlogs, 10),
      coding_skill_score: parseFloat(state.coding_skill_score),
      communication_skill_score: parseFloat(state.communication_skill_score),
      internships_count: parseInt(state.internships_count, 10),
      projects_count: parseInt(state.projects_count, 10)
    };

    codeEl.textContent = JSON.stringify(payload, null, 2);
  }

  /**
   * Reset candidate profile to documented baseline default
   */
  function resetProfile() {
    Object.assign(state, DEFAULT_PROFILE);
    syncFormInputs();
    clearActivePresets();
    updateExplorationDisplay(false, 'Reset to baseline default profile');
  }

  /**
   * Clear active preset highlight when manual edit occurs
   */
  function clearActivePresets() {
    document.querySelectorAll('.preset-pill-btn').forEach((b) => b.classList.remove('is-active'));
  }

  /**
   * Fallback Copy to Clipboard for Environments with Blocked/Unfocused Clipboard Permissions
   */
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

  /**
   * Setup Event Listeners for Profile Controls & Presets
   */
  function setupControls() {
    // Preset Buttons
    document.querySelectorAll('.preset-pill-btn').forEach((btn) => {
      btn.addEventListener('click', () => {
        const key = btn.getAttribute('data-preset');
        if (PRESETS[key]) {
          Object.assign(state, PRESETS[key]);
          syncFormInputs();
          updateExplorationDisplay(false, `Loaded ${PRESETS[key].name}`);

          document.querySelectorAll('.preset-pill-btn').forEach((b) => b.classList.remove('is-active'));
          btn.classList.add('is-active');
        }
      });
    });

    // Explicit Action Buttons: Test Candidate Profile & Reset Profile
    const testBtn = document.getElementById('btn-test-profile');
    if (testBtn) {
      testBtn.addEventListener('click', () => {
        updateExplorationDisplay(true);
      });
    }

    const resetBtn = document.getElementById('btn-reset-profile');
    if (resetBtn) {
      resetBtn.addEventListener('click', () => {
        resetProfile();
      });
    }

    // Branch Select
    const branchSelect = document.getElementById('input-branch');
    if (branchSelect) {
      branchSelect.addEventListener('change', (e) => {
        clearActivePresets();
        state.branch = e.target.value;
        updateExplorationDisplay();
      });
    }

    // Tier Radios
    document.querySelectorAll('input[name="input-tier"]').forEach((r) => {
      r.addEventListener('change', (e) => {
        if (e.target.checked) {
          clearActivePresets();
          state.college_tier = e.target.value;
          updateExplorationDisplay();
        }
      });
    });

    // CGPA Slider & Number
    const cgpaInput = document.getElementById('input-cgpa');
    const cgpaSlider = document.getElementById('slider-cgpa');
    if (cgpaSlider && cgpaInput) {
      cgpaSlider.addEventListener('input', (e) => {
        clearActivePresets();
        state.cgpa = parseFloat(e.target.value);
        cgpaInput.value = state.cgpa.toFixed(2);
        updateExplorationDisplay();
      });
      const handleCgpaChange = (e) => {
        let v = parseFloat(e.target.value);
        if (isNaN(v)) return;
        clearActivePresets();
        state.cgpa = Math.max(5.0, Math.min(10.0, v));
        cgpaSlider.value = state.cgpa;
        updateExplorationDisplay();
      };
      cgpaInput.addEventListener('input', handleCgpaChange);
      cgpaInput.addEventListener('change', (e) => {
        handleCgpaChange(e);
        cgpaInput.value = state.cgpa.toFixed(2);
      });
    }

    // Backlogs Stepper Buttons & Keyboard
    const backlogsInput = document.getElementById('input-backlogs');
    const backlogsInc = document.getElementById('btn-backlogs-inc');
    const backlogsDec = document.getElementById('btn-backlogs-dec');
    if (backlogsInput && backlogsInc && backlogsDec) {
      const incBacklogs = () => {
        if (state.backlogs < 5) {
          clearActivePresets();
          state.backlogs++;
          backlogsInput.value = state.backlogs;
          backlogsInput.setAttribute('aria-valuenow', state.backlogs);
          updateExplorationDisplay();
        }
      };
      const decBacklogs = () => {
        if (state.backlogs > 0) {
          clearActivePresets();
          state.backlogs--;
          backlogsInput.value = state.backlogs;
          backlogsInput.setAttribute('aria-valuenow', state.backlogs);
          updateExplorationDisplay();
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
        clearActivePresets();
        state.backlogs = Math.max(0, Math.min(5, v));
        backlogsInput.value = state.backlogs;
        backlogsInput.setAttribute('aria-valuenow', state.backlogs);
        updateExplorationDisplay();
      });
    }

    // Coding Skill Slider & Number
    const codingInput = document.getElementById('input-coding');
    const codingSlider = document.getElementById('slider-coding');
    if (codingSlider && codingInput) {
      codingSlider.addEventListener('input', (e) => {
        clearActivePresets();
        state.coding_skill_score = parseInt(e.target.value, 10);
        codingInput.value = state.coding_skill_score;
        updateExplorationDisplay();
      });
      const handleCodingChange = (e) => {
        let v = parseInt(e.target.value, 10);
        if (isNaN(v)) return;
        clearActivePresets();
        state.coding_skill_score = Math.max(0, Math.min(100, v));
        codingSlider.value = state.coding_skill_score;
        updateExplorationDisplay();
      };
      codingInput.addEventListener('input', handleCodingChange);
      codingInput.addEventListener('change', (e) => {
        handleCodingChange(e);
        codingInput.value = state.coding_skill_score;
      });
    }

    // Communication Skill Slider & Number
    const commInput = document.getElementById('input-comm');
    const commSlider = document.getElementById('slider-comm');
    if (commSlider && commInput) {
      commSlider.addEventListener('input', (e) => {
        clearActivePresets();
        state.communication_skill_score = parseInt(e.target.value, 10);
        commInput.value = state.communication_skill_score;
        updateExplorationDisplay();
      });
      const handleCommChange = (e) => {
        let v = parseInt(e.target.value, 10);
        if (isNaN(v)) return;
        clearActivePresets();
        state.communication_skill_score = Math.max(0, Math.min(100, v));
        commSlider.value = state.communication_skill_score;
        updateExplorationDisplay();
      };
      commInput.addEventListener('input', handleCommChange);
      commInput.addEventListener('change', (e) => {
        handleCommChange(e);
        commInput.value = state.communication_skill_score;
      });
    }

    // Internships Stepper
    const internshipsInput = document.getElementById('input-internships');
    const internshipsInc = document.getElementById('btn-internships-inc');
    const internshipsDec = document.getElementById('btn-internships-dec');
    if (internshipsInput && internshipsInc && internshipsDec) {
      const incInternships = () => {
        if (state.internships_count < 8) {
          clearActivePresets();
          state.internships_count++;
          internshipsInput.value = state.internships_count;
          internshipsInput.setAttribute('aria-valuenow', state.internships_count);
          updateExplorationDisplay();
        }
      };
      const decInternships = () => {
        if (state.internships_count > 0) {
          clearActivePresets();
          state.internships_count--;
          internshipsInput.value = state.internships_count;
          internshipsInput.setAttribute('aria-valuenow', state.internships_count);
          updateExplorationDisplay();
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
        clearActivePresets();
        state.internships_count = Math.max(0, Math.min(8, v));
        internshipsInput.value = state.internships_count;
        internshipsInput.setAttribute('aria-valuenow', state.internships_count);
        updateExplorationDisplay();
      });
    }

    // Projects Stepper
    const projectsInput = document.getElementById('input-projects');
    const projectsInc = document.getElementById('btn-projects-inc');
    const projectsDec = document.getElementById('btn-projects-dec');
    if (projectsInput && projectsInc && projectsDec) {
      const incProjects = () => {
        if (state.projects_count < 9) {
          clearActivePresets();
          state.projects_count++;
          projectsInput.value = state.projects_count;
          projectsInput.setAttribute('aria-valuenow', state.projects_count);
          updateExplorationDisplay();
        }
      };
      const decProjects = () => {
        if (state.projects_count > 0) {
          clearActivePresets();
          state.projects_count--;
          projectsInput.value = state.projects_count;
          projectsInput.setAttribute('aria-valuenow', state.projects_count);
          updateExplorationDisplay();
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
        clearActivePresets();
        state.projects_count = Math.max(0, Math.min(9, v));
        projectsInput.value = state.projects_count;
        projectsInput.setAttribute('aria-valuenow', state.projects_count);
        updateExplorationDisplay();
      });
    }

    // Copy JSON Button with Fallback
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

    // Tab Switcher trigger to re-sync
    const predTab = document.getElementById('tab-prediction');
    if (predTab) {
      predTab.addEventListener('click', () => {
        setTimeout(() => {
          syncFormInputs();
          updateExplorationDisplay();
        }, 50);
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
    presets: PRESETS,
    defaultProfile: DEFAULT_PROFILE,
    resetProfile: resetProfile,
    testProfile: () => updateExplorationDisplay(true)
  };
})();
