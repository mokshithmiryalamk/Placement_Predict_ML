/**
 * Placement Prediction Research Console - Interactive Analytics Charts
 * Stage 2: Verified Cohort Distributions & Model Benchmarks
 * Data source: raw_placement_data.csv (100k), xgb_lightgbm_comparison.csv, clustering_comparison.csv
 */

(function () {
  'use strict';

  // Verified Data Constants directly from repository artifacts
  const DATA = {
    totalRecords: 100000,
    placement: [
      { label: 'Placed', count: 54459, pct: 54.46, color: '#7ECB8A' },
      { label: 'Not Placed', count: 45541, pct: 45.54, color: '#506155' }
    ],
    branches: [
      { name: 'Computer Science (CSE)', count: 34818, pct: 34.82, placedPct: 54.64 },
      { name: 'Information Tech (IT)', count: 19999, pct: 20.00, placedPct: 54.30 },
      { name: 'Electronics & Comm (ECE)', count: 14908, pct: 14.91, placedPct: 54.11 },
      { name: 'Electrical & Electronics (EEE)', count: 10177, pct: 10.18, placedPct: 54.32 },
      { name: 'Mechanical Engineering', count: 10077, pct: 10.08, placedPct: 54.08 },
      { name: 'Civil Engineering', count: 10021, pct: 10.02, placedPct: 55.17 }
    ],
    tiers: [
      { tier: 'Tier 2 Colleges', count: 49955, pct: 49.96, placedPct: 54.28, color: '#9BCB91' },
      { tier: 'Tier 3 Colleges', count: 29884, pct: 29.88, placedPct: 54.72, color: '#689163' },
      { tier: 'Tier 1 Colleges', count: 20161, pct: 20.16, placedPct: 54.50, color: '#C5E6A6' }
    ],
    salaries: [
      { range: '7–9 LPA', count: 147, pct: 0.27 },
      { range: '9–11 LPA', count: 3802, pct: 6.98 },
      { range: '11–13 LPA', count: 19138, pct: 35.14 },
      { range: '13–15 LPA', count: 23370, pct: 42.91 },
      { range: '15–17 LPA', count: 7413, pct: 13.61 },
      { range: '17–19 LPA', count: 575, pct: 1.06 },
      { range: '19–21 LPA', count: 14, pct: 0.03 }
    ],
    models: {
      supervised: [
        { name: 'LightGBM Classifier', accuracy: 56.37, time: 0.9165, best: true },
        { name: 'XGBoost Classifier', accuracy: 56.22, time: 0.9298, best: false }
      ],
      clustering: [
        { name: 'K-Means', clusters: 6, silhouette: 0.1098, davies: 1.8962, noise: 0, rank: 'Best Separation' },
        { name: 'Agglomerative', clusters: 6, silhouette: 0.0366, davies: 2.4108, noise: 0, rank: 'Moderate' },
        { name: 'DBSCAN', clusters: 48, silhouette: -0.0632, davies: 1.7041, noise: 2980, rank: 'High Noise' }
      ]
    }
  };

  // Shared Floating Tooltip
  let tooltip = null;

  function getTooltip() {
    if (!tooltip) {
      tooltip = document.createElement('div');
      tooltip.className = 'chart-tooltip';
      tooltip.setAttribute('role', 'tooltip');
      tooltip.setAttribute('aria-hidden', 'true');
      document.body.appendChild(tooltip);
    }
    return tooltip;
  }

  function showTooltip(e, content) {
    const tip = getTooltip();
    tip.innerHTML = content;
    tip.classList.add('is-visible');
    tip.setAttribute('aria-hidden', 'false');
    positionTooltip(e);
  }

  function positionTooltip(e) {
    if (!tooltip) return;
    const padding = 14;
    let x = e.clientX + padding;
    let y = e.clientY - padding - tooltip.offsetHeight;

    // Prevent screen overflow
    if (x + tooltip.offsetWidth > window.innerWidth - 10) {
      x = e.clientX - tooltip.offsetWidth - padding;
    }
    if (y < 10) {
      y = e.clientY + padding;
    }

    tooltip.style.left = `${x}px`;
    tooltip.style.top = `${y}px`;
  }

  function hideTooltip() {
    if (tooltip) {
      tooltip.classList.remove('is-visible');
      tooltip.setAttribute('aria-hidden', 'true');
    }
  }

  /**
   * 1. Render Placement Donut Chart
   */
  function renderPlacementDonut(containerId) {
    const container = document.getElementById(containerId);
    if (!container) return;

    const size = 180;
    const strokeWidth = 26;
    const radius = (size - strokeWidth) / 2;
    const circumference = 2 * Math.PI * radius;

    const placedPct = DATA.placement[0].pct;
    const placedDash = (placedPct / 100) * circumference;
    const notPlacedDash = circumference - placedDash;

    container.innerHTML = `
      <div class="donut-chart-wrap">
        <svg class="donut-svg" width="${size}" height="${size}" viewBox="0 0 ${size} ${size}" role="img" aria-label="Placement distribution: ${DATA.placement[0].pct}% Placed, ${DATA.placement[1].pct}% Not Placed">
          <!-- Background Track -->
          <circle cx="${size / 2}" cy="${size / 2}" r="${radius}" fill="none" stroke="var(--color-bg-tertiary)" stroke-width="${strokeWidth}" />
          
          <!-- Not Placed Segment -->
          <circle class="donut-segment segment-not-placed" cx="${size / 2}" cy="${size / 2}" r="${radius}"
                  fill="none" stroke="${DATA.placement[1].color}" stroke-width="${strokeWidth}"
                  stroke-dasharray="${circumference}" stroke-dashoffset="0"
                  transform="rotate(-90 ${size / 2} ${size / 2})" />

          <!-- Placed Segment -->
          <circle class="donut-segment segment-placed" cx="${size / 2}" cy="${size / 2}" r="${radius}"
                  fill="none" stroke="${DATA.placement[0].color}" stroke-width="${strokeWidth}"
                  stroke-dasharray="${placedDash} ${circumference - placedDash}"
                  stroke-dashoffset="0"
                  transform="rotate(-90 ${size / 2} ${size / 2})" />
        </svg>

        <div class="donut-center-stat" aria-hidden="true">
          <span class="donut-center-stat__num">${DATA.placement[0].pct}%</span>
          <span class="donut-center-stat__label">Placed Rate</span>
        </div>
      </div>

      <div class="donut-legend" role="list">
        <div class="legend-item" role="listitem" data-label="Placed" data-count="${DATA.placement[0].count.toLocaleString()}" data-pct="${DATA.placement[0].pct}%">
          <span class="legend-dot" style="background-color: ${DATA.placement[0].color};"></span>
          <span class="legend-label">Placed</span>
          <span class="legend-value">${DATA.placement[0].count.toLocaleString()} (${DATA.placement[0].pct}%)</span>
        </div>
        <div class="legend-item" role="listitem" data-label="Not Placed" data-count="${DATA.placement[1].count.toLocaleString()}" data-pct="${DATA.placement[1].pct}%">
          <span class="legend-dot" style="background-color: ${DATA.placement[1].color};"></span>
          <span class="legend-label">Not Placed</span>
          <span class="legend-value">${DATA.placement[1].count.toLocaleString()} (${DATA.placement[1].pct}%)</span>
        </div>
      </div>
    `;

    // Interactive Hover on Segments
    const placedSeg = container.querySelector('.segment-placed');
    const notPlacedSeg = container.querySelector('.segment-not-placed');

    if (placedSeg) {
      placedSeg.addEventListener('mouseenter', (e) => {
        showTooltip(e, `<strong>Status: Placed</strong><br>Count: ${DATA.placement[0].count.toLocaleString()} students<br>Proportion: ${DATA.placement[0].pct}%`);
      });
      placedSeg.addEventListener('mousemove', positionTooltip);
      placedSeg.addEventListener('mouseleave', hideTooltip);
    }

    if (notPlacedSeg) {
      notPlacedSeg.addEventListener('mouseenter', (e) => {
        showTooltip(e, `<strong>Status: Not Placed</strong><br>Count: ${DATA.placement[1].count.toLocaleString()} students<br>Proportion: ${DATA.placement[1].pct}%`);
      });
      notPlacedSeg.addEventListener('mousemove', positionTooltip);
      notPlacedSeg.addEventListener('mouseleave', hideTooltip);
    }

    // Interactive Hover on Legend Items
    container.querySelectorAll('.legend-item').forEach((item) => {
      item.addEventListener('mouseenter', (e) => {
        const label = item.getAttribute('data-label');
        const count = item.getAttribute('data-count');
        const pct = item.getAttribute('data-pct');
        showTooltip(e, `<strong>Cohort: ${label}</strong><br>Total: ${count} students<br>Share: ${pct}`);
      });
      item.addEventListener('mousemove', positionTooltip);
      item.addEventListener('mouseleave', hideTooltip);
    });
  }

  /**
   * 2. Render College Tier Distribution
   */
  function renderTierDistribution(containerId) {
    const container = document.getElementById(containerId);
    if (!container) return;

    let barsHtml = '';
    DATA.tiers.forEach((tier) => {
      barsHtml += `
        <div class="tier-bar-row" data-tier="${tier.tier}" data-count="${tier.count.toLocaleString()}" data-pct="${tier.pct}%" data-rate="${tier.placedPct}%">
          <div class="tier-bar-header">
            <span class="tier-bar-name">${tier.tier}</span>
            <span class="tier-bar-stat">${tier.count.toLocaleString()} <span class="tier-bar-pct">(${tier.pct}%)</span></span>
          </div>
          <div class="tier-bar-track">
            <div class="tier-bar-fill" style="width: ${tier.pct}%; background-color: ${tier.color};"></div>
          </div>
          <div class="tier-bar-footer">
            <span>Observed Placement: <strong>${tier.placedPct}%</strong></span>
            <span>Balanced cohort</span>
          </div>
        </div>
      `;
    });

    container.innerHTML = `
      <div class="tier-distribution-list">
        ${barsHtml}
      </div>
      <div class="tier-annotation">
        <span class="annotation-icon">ℹ️</span>
        <span>Equalized placement ratios (~54.5%) across all three tiers indicate institutional branding is normalized in this dataset.</span>
      </div>
    `;

    // Tooltip listeners
    container.querySelectorAll('.tier-bar-row').forEach((row) => {
      row.addEventListener('mouseenter', (e) => {
        const tierName = row.getAttribute('data-tier');
        const count = row.getAttribute('data-count');
        const pct = row.getAttribute('data-pct');
        const rate = row.getAttribute('data-rate');
        showTooltip(e, `<strong>${tierName}</strong><br>Total Students: ${count} (${pct})<br>Cohort Placement Rate: ${rate}`);
      });
      row.addEventListener('mousemove', positionTooltip);
      row.addEventListener('mouseleave', hideTooltip);
    });
  }

  /**
   * 3. Render Branch-wise Student Distribution
   */
  function renderBranchDistribution(containerId) {
    const container = document.getElementById(containerId);
    if (!container) return;

    const maxCount = DATA.branches[0].count; // CSE is max (34,818)

    let rowsHtml = '';
    DATA.branches.forEach((b) => {
      const barWidth = ((b.count / maxCount) * 100).toFixed(1);
      rowsHtml += `
        <div class="branch-row" data-branch="${b.name}" data-count="${b.count.toLocaleString()}" data-pct="${b.pct}%" data-rate="${b.placedPct}%">
          <div class="branch-info">
            <span class="branch-name">${b.name}</span>
            <span class="branch-count">${b.count.toLocaleString()} <span class="branch-pct">(${b.pct}%)</span></span>
          </div>
          <div class="branch-bar-track">
            <div class="branch-bar-fill" style="width: ${barWidth}%;"></div>
          </div>
        </div>
      `;
    });

    container.innerHTML = `
      <div class="branch-bars-wrap">
        ${rowsHtml}
      </div>
    `;

    // Tooltips
    container.querySelectorAll('.branch-row').forEach((row) => {
      row.addEventListener('mouseenter', (e) => {
        const branch = row.getAttribute('data-branch');
        const count = row.getAttribute('data-count');
        const pct = row.getAttribute('data-pct');
        const rate = row.getAttribute('data-rate');
        showTooltip(e, `<strong>${branch}</strong><br>Total Enrollment: ${count} students (${pct})<br>Placement Conversion: ${rate}%`);
      });
      row.addEventListener('mousemove', positionTooltip);
      row.addEventListener('mouseleave', hideTooltip);
    });
  }

  /**
   * 4. Render Salary Distribution Histogram
   */
  function renderSalaryDistribution(containerId) {
    const container = document.getElementById(containerId);
    if (!container) return;

    const maxPct = 42.91; // 13-15 LPA is peak

    let colsHtml = '';
    DATA.salaries.forEach((s) => {
      const heightPct = ((s.pct / maxPct) * 100).toFixed(1);
      const isPeak = s.range === '13–15 LPA';
      colsHtml += `
        <div class="salary-col" data-range="${s.range}" data-count="${s.count.toLocaleString()}" data-pct="${s.pct}%">
          <div class="salary-col__bar-wrap">
            <div class="salary-col__bar ${isPeak ? 'is-peak' : ''}" style="height: ${heightPct}%;">
              <span class="salary-col__label-top">${s.pct}%</span>
            </div>
          </div>
          <span class="salary-col__bracket">${s.range}</span>
        </div>
      `;
    });

    container.innerHTML = `
      <div class="salary-histogram">
        ${colsHtml}
      </div>
      <div class="salary-meta-bar">
        <span>Min: <strong>7.11 LPA</strong></span>
        <span>Median: <strong>13.30 LPA</strong></span>
        <span>Mean: <strong>13.32 LPA</strong></span>
        <span>Max: <strong>20.44 LPA</strong></span>
      </div>
    `;

    // Tooltips
    container.querySelectorAll('.salary-col').forEach((col) => {
      col.addEventListener('mouseenter', (e) => {
        const range = col.getAttribute('data-range');
        const count = col.getAttribute('data-count');
        const pct = col.getAttribute('data-pct');
        showTooltip(e, `<strong>Salary Bracket: ${range}</strong><br>Placed Students: ${count}<br>Share of Placed Cohort: ${pct}`);
      });
      col.addEventListener('mousemove', positionTooltip);
      col.addEventListener('mouseleave', hideTooltip);
    });
  }

  /**
   * 5. Render Supervised Models Benchmark Card
   */
  function renderSupervisedComparison(containerId) {
    const container = document.getElementById(containerId);
    if (!container) return;

    const lgbm = DATA.models.supervised[0];
    const xgb = DATA.models.supervised[1];

    container.innerHTML = `
      <div class="model-compare-grid">
        <!-- LightGBM Card -->
        <div class="model-spec-card model-spec-card--best">
          <div class="model-spec-card__top">
            <span class="model-spec-card__badge">✓ Benchmark Leader</span>
            <span class="model-spec-card__source">xgb_lightgbm_comparison.csv</span>
          </div>
          <h4 class="model-spec-card__name">${lgbm.name}</h4>
          
          <div class="model-spec-card__metrics">
            <div class="metric-gauge">
              <span class="metric-gauge__val">${lgbm.accuracy}%</span>
              <span class="metric-gauge__lbl">Accuracy</span>
            </div>
            <div class="metric-gauge">
              <span class="metric-gauge__val">${lgbm.time}s</span>
              <span class="metric-gauge__lbl">Training Time</span>
            </div>
          </div>

          <div class="metric-progress-wrap">
            <div class="metric-progress-bar" style="width: ${lgbm.accuracy}%; background: var(--color-success);"></div>
          </div>
          <p class="model-spec-card__note">Fastest convergence and highest validation score on 100k samples.</p>
        </div>

        <!-- XGBoost Card -->
        <div class="model-spec-card">
          <div class="model-spec-card__top">
            <span class="model-spec-card__badge model-spec-card__badge--neutral">Second Place</span>
            <span class="model-spec-card__source">xgb_lightgbm_comparison.csv</span>
          </div>
          <h4 class="model-spec-card__name">${xgb.name}</h4>
          
          <div class="model-spec-card__metrics">
            <div class="metric-gauge">
              <span class="metric-gauge__val">${xgb.accuracy}%</span>
              <span class="metric-gauge__lbl">Accuracy</span>
            </div>
            <div class="metric-gauge">
              <span class="metric-gauge__val">${xgb.time}s</span>
              <span class="metric-gauge__lbl">Training Time</span>
            </div>
          </div>

          <div class="metric-progress-wrap">
            <div class="metric-progress-bar" style="width: ${xgb.accuracy}%; background: var(--color-accent);"></div>
          </div>
          <p class="model-spec-card__note">Robust gradient boosting baseline with competitive 56.22% accuracy.</p>
        </div>
      </div>
    `;
  }

  /**
   * 6. Render Clustering Benchmark Comparison Table Card
   */
  function renderClusteringComparison(containerId) {
    const container = document.getElementById(containerId);
    if (!container) return;

    let rowsHtml = '';
    DATA.models.clustering.forEach((m) => {
      const isPositive = m.silhouette > 0;
      const rankClass = m.name === 'K-Means' ? 'badge--verified' : (m.name === 'Agglomerative' ? 'badge--info' : 'badge--pill');
      rowsHtml += `
        <tr>
          <td><strong>${m.name}</strong></td>
          <td><code>${m.clusters}</code></td>
          <td>
            <span style="color: ${isPositive ? 'var(--color-success)' : 'var(--color-warning)'}; font-weight: 600;">
              ${m.silhouette > 0 ? '+' : ''}${m.silhouette.toFixed(4)}
            </span>
          </td>
          <td><code>${m.davies.toFixed(4)}</code></td>
          <td>${m.noise > 0 ? `<span style="color: var(--color-warning);">${m.noise.toLocaleString()}</span>` : '0'}</td>
          <td><span class="badge ${rankClass}">${m.rank}</span></td>
        </tr>
      `;
    });

    container.innerHTML = `
      <div class="clustering-table-wrap">
        <table class="pipeline-table" aria-label="Unsupervised Clustering Comparison Table">
          <thead>
            <tr>
              <th scope="col">Algorithm</th>
              <th scope="col">Optimal Clusters</th>
              <th scope="col">Silhouette Score</th>
              <th scope="col">Davies-Bouldin Index</th>
              <th scope="col">Noise Points</th>
              <th scope="col">Evaluation Summary</th>
            </tr>
          </thead>
          <tbody>
            ${rowsHtml}
          </tbody>
        </table>
      </div>
      <div class="tier-annotation" style="margin-top: var(--space-4);">
        <span class="annotation-icon">📌</span>
        <span>Source: <code>reports/figures/clustering_comparison.csv</code>. K-Means achieved the highest cluster separation (+0.1098), whereas DBSCAN flagged 2,980 boundary points as noise.</span>
      </div>
    `;
  }

  /**
   * Initialize All Charts on View Activation or DOM Ready
   */
  function initCharts() {
    renderPlacementDonut('chart-placement-donut');
    renderTierDistribution('chart-tier-distribution');
    renderBranchDistribution('chart-branch-distribution');
    renderSalaryDistribution('chart-salary-distribution');
    renderSupervisedComparison('chart-supervised-comparison');
    renderClusteringComparison('chart-clustering-comparison');
  }

  // Hook into DOM ready and tab switches
  document.addEventListener('DOMContentLoaded', () => {
    initCharts();

    // Re-render when switching to analytics tab to ensure proper dimensions
    const analyticsTab = document.getElementById('tab-analytics');
    if (analyticsTab) {
      analyticsTab.addEventListener('click', () => {
        setTimeout(initCharts, 50);
      });
    }
  });

  // Export for testing or manual triggers
  const root = typeof window !== 'undefined' ? window : (typeof global !== 'undefined' ? global : this);
  root.PlacementAnalytics = {
    init: initCharts,
    data: DATA
  };
})();
