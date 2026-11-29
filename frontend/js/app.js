/**
 * Placement Prediction Research Console - Application Coordinator
 * Manages tab navigation, deep linking, browser history (popstate/hashchange),
 * keyboard accessibility, and view synchronization.
 */

(function () {
  'use strict';

  // DOM Elements
  const tabButtons = Array.from(document.querySelectorAll('.nav-tabs__btn'));
  const viewSections = Array.from(document.querySelectorAll('.view-section'));

  /**
   * Resolves a hash string or alias to a valid view section ID
   * @param {string} hash - e.g. 'overview', 'analytics', 'shap', 'prediction', or 'view-overview'
   * @returns {string} - e.g. 'view-overview'
   */
  function resolveViewId(hash) {
    if (!hash) return 'view-overview';
    const clean = hash.replace(/^#\/?/, '').trim();
    if (document.getElementById(clean)) return clean;
    if (document.getElementById(`view-${clean}`)) return `view-${clean}`;
    return 'view-overview';
  }

  /**
   * Switches the active view tab
   * @param {string} targetViewId - ID of the target section (e.g. 'view-overview')
   * @param {boolean} [pushHistory=true] - Whether to push state to browser history
   */
  function switchView(targetViewId, pushHistory = true) {
    const validViewId = resolveViewId(targetViewId);
    const targetSection = document.getElementById(validViewId);
    if (!targetSection) return;

    // Update Tab Buttons (ARIA & Styling)
    tabButtons.forEach((btn) => {
      const isTarget = btn.getAttribute('data-target') === validViewId;
      btn.classList.toggle('is-active', isTarget);
      btn.setAttribute('aria-selected', isTarget ? 'true' : 'false');
      btn.setAttribute('tabindex', isTarget ? '0' : '-1');
    });

    // Update View Sections
    viewSections.forEach((section) => {
      const isTarget = section.id === validViewId;
      section.classList.toggle('is-active', isTarget);
      section.hidden = !isTarget;
    });

    // Synchronize URL Hash & Browser History
    const cleanHash = validViewId.replace('view-', '');
    if (pushHistory && window.history && window.history.pushState) {
      if (window.location.hash !== `#${cleanHash}`) {
        window.history.pushState({ view: validViewId }, '', `#${cleanHash}`);
      }
    }

    // Trigger component refresh when switching tabs
    triggerComponentRefresh(validViewId);
  }

  /**
   * Triggers re-renders / re-calculations for view-specific components
   * @param {string} viewId
   */
  function triggerComponentRefresh(viewId) {
    if (viewId === 'view-analytics' && window.PlacementAnalytics) {
      setTimeout(() => {
        if (typeof window.PlacementAnalytics.init === 'function') {
          window.PlacementAnalytics.init();
        }
      }, 30);
    } else if (viewId === 'view-shap' && window.ShapGallery) {
      setTimeout(() => {
        if (typeof window.ShapGallery.init === 'function') {
          // Re-render gallery cards to ensure layout calculations are accurate
          const grid = document.getElementById('gallery-grid');
          if (grid && !grid.children.length) {
            window.ShapGallery.init();
          }
        }
      }, 30);
    } else if (viewId === 'view-prediction' && window.PredictionStudio) {
      setTimeout(() => {
        if (typeof window.PredictionStudio.init === 'function') {
          window.PredictionStudio.init();
        }
      }, 30);
    }
  }

  /**
   * Handles W3C ARIA Tab keyboard navigation (Left/Right/Home/End)
   * @param {KeyboardEvent} e
   */
  function handleTabKeydown(e) {
    const currentBtn = e.target.closest('.nav-tabs__btn');
    if (!currentBtn) return;

    const currentIndex = tabButtons.indexOf(currentBtn);
    if (currentIndex === -1) return;

    let targetIndex = -1;

    switch (e.key) {
      case 'ArrowRight':
      case 'ArrowDown':
        targetIndex = (currentIndex + 1) % tabButtons.length;
        break;
      case 'ArrowLeft':
      case 'ArrowUp':
        targetIndex = (currentIndex - 1 + tabButtons.length) % tabButtons.length;
        break;
      case 'Home':
        targetIndex = 0;
        break;
      case 'End':
        targetIndex = tabButtons.length - 1;
        break;
      default:
        return;
    }

    e.preventDefault();
    const targetBtn = tabButtons[targetIndex];
    if (targetBtn) {
      targetBtn.focus();
      const targetView = targetBtn.getAttribute('data-target');
      switchView(targetView, true);
    }
  }

  /**
   * Initializes tab navigation event listeners and history listeners
   */
  function initNavigation() {
    tabButtons.forEach((btn) => {
      btn.addEventListener('click', (e) => {
        e.preventDefault();
        const targetViewId = btn.getAttribute('data-target');
        switchView(targetViewId, true);
      });

      btn.addEventListener('keydown', handleTabKeydown);
    });

    // Listen to browser Back / Forward events (popstate & hashchange)
    window.addEventListener('popstate', (e) => {
      const stateView = e.state && e.state.view;
      const hashView = window.location.hash.replace('#', '');
      const viewToOpen = stateView || hashView || 'view-overview';
      switchView(viewToOpen, false);
    });

    window.addEventListener('hashchange', () => {
      const hashView = window.location.hash.replace('#', '');
      switchView(hashView, false);
    });

    // Support deep-linking on initial page load
    const initialHash = window.location.hash;
    const initialView = resolveViewId(initialHash);
    switchView(initialView, false);
  }

  // Initialization on DOM Load
  document.addEventListener('DOMContentLoaded', () => {
    initNavigation();
    console.info('Placement Prediction ML Research Console initialized.');
  });

  // Global Export
  window.PlacementApp = {
    switchView: switchView,
    resolveViewId: resolveViewId
  };
})();
