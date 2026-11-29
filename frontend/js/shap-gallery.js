/**
 * Placement Prediction Research Console - SHAP Explainability & Visual Gallery
 * Stage 3: Interactive SHAP Feature Importance & Searchable 27-Figure Modal Gallery
 * Data sources: xgboost_shap_feature_importance.csv, lightgbm_shap_feature_importance.csv, reports/figures/*.png
 */

(function () {
  'use strict';

  // Verified SHAP Importance Data (Attribution Magnitude)
  const SHAP_DATA = {
    xgboost: [
      { feature: 'Active Backlogs', value: 0.14048, key: 'backlogs', desc: 'Highest overall attribution magnitude (0.14048) in the XGBoost model evaluation.' },
      { feature: 'Internships Count', value: 0.09108, key: 'internships_count', desc: 'Second highest feature attribution magnitude (0.09108).' },
      { feature: 'Projects Count', value: 0.09101, key: 'projects_count', desc: 'Third highest attribution magnitude (0.09101).' },
      { feature: 'Coding Skill Score', value: 0.08955, key: 'coding_skill_score', desc: 'Technical skill score attribution magnitude (0.08955).' },
      { feature: 'Communication Score', value: 0.05393, key: 'communication_skill_score', desc: 'Soft-skill evaluation attribution magnitude (0.05393).' },
      { feature: 'Current CGPA', value: 0.02271, key: 'cgpa', desc: 'Academic performance attribution magnitude (0.02271).' },
      { feature: 'Branch: ECE', value: 0.00720, key: 'branch_ECE', desc: 'Electronics & Communication indicator attribution magnitude (0.00720).' },
      { feature: 'Branch: IT', value: 0.00387, key: 'branch_IT', desc: 'Information Technology indicator attribution magnitude (0.00387).' },
      { feature: 'Branch: CSE', value: 0.00303, key: 'branch_CSE', desc: 'Computer Science indicator attribution magnitude (0.00303).' },
      { feature: 'Branch: Civil', value: 0.00284, key: 'branch_Civil', desc: 'Civil Engineering indicator attribution magnitude (0.00284).' },
      { feature: 'College Tier', value: 0.00278, key: 'college_tier', desc: 'Institutional tier classification attribution magnitude (0.00278).' },
      { feature: 'Branch: Mechanical', value: 0.00191, key: 'branch_Mechanical', desc: 'Mechanical Engineering indicator attribution magnitude (0.00191).' },
      { feature: 'Branch: EEE', value: 0.00145, key: 'branch_EEE', desc: 'Electrical & Electronics indicator attribution magnitude (0.00145).' }
    ],
    lightgbm: [
      { feature: 'Active Backlogs', value: 0.13037, key: 'backlogs', desc: 'Highest overall attribution magnitude (0.13037) in the LightGBM evaluation.' },
      { feature: 'Internships Count', value: 0.09025, key: 'internships_count', desc: 'Second highest attribution magnitude (0.09025).' },
      { feature: 'Coding Skill Score', value: 0.08962, key: 'coding_skill_score', desc: 'Third highest attribution magnitude (0.08962).' },
      { feature: 'Projects Count', value: 0.08506, key: 'projects_count', desc: 'Fourth highest attribution magnitude (0.08506).' },
      { feature: 'Communication Score', value: 0.05500, key: 'communication_skill_score', desc: 'Fifth highest attribution magnitude (0.05500).' },
      { feature: 'Current CGPA', value: 0.02402, key: 'cgpa', desc: 'Academic metric attribution magnitude (0.02402).' },
      { feature: 'Branch: ECE', value: 0.00723, key: 'branch_ECE', desc: 'Discipline indicator attribution magnitude (0.00723).' },
      { feature: 'Branch: IT', value: 0.00430, key: 'branch_IT', desc: 'Discipline indicator attribution magnitude (0.00430).' },
      { feature: 'College Tier', value: 0.00402, key: 'college_tier', desc: 'College tier attribution magnitude (0.00402).' },
      { feature: 'Branch: CSE', value: 0.00281, key: 'branch_CSE', desc: 'Discipline indicator attribution magnitude (0.00281).' },
      { feature: 'Branch: EEE', value: 0.00253, key: 'branch_EEE', desc: 'Discipline indicator attribution magnitude (0.00253).' },
      { feature: 'Branch: Mechanical', value: 0.00246, key: 'branch_Mechanical', desc: 'Discipline indicator attribution magnitude (0.00246).' },
      { feature: 'Branch: Civil', value: 0.00136, key: 'branch_Civil', desc: 'Lowest absolute feature attribution magnitude (0.00136).' }
    ]
  };

  // Verified Catalog of all 27 Research Figures
  const FIGURES = [
    // --- 1. EDA ---
    {
      id: 'fig-eda-1',
      file: 'correlation_heatmap.png',
      category: 'eda',
      categoryLabel: 'EDA',
      title: 'Feature Correlation Matrix Heatmap',
      desc: 'Pairwise correlation analysis across numerical metrics (CGPA, skills, backlogs, projects, salary), identifying absence of collinearity among predictors.'
    },
    {
      id: 'fig-eda-2',
      file: 'pairplot_features.png',
      category: 'eda',
      categoryLabel: 'EDA',
      title: 'Pairwise Feature Distributions & Marginal KDE',
      desc: 'Bivariate scatter plots and diagonal univariate kernel density estimates illustrating candidate spread and separation bounds.'
    },
    {
      id: 'fig-eda-3',
      file: 'outliers_boxplot.png',
      category: 'eda',
      categoryLabel: 'EDA',
      title: 'Feature Outliers & Interquartile Ranges',
      desc: 'Box plot distributions for skill evaluations and academic scores confirming zero invalid data points or extreme distortion.'
    },
    {
      id: 'fig-eda-4',
      file: 'scatter_cgpa_salary.png',
      category: 'eda',
      categoryLabel: 'EDA',
      title: 'Bivariate Scatter: CGPA vs. Offered Package',
      desc: 'Scatter plot of student CGPA against salary packages (7.11 to 20.44 LPA) demonstrating positive salary skew for placed candidates.'
    },

    // --- 2. SHAP & Attribution ---
    {
      id: 'fig-shap-1',
      file: 'xgboost_shap_summary.png',
      category: 'shap',
      categoryLabel: 'SHAP',
      title: 'XGBoost SHAP Summary Beeswarm Plot',
      desc: 'Distribution of individual instance SHAP values for the XGBoost model, illustrating attribution magnitude spread across test observations.'
    },
    {
      id: 'fig-shap-2',
      file: 'xgboost_shap_dependence.png',
      category: 'shap',
      categoryLabel: 'SHAP',
      title: 'XGBoost SHAP Feature Dependence Interaction',
      desc: 'Bivariate SHAP dependence plot mapping interaction between backlog count and coding skill score across evaluated test observations.'
    },
    {
      id: 'fig-shap-3',
      file: 'lightgbm_shap_summary.png',
      category: 'shap',
      categoryLabel: 'SHAP',
      title: 'LightGBM SHAP Summary Beeswarm Plot',
      desc: 'Beeswarm attribution summary for the LightGBM classifier benchmark, visualizing feature attribution magnitude distributions across samples.'
    },

    // --- 3. Tree Models ---
    {
      id: 'fig-tree-1',
      file: 'decision_tree_entropy.png',
      category: 'trees',
      categoryLabel: 'Tree Models',
      title: 'Decision Tree Architecture (Information Gain)',
      desc: 'Tree split topology parameterized with Shannon Entropy, illustrating recursive feature selection across root splits.'
    },
    {
      id: 'fig-tree-2',
      file: 'decision_tree_gini.png',
      category: 'trees',
      categoryLabel: 'Tree Models',
      title: 'Decision Tree Architecture (Gini Impurity)',
      desc: 'Full decision tree topology trained using the Gini index criterion for rapid variance partitioning.'
    },
    {
      id: 'fig-tree-3',
      file: 'decision_tree_depth.png',
      category: 'trees',
      categoryLabel: 'Tree Models',
      title: 'Decision Tree Depth vs. Generalization Error',
      desc: 'Train vs. test accuracy curve across tree depths (1 to 20), demonstrating onset of overfitting beyond depth 6.'
    },
    {
      id: 'fig-tree-4',
      file: 'decision_tree_ccp.png',
      category: 'trees',
      categoryLabel: 'Tree Models',
      title: 'Cost-Complexity Pruning (CCP Alpha Path)',
      desc: 'Effective alpha path vs. validation accuracy for optimal subtree extraction to minimize variance.'
    },
    {
      id: 'fig-tree-5',
      file: 'random_forest_number_of_trees.png',
      category: 'trees',
      categoryLabel: 'Tree Models',
      title: 'Random Forest Out-of-Bag (OOB) Error Curve',
      desc: 'OOB error rate as a function of ensemble tree count (n_estimators=10..200), demonstrating error stabilization around 100 trees.'
    },
    {
      id: 'fig-tree-6',
      file: 'random_forest_feature_subsampling.png',
      category: 'trees',
      categoryLabel: 'Tree Models',
      title: 'Random Forest Feature Subsampling (max_features)',
      desc: 'Performance sensitivity analysis comparing square root, log2, and full feature subsets at split nodes.'
    },

    // --- 4. Linear Models ---
    {
      id: 'fig-linear-1',
      file: 'logistic_binary_boundary.png',
      category: 'linear',
      categoryLabel: 'Linear Models',
      title: 'Binary Logistic Regression Decision Boundary',
      desc: '2D plane separation demonstrating linear classification boundary on synthesized feature projections.'
    },
    {
      id: 'fig-linear-2',
      file: 'logistic_multiclass_cm.png',
      category: 'linear',
      categoryLabel: 'Linear Models',
      title: 'Multiclass Logistic Regression Confusion Matrix',
      desc: 'Normalized confusion matrix tracking true positive rates across multiclass tier outcome assignments.'
    },
    {
      id: 'fig-linear-3',
      file: 'linear_regression_3d_plane.png',
      category: 'linear',
      categoryLabel: 'Linear Models',
      title: '3D Fitted Analytical Regression Plane',
      desc: 'Closed-form Ordinary Least Squares (Normal Equation) hyperplane modeling salary package as a function of CGPA and communication score.'
    },
    {
      id: 'fig-linear-4',
      file: 'gd_learning_rates_comparison.png',
      category: 'linear',
      categoryLabel: 'Linear Models',
      title: 'Gradient Descent Learning Rate Convergence',
      desc: 'Loss function trajectories across iterations comparing under-damping, optimal step-size, and over-shooting learning rates.'
    },
    {
      id: 'fig-linear-5',
      file: 'ridge_regularization_path.png',
      category: 'linear',
      categoryLabel: 'Linear Models',
      title: 'Ridge L2 Regularization Penalty Path',
      desc: 'Coefficient shrinkage trajectory across increasing values of lambda/alpha, illustrating coefficient stabilization without zeroing out.'
    },

    // --- 5. Clustering ---
    {
      id: 'fig-clust-1',
      file: 'clustering_kmeans_elbow.png',
      category: 'clustering',
      categoryLabel: 'Clustering',
      title: 'K-Means Inertia (WCSS) Elbow Curve',
      desc: 'Within-Cluster Sum of Squares across k=1 to 10, indicating an optimal cluster transition point around k=6.'
    },
    {
      id: 'fig-clust-2',
      file: 'clustering_kmeans_silhouette.png',
      category: 'clustering',
      categoryLabel: 'Clustering',
      title: 'K-Means Silhouette Analysis (k=6)',
      desc: 'Silhouette coefficient plot validating cluster cohesion and separation with average silhouette score of +0.1098.'
    },
    {
      id: 'fig-clust-3',
      file: 'hierarchical_dendrogram.png',
      category: 'clustering',
      categoryLabel: 'Clustering',
      title: 'Agglomerative Hierarchical Dendrogram',
      desc: 'Tree dendrogram using Ward linkage visualizing nested agglomerative merges across candidate clusters.'
    },

    // --- 6. Image Segmentation ---
    {
      id: 'fig-seg-1',
      file: 'image_segmentation_elbow.png',
      category: 'segmentation',
      categoryLabel: 'Image Segmentation',
      title: 'K-Means Color Quantization Elbow Curve',
      desc: 'Inertia curve evaluating optimal color centroid counts (k=2, 4, 6, 8) for image vector quantization.'
    },
    {
      id: 'fig-seg-2',
      file: 'image_segmentation_comparison.png',
      category: 'segmentation',
      categoryLabel: 'Image Segmentation',
      title: 'Color Quantization Multi-Cluster Comparison',
      desc: 'Side-by-side reconstruction of sample input image across multiple color centroid thresholds.'
    },
    {
      id: 'fig-seg-3',
      file: 'segmented_k2.png',
      category: 'segmentation',
      categoryLabel: 'Image Segmentation',
      title: 'Segmented Image Reconstruction (k=2 Colors)',
      desc: 'Binary palette quantization preserving macro brightness boundaries.'
    },
    {
      id: 'fig-seg-4',
      file: 'segmented_k4.png',
      category: 'segmentation',
      categoryLabel: 'Image Segmentation',
      title: 'Segmented Image Reconstruction (k=4 Colors)',
      desc: '4-color centroid quantization capturing coarse tonal gradients.'
    },
    {
      id: 'fig-seg-5',
      file: 'segmented_k6.png',
      category: 'segmentation',
      categoryLabel: 'Image Segmentation',
      title: 'Segmented Image Reconstruction (k=6 Colors)',
      desc: '6-color centroid reconstruction providing near-photorealistic feature representation.'
    },
    {
      id: 'fig-seg-6',
      file: 'segmented_k8.png',
      category: 'segmentation',
      categoryLabel: 'Image Segmentation',
      title: 'Segmented Image Reconstruction (k=8 Colors)',
      desc: 'High-fidelity 8-color quantization demonstrating effective dimensionality reduction.'
    }
  ];

  // State
  let activeShapModel = 'xgboost';
  let activeCategory = 'all';
  let searchQuery = '';
  let currentModalIndex = -1;
  let lastFocusedElement = null;

  /**
   * Render Interactive SHAP Horizontal Bar Chart
   */
  function renderShapChart(modelKey) {
    const container = document.getElementById('shap-bars-container');
    if (!container) return;

    activeShapModel = modelKey;
    const items = SHAP_DATA[modelKey] || SHAP_DATA.xgboost;
    const maxVal = items[0].value; // First is highest (~0.1405)

    let html = '';
    items.forEach((item, index) => {
      const barWidth = ((item.value / maxVal) * 100).toFixed(1);
      const isTop = index < 4;
      html += `
        <div class="shap-bar-row" data-key="${item.key}" data-val="${item.value.toFixed(5)}" data-desc="${item.desc}">
          <div class="shap-bar-label-wrap">
            <span class="shap-bar-rank">${index + 1}</span>
            <span class="shap-bar-name">${item.feature}</span>
          </div>
          <div class="shap-bar-track-wrap">
            <div class="shap-bar-track">
              <div class="shap-bar-fill ${isTop ? 'is-high-impact' : ''}" style="width: ${barWidth}%;"></div>
            </div>
            <span class="shap-bar-val">${item.value.toFixed(5)}</span>
          </div>
        </div>
      `;
    });

    container.innerHTML = html;

    // Attach Tooltips
    container.querySelectorAll('.shap-bar-row').forEach((row) => {
      row.addEventListener('mouseenter', (e) => {
        const key = row.querySelector('.shap-bar-name').textContent;
        const val = row.getAttribute('data-val');
        const desc = row.getAttribute('data-desc');
        if (window.PlacementAnalytics && window.PlacementAnalytics.showTooltip) {
          // If available or simple tooltip
        }
      });
    });

    // Update active button state
    document.querySelectorAll('.shap-model-btn').forEach((btn) => {
      const isActive = btn.getAttribute('data-model') === modelKey;
      btn.classList.toggle('is-active', isActive);
      btn.setAttribute('aria-checked', isActive ? 'true' : 'false');
    });
  }

  /**
   * Filter and Render Visual Gallery Cards
   */
  function renderGallery() {
    const grid = document.getElementById('gallery-grid');
    const countBadge = document.getElementById('gallery-count-badge');
    if (!grid) return;

    const filtered = FIGURES.filter((fig) => {
      const matchCat = activeCategory === 'all' || fig.category === activeCategory;
      const q = searchQuery.toLowerCase().trim();
      const matchSearch =
        !q ||
        fig.title.toLowerCase().includes(q) ||
        fig.desc.toLowerCase().includes(q) ||
        fig.categoryLabel.toLowerCase().includes(q) ||
        fig.file.toLowerCase().includes(q);
      return matchCat && matchSearch;
    });

    if (countBadge) {
      countBadge.textContent = `${filtered.length} of ${FIGURES.length} Figures`;
    }

    if (filtered.length === 0) {
      grid.innerHTML = `
        <div class="gallery-empty">
          <p>No research figures matched your filter <code>"${searchQuery}"</code>.</p>
          <button class="btn-clear-search" id="btn-clear-filter">Reset Filters</button>
        </div>
      `;
      const resetBtn = document.getElementById('btn-clear-filter');
      if (resetBtn) {
        resetBtn.addEventListener('click', () => {
          activeCategory = 'all';
          searchQuery = '';
          const searchInput = document.getElementById('gallery-search-input');
          if (searchInput) searchInput.value = '';
          document.querySelectorAll('.filter-pill').forEach((p) => {
            p.classList.toggle('is-active', p.getAttribute('data-category') === 'all');
          });
          renderGallery();
        });
      }
      return;
    }

    let cardsHtml = '';
    filtered.forEach((fig) => {
      const originalIndex = FIGURES.findIndex((f) => f.id === fig.id);
      cardsHtml += `
        <article class="gallery-card" data-id="${fig.id}" data-index="${originalIndex}" role="button" tabindex="0" aria-label="Open figure ${fig.title}">
          <div class="gallery-card__preview">
            <img src="./assets/figures/${fig.file}" alt="${fig.title}" loading="lazy" class="gallery-card__img" onerror="this.onerror=null; this.src='https://raw.githubusercontent.com/mokshithmiryalamk/Placement_Predict_ML/main/reports/figures/${fig.file}';" />
            <span class="gallery-card__zoom-indicator" aria-hidden="true">🔍 Inspect</span>
          </div>
          <div class="gallery-card__body">
            <div class="gallery-card__meta">
              <span class="badge badge--pill">${fig.categoryLabel}</span>
              <span class="gallery-card__filename">${fig.file}</span>
            </div>
            <h4 class="gallery-card__title">${fig.title}</h4>
            <p class="gallery-card__desc">${fig.desc}</p>
          </div>
        </article>
      `;
    });

    grid.innerHTML = cardsHtml;

    // Attach click listeners to cards
    grid.querySelectorAll('.gallery-card').forEach((card) => {
      card.addEventListener('click', () => {
        const idx = parseInt(card.getAttribute('data-index'), 10);
        openModal(idx);
      });
      card.addEventListener('keydown', (e) => {
        if (e.key === 'Enter' || e.key === ' ') {
          e.preventDefault();
          const idx = parseInt(card.getAttribute('data-index'), 10);
          openModal(idx);
        }
      });
    });
  }

  /**
   * Modal Management
   */
  function openModal(index) {
    if (index < 0 || index >= FIGURES.length) return;
    currentModalIndex = index;
    lastFocusedElement = document.activeElement;
    const fig = FIGURES[index];

    const modal = document.getElementById('figure-modal');
    const modalImg = document.getElementById('modal-img');
    const modalTitle = document.getElementById('modal-title');
    const modalCategory = document.getElementById('modal-category');
    const modalFilename = document.getElementById('modal-filename');
    const modalDesc = document.getElementById('modal-desc');
    const modalCounter = document.getElementById('modal-counter');

    if (!modal) return;

    modalImg.src = `./assets/figures/${fig.file}`;
    modalImg.alt = fig.title;
    modalTitle.textContent = fig.title;
    modalCategory.textContent = fig.categoryLabel;
    modalFilename.textContent = `reports/figures/${fig.file}`;
    modalDesc.textContent = fig.desc;
    if (modalCounter) {
      modalCounter.textContent = `${index + 1} of ${FIGURES.length}`;
    }

    modal.classList.add('is-open');
    modal.setAttribute('aria-hidden', 'false');
    document.body.style.overflow = 'hidden';

    // Focus close button for accessibility
    const closeBtn = document.getElementById('modal-close-btn');
    if (closeBtn) {
      setTimeout(() => closeBtn.focus(), 50);
    }
  }

  function closeModal() {
    const modal = document.getElementById('figure-modal');
    if (!modal) return;
    modal.classList.remove('is-open');
    modal.setAttribute('aria-hidden', 'true');
    document.body.style.overflow = '';
    currentModalIndex = -1;

    // Restore focus to the card that triggered the modal
    if (lastFocusedElement && typeof lastFocusedElement.focus === 'function') {
      lastFocusedElement.focus();
    }
  }

  function nextModal() {
    if (currentModalIndex === -1) return;
    const nextIdx = (currentModalIndex + 1) % FIGURES.length;
    openModal(nextIdx);
  }

  function prevModal() {
    if (currentModalIndex === -1) return;
    const prevIdx = (currentModalIndex - 1 + FIGURES.length) % FIGURES.length;
    openModal(prevIdx);
  }

  /**
   * Setup Event Listeners
   */
  function setupListeners() {
    // SHAP Model Switcher Buttons
    document.querySelectorAll('.shap-model-btn').forEach((btn) => {
      btn.addEventListener('click', () => {
        const modelKey = btn.getAttribute('data-model');
        renderShapChart(modelKey);
      });
    });

    // Category Filter Pills
    document.querySelectorAll('.filter-pill').forEach((pill) => {
      pill.addEventListener('click', () => {
        document.querySelectorAll('.filter-pill').forEach((p) => p.classList.remove('is-active'));
        pill.classList.add('is-active');
        activeCategory = pill.getAttribute('data-category');
        renderGallery();
      });
    });

    // Live Search Input
    const searchInput = document.getElementById('gallery-search-input');
    if (searchInput) {
      searchInput.addEventListener('input', (e) => {
        searchQuery = e.target.value;
        renderGallery();
      });
    }

    // Modal Close Button
    const closeBtn = document.getElementById('modal-close-btn');
    if (closeBtn) {
      closeBtn.addEventListener('click', closeModal);
    }

    // Modal Backdrop Click
    const modal = document.getElementById('figure-modal');
    if (modal) {
      modal.addEventListener('click', (e) => {
        if (e.target === modal || e.target.classList.contains('figure-modal__backdrop')) {
          closeModal();
        }
      });
    }

    // Next / Prev Buttons
    const nextBtn = document.getElementById('modal-next-btn');
    const prevBtn = document.getElementById('modal-prev-btn');
    if (nextBtn) nextBtn.addEventListener('click', nextModal);
    if (prevBtn) prevBtn.addEventListener('click', prevModal);

    // Global Keydown (Escape, ArrowLeft, ArrowRight, Focus Trap)
    document.addEventListener('keydown', (e) => {
      const modalEl = document.getElementById('figure-modal');
      if (modalEl && modalEl.classList.contains('is-open')) {
        if (e.key === 'Escape') {
          e.preventDefault();
          closeModal();
        } else if (e.key === 'ArrowRight') {
          e.preventDefault();
          nextModal();
        } else if (e.key === 'ArrowLeft') {
          e.preventDefault();
          prevModal();
        } else if (e.key === 'Tab') {
          // Trap focus within the modal controls
          const focusable = Array.from(modalEl.querySelectorAll('button:not([disabled])'));
          if (focusable.length > 0) {
            const first = focusable[0];
            const last = focusable[focusable.length - 1];
            if (e.shiftKey && document.activeElement === first) {
              e.preventDefault();
              last.focus();
            } else if (!e.shiftKey && document.activeElement === last) {
              e.preventDefault();
              first.focus();
            }
          }
        }
      }
    });

    // Re-render when switching to SHAP tab
    const shapTab = document.getElementById('tab-shap');
    if (shapTab) {
      shapTab.addEventListener('click', () => {
        setTimeout(() => {
          renderShapChart(activeShapModel);
          renderGallery();
        }, 50);
      });
    }
  }

  /**
   * Initialization
   */
  function init() {
    renderShapChart('xgboost');
    renderGallery();
    setupListeners();
  }

  document.addEventListener('DOMContentLoaded', init);

  // Export
  const root = typeof window !== 'undefined' ? window : (typeof global !== 'undefined' ? global : this);
  root.ShapGallery = {
    init: init,
    figures: FIGURES,
    shapData: SHAP_DATA
  };
})();
