/**
 * Placement Prediction Research Console - Environment-Agnostic API Configuration
 * Centralizes backend base URL resolution and endpoint paths without build-tool dependencies.
 */

(function () {
  'use strict';

  const LOCAL_API_BASE_URL = 'http://127.0.0.1:8000';
  // Production Render HTTPS URL will be configured in Stage 3.
  const PRODUCTION_API_BASE_URL = '';

  const ENDPOINTS = {
    health: '/health',
    predict: '/api/v1/predict'
  };

  const REQUEST_TIMEOUT_MS = 45000;

  function isLocalEnvironment() {
    if (typeof window === 'undefined' || !window.location) return true;
    const host = window.location.hostname;
    return host === 'localhost' || host === '127.0.0.1' || host === '';
  }

  function resolveApiBaseUrl() {
    if (typeof window !== 'undefined' && typeof window.PLACEMENT_API_BASE_URL === 'string') {
      const override = window.PLACEMENT_API_BASE_URL.trim().replace(/\/+$/, '');
      if (override) {
        if (!isLocalEnvironment() && override.startsWith('http://')) {
          return '';
        }
        return override;
      }
    }

    if (isLocalEnvironment()) {
      return LOCAL_API_BASE_URL;
    }

    const prod = PRODUCTION_API_BASE_URL.trim().replace(/\/+$/, '');
    if (!prod || prod.includes('localhost') || prod.includes('127.0.0.1') || prod.startsWith('http://')) {
      return '';
    }
    return prod;
  }

  function getApiUrl(endpointKey) {
    const base = resolveApiBaseUrl();
    const path = ENDPOINTS[endpointKey];
    if (!base || !path) return null;
    return `${base}${path}`;
  }

  const root = typeof window !== 'undefined' ? window : (typeof global !== 'undefined' ? global : this);
  root.PlacementConfig = {
    LOCAL_API_BASE_URL: LOCAL_API_BASE_URL,
    PRODUCTION_API_BASE_URL: PRODUCTION_API_BASE_URL,
    ENDPOINTS: ENDPOINTS,
    REQUEST_TIMEOUT_MS: REQUEST_TIMEOUT_MS,
    isLocalEnvironment: isLocalEnvironment,
    resolveApiBaseUrl: resolveApiBaseUrl,
    getApiUrl: getApiUrl
  };
})();
