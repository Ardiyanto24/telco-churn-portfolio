// Telco Customer Churn Prediction — Interactive Walkthrough
// Shared vanilla-JS behavior for web/en/ and web/id/ (no build step, no dependencies)

(function () {
  'use strict';

  var LANG_KEY = 'tccp-lang';

  function currentLang() {
    return document.documentElement.getAttribute('data-lang') || 'en';
  }

  function initLangPersistence() {
    try {
      localStorage.setItem(LANG_KEY, currentLang());
    } catch (e) { /* localStorage unavailable — ignore, switcher still works via links */ }
  }

  function initStepper() {
    var stepButtons = Array.prototype.slice.call(document.querySelectorAll('.step-btn[data-stage]'));
    var panels = Array.prototype.slice.call(document.querySelectorAll('.stage-panel'));
    if (!stepButtons.length || !panels.length) return;

    function activate(stageId, opts) {
      opts = opts || {};
      var found = false;
      panels.forEach(function (p) {
        var isMatch = p.getAttribute('data-stage') === stageId;
        p.classList.toggle('active', isMatch);
        if (isMatch) found = true;
      });
      if (!found) {
        panels[0].classList.add('active');
        stageId = panels[0].getAttribute('data-stage');
      }
      stepButtons.forEach(function (b) {
        b.classList.toggle('active', b.getAttribute('data-stage') === stageId);
      });
      if (opts.scroll) {
        document.getElementById('stage-top').scrollIntoView({ behavior: 'smooth', block: 'start' });
      }
      if (opts.updateHash !== false) {
        history.replaceState(null, '', '#' + stageId);
      }
    }

    stepButtons.forEach(function (btn) {
      btn.addEventListener('click', function () {
        activate(btn.getAttribute('data-stage'), { scroll: true });
      });
    });

    document.querySelectorAll('[data-goto]').forEach(function (el) {
      el.addEventListener('click', function () {
        activate(el.getAttribute('data-goto'), { scroll: true });
      });
    });

    var initial = (location.hash || '').replace('#', '');
    var validIds = panels.map(function (p) { return p.getAttribute('data-stage'); });
    if (initial && validIds.indexOf(initial) !== -1) {
      activate(initial, { updateHash: false });
    } else {
      activate(validIds[0], { updateHash: false });
    }
  }

  document.addEventListener('DOMContentLoaded', function () {
    initLangPersistence();
    initStepper();
  });
})();
