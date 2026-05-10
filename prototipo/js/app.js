/* ============================================
   CLAUDE PRO - Window Controls Script
   Shared across all pages
   ============================================ */

(function () {
  'use strict';

  // ── Close Button (✕) ──
  // Shows a fade-out animation then redirects to a "closed" state
  var btnClose = document.getElementById('btn-close');
  if (btnClose) {
    btnClose.addEventListener('click', function () {
      var app = document.getElementById('app');
      if (!app) return;

      // Animate out
      app.style.transition = 'opacity 0.4s ease, transform 0.4s ease';
      app.style.opacity = '0';
      app.style.transform = 'scale(0.92)';

      setTimeout(function () {
        // Show "closed" overlay
        document.body.innerHTML = '';

        var overlay = document.createElement('div');
        overlay.id = 'closed-overlay';
        overlay.style.cssText = [
          'position: fixed',
          'inset: 0',
          'background: linear-gradient(135deg, #060a14 0%, #0a0e1a 50%, #0d1225 100%)',
          'display: flex',
          'flex-direction: column',
          'align-items: center',
          'justify-content: center',
          'gap: 1.5rem',
          'font-family: Inter, sans-serif',
          'color: #64748b',
          'animation: fadeIn 0.5s ease'
        ].join(';');

        // Closed icon
        var icon = document.createElement('div');
        icon.style.cssText = [
          'width: 60px',
          'height: 60px',
          'border-radius: 50%',
          'border: 2px solid #1e293b',
          'display: flex',
          'align-items: center',
          'justify-content: center',
          'font-size: 1.5rem',
          'color: #ef4444',
          'background: rgba(239, 68, 68, 0.08)'
        ].join(';');
        icon.textContent = '✕';

        // Message
        var msg = document.createElement('p');
        msg.style.cssText = 'font-size: 0.85rem; letter-spacing: 1px; text-transform: uppercase;';
        msg.textContent = 'Aplicativo fechado';

        // Reopen button
        var btn = document.createElement('a');
        btn.href = 'index.html';
        btn.style.cssText = [
          'margin-top: 0.5rem',
          'padding: 0.6rem 2rem',
          'background: #2563eb',
          'color: #fff',
          'border-radius: 10px',
          'font-size: 0.8rem',
          'font-weight: 700',
          'letter-spacing: 0.5px',
          'text-decoration: none',
          'transition: all 0.25s ease',
          'box-shadow: 0 2px 12px rgba(37, 99, 235, 0.4)'
        ].join(';');
        btn.textContent = 'Reabrir';
        btn.addEventListener('mouseenter', function () {
          btn.style.transform = 'translateY(-2px)';
          btn.style.boxShadow = '0 6px 24px rgba(37, 99, 235, 0.5)';
        });
        btn.addEventListener('mouseleave', function () {
          btn.style.transform = 'translateY(0)';
          btn.style.boxShadow = '0 2px 12px rgba(37, 99, 235, 0.4)';
        });

        overlay.appendChild(icon);
        overlay.appendChild(msg);
        overlay.appendChild(btn);
        document.body.appendChild(overlay);
      }, 400);
    });
  }

  // ── Minimize Button (−) ──
  // Navigates to the minimized view
  var btnMinimize = document.getElementById('btn-minimize');
  if (btnMinimize) {
    btnMinimize.addEventListener('click', function () {
      // Don't minimize if already on minimized page
      if (window.location.pathname.indexOf('minimized') !== -1) return;

      var app = document.getElementById('app');
      if (!app) return;

      // Animate shrink
      app.style.transition = 'opacity 0.3s ease, transform 0.3s ease';
      app.style.opacity = '0';
      app.style.transform = 'scale(0.85) translateY(-20px)';

      setTimeout(function () {
        window.location.href = 'minimized.html';
      }, 300);
    });
  }

})();
