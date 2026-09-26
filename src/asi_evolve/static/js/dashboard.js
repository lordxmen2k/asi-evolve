// asi-evolve dashboard polling loop
const RUN_ID = document.querySelector('.run-id')?.textContent || 'default';

const POLL_INTERVAL_MS = 2000;

async function fetchJSON(path) {
    try {
        const r = await fetch(path);
        if (!r.ok) return null;
        return await r.json();
    } catch (e) {
        console.warn(`fetch failed: ${path}`, e);
        return null;
    }
}

function fmtElapsed(seconds) {
    if (seconds == null) return '—';
    const s = Math.floor(seconds);
    const m = Math.floor(s / 60);
    const h = Math.floor(m / 60);
    if (h > 0) return `${h}h ${m % 60}m ${s % 60}s`;
    if (m > 0) return `${m}m ${s % 60}s`;
    return `${s}s`;
}

function fmtScore(s) {
    if (s == null) return '—';
    return s.toFixed(4);
}

function escapeHtml(s) {
    return (s || '').replace(/[&<>"']/g, c => ({
        '&': '&amp;', '<': '&lt;', '>': '&gt;', '"': '&quot;', "'": '&#39;'
    }[c]));
}

async function updateStatus() {
    const s = await fetchJSON(`/api/run/${RUN_ID}/status`);
    if (!s) return;
    document.getElementById('provider').textContent = s.provider || '—';
    document.getElementById('model').textContent = s.model || '—';
    document.getElementById('round').textContent = s.round || '—';
    document.getElementById('max-rounds').textContent = s.max_rounds || '—';
    document.getElementById('best-score').textContent = fmtScore(s.best_score);
    document.getElementById('last-score').textContent = fmtScore(s.last_score);
    document.getElementById('elapsed').textContent = fmtElapsed(s.elapsed_seconds);
    // Tag the status card with the current round state so the polling-stop
    // logic can read it without re-fetching.
    const card = document.querySelector('.card.status') || document.querySelector('.status');
    if (card) card.dataset.round = s.round || '';
    if (s.stop_reason) {
        card.dataset.stopReason = s.stop_reason;
    }

    if (s.stop_requested) {
        const btn = document.getElementById('stop-btn');
        btn.textContent = 'Stopping...';
        btn.disabled = true;
    }
}

async function updateBest() {
    const b = await fetchJSON(`/api/run/${RUN_ID}/best`);
    if (!b || !b.candidates || b.candidates.length === 0) return;
    const c = b.candidates[0];
    const el = document.getElementById('best-content');
    el.innerHTML = `
        <div class="motivation">${escapeHtml(c.motivation || '(no motivation)')}</div>
        <pre>${escapeHtml(c.code || '(no code)')}</pre>
    `;
}

async function updateHistory() {
    const h = await fetchJSON(`/api/run/${RUN_ID}/history`);
    if (!h || !h.history || h.history.length === 0) return;
    const tbody = document.querySelector('#history-table tbody');
    tbody.innerHTML = h.history.map(row => {
        const meta = row.metadata || {};
        const score = row.score != null ? row.score.toFixed(4)
                       : (meta.score != null ? meta.score.toFixed(4) : '—');
        // Motivation comes from the database node, not the eval results.json
        const motivation = (row.motivation || meta.motivation || '').slice(0, 120);
        return `<tr>
            <td>${row.round}</td>
            <td class="score">${score}</td>
            <td>${escapeHtml(motivation || '(no motivation)')}</td>
        </tr>`;
    }).join('');
}

async function updateCognition() {
    const c = await fetchJSON(`/api/run/${RUN_ID}/cognition`);
    if (!c || !c.items || c.items.length === 0) return;
    const el = document.getElementById('cognition-content');
    // Distinguish user-seeded items from auto-added Analyzer insights
    // via the per-item `source` field written by Cognition.add().
    const userCount = c.items.filter(i => i.source !== 'auto/Analyzer').length;
    const autoCount = c.items.length - userCount;
    const hint = autoCount > 0
        ? `(${userCount} from your --cognition file, ${autoCount} auto-added by Analyzer)`
        : `(from your --cognition file; pass --cognition-auto-add to grow this list)`;
    el.innerHTML = `<p class="muted">${c.count} cognition items loaded
        <span class="hint">${hint}</span>.</p>` +
        c.items.map((item, i) => {
            const title = item.metadata?.title || `item ${i}`;
            const content = item.content || '';
            const tag = item.source === 'auto/Analyzer' ? ' 🤖' : '';
            return `<details><summary>${escapeHtml(title)} (chunk ${i})${escapeHtml(tag)}</summary>
                <pre>${escapeHtml(content)}</pre>
                </details>`;
        }).join('');
}

document.getElementById('stop-btn').addEventListener('click', async () => {
    if (!confirm('Stop this run? The current round will complete first.')) return;
    await fetch(`/api/run/${RUN_ID}/stop`, { method: 'GET' });
});

// Initial fetch + polling loop
let pollTimer = null;
let pollingActive = true;

async function tick() {
    await Promise.all([updateStatus(), updateBest(), updateHistory(), updateCognition()]);
    // After this tick, check the current round state. If the run is complete
    // (status.round === 'complete'), stop polling — there's nothing new to
    // show and constant re-renders make it harder to inspect the final state.
    const status = document.querySelector('#status-card')?.dataset?.round;
    if (status === 'complete' && pollingActive) {
        pollingActive = false;
        if (pollTimer !== null) {
            clearInterval(pollTimer);
            pollTimer = null;
            console.log('[asi-evolve] polling stopped — run complete');
        }
    }
}

tick();
pollTimer = setInterval(tick, POLL_INTERVAL_MS);

// Re-arm polling if the user clicks Stop (in case the run keeps going after a
// soft-stop, or the user wants to monitor a fresh restart). For now this is
// disabled — once stopped, the dashboard freezes. Use 'Reload' to refresh.
