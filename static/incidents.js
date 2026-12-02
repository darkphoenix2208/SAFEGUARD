const el = id => document.getElementById(id);
const canvas = el('zone');
const ctx = canvas.getContext('2d');
let polygon = [], cursor = [.5, .5], preview = null, incidents = [];
let selected = null, frames = [], timer = null, generation = 0;

async function api(url, method = 'GET', data) {
    const response = await fetch(url, { method, headers: data ? {'Content-Type': 'application/json'} : {}, body: data && JSON.stringify(data) });
    const result = await response.json();
    if (!response.ok) throw new Error(result.error || 'Request failed');
    return result;
}

function run(task) {
    return async event => {
        event?.preventDefault();
        try { await task(event); }
        catch (error) { el('status').textContent = error.message; }
    };
}

function draw() {
    ctx.fillStyle = '#080e17';
    ctx.fillRect(0, 0, 640, 360);
    if (preview) ctx.drawImage(preview, 0, 0, 640, 360);
    if (polygon.length) {
        ctx.beginPath();
        polygon.forEach(([x, y], i) => i ? ctx.lineTo(x * 640, y * 360) : ctx.moveTo(x * 640, y * 360));
        if (polygon.length > 2) ctx.closePath();
        ctx.strokeStyle = '#fbd390';
        ctx.fillStyle = '#fbd3903b';
        ctx.lineWidth = 2;
        ctx.fill();
        ctx.stroke();
    }
    for (const [x, y] of polygon) {
        ctx.fillStyle = '#fbd390';
        ctx.fillRect(x * 640 - 3, y * 360 - 3, 6, 6);
    }
    if (document.activeElement === canvas) {
        ctx.strokeStyle = '#9be5db';
        ctx.strokeRect(cursor[0] * 640 - 4, cursor[1] * 360 - 4, 8, 8);
    }
}

function addPoint(point) {
    if (polygon.length < 16) polygon.push(point);
    draw();
}

canvas.onclick = event => {
    const box = canvas.getBoundingClientRect();
    addPoint([(event.clientX - box.left) / box.width, (event.clientY - box.top) / box.height]);
};
canvas.onfocus = canvas.onblur = draw;
canvas.onkeydown = event => {
    const steps = {ArrowLeft: [-1, 0], ArrowRight: [1, 0], ArrowUp: [0, -1], ArrowDown: [0, 1]};
    if (steps[event.key]) {
        event.preventDefault();
        cursor = cursor.map((n, i) => Math.max(0, Math.min(1, n + steps[event.key][i] * .025)));
        draw();
    } else if (event.key === 'Enter') {
        event.preventDefault();
        addPoint([...cursor]);
    }
};
el('undo').onclick = () => { polygon.pop(); draw(); };
el('clear').onclick = () => { polygon = []; draw(); };
el('preview').onclick = () => {
    const image = new Image();
    image.onload = () => { preview = image; draw(); };
    image.onerror = () => { el('status').textContent = 'Start the camera on the live dashboard to capture a preview.'; };
    image.src = '/api/zone/preview?v=' + Date.now();
};
async function loadZone() {
    const zone = await api('/api/zone');
    polygon = zone.danger_zone_norm;
    el('zone-name').value = zone.name;
    el('seconds').value = zone.dwell_threshold_sec;
    draw();
}
el('zone-form').onsubmit = run(async () => {
    await api('/api/zone', 'PUT', {name: el('zone-name').value, dwell_threshold_sec: el('seconds').valueAsNumber, danger_zone_norm: polygon});
    el('status').textContent = 'Zone saved. Dwell starts again under the new rule.';
});

function showFrame(index) {
    el('scrub').value = index;
    el('evidence').src = 'data:image/jpeg;base64,' + frames[index].image;
    el('offset').textContent = new Intl.NumberFormat(undefined, {maximumFractionDigits: 2, signDisplay: 'always'}).format(frames[index].offset) + ' s';
}
function pause() {
    clearTimeout(timer);
    timer = null;
    el('play').textContent = 'Play';
}
function jump() {
    const index = frames.findIndex(frame => frame.offset >= 0);
    showFrame(Math.max(0, index));
}
el('trigger').onclick = () => { pause(); jump(); };
el('scrub').oninput = () => { pause(); showFrame(+el('scrub').value); };
el('play').onclick = () => {
    if (timer) return pause();
    let index = +el('scrub').value;
    if (index === frames.length - 1) index = 0;
    el('play').textContent = 'Pause';
    function advance() {
        showFrame(index);
        if (index === frames.length - 1) return pause();
        const delay = (frames[index + 1].offset - frames[index].offset) * 1000;
        index++;
        timer = setTimeout(advance, Math.max(40, delay));
    }
    advance();
};

async function openIncident(incident) {
    const request = ++generation;
    pause();
    el('review').hidden = true;
    const result = await api('/api/incidents/' + incident.id);
    if (request !== generation) return;
    selected = incident.id;
    frames = result.frames;
    el('reason').textContent = incident.message + ' · Threshold ' + incident.zone.dwell_threshold_sec + ' s · ' + incident.model;
    el('verdict').value = incident.verdict || '';
    el('note').value = incident.note || '';
    el('review').hidden = false;
    el('evidence').hidden = false;
    el('empty').hidden = true;
    el('scrub').max = frames.length - 1;
    for (const id of ['play', 'scrub', 'trigger']) el(id).disabled = false;
    jump();
    renderList();
}
function renderList() {
    const list = el('timeline');
    list.replaceChildren();
    const filter = el('filter').value;
    for (const incident of incidents.filter(item => !filter || (item.verdict || 'pending') === filter)) {
        const row = document.createElement('li');
        const button = document.createElement('button');
        button.className = 'quiet';
        button.setAttribute('aria-current', String(incident.id === selected));
        button.textContent = incident.zone.name + ' · ' + new Date(incident.timestamp).toLocaleString() + ' · ' + (incident.verdict || 'Needs review').replace('_', ' ');
        button.onclick = run(() => openIncident(incident));
        row.append(button);
        list.append(row);
    }
    if (!list.children.length) list.textContent = 'No matching incidents';
}
async function refresh() { incidents = await api('/api/incidents'); renderList(); }
el('refresh').onclick = run(async () => {
    await refresh();
    const incident = incidents.find(item => item.id === selected);
    if (incident) await openIncident(incident);
});
el('filter').onchange = renderList;
el('review').onsubmit = run(async () => {
    await api('/api/incidents/' + selected, 'PATCH', {verdict: el('verdict').value, note: el('note').value});
    el('status').textContent = 'Review saved.';
    await refresh();
});
el('delete').onclick = run(async () => {
    if (!confirm('Delete this incident evidence and review?')) return;
    await api('/api/incidents/' + selected, 'DELETE');
    generation++;
    pause();
    selected = null;
    el('review').hidden = el('evidence').hidden = true;
    el('evidence').removeAttribute('src');
    el('reason').textContent = el('offset').textContent = '';
    el('empty').hidden = false;
    for (const id of ['play', 'scrub', 'trigger']) el(id).disabled = true;
    await refresh();
});
run(loadZone)();
run(async () => {
    await refresh();
    const key = new URLSearchParams(location.search).get('id');
    const incident = incidents.find(item => item.id === key);
    if (incident) await openIncident(incident);
    else if (key) el('status').textContent = 'Evidence is unavailable or has expired. Refresh to check again.';
})();
