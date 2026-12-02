const byId = id => document.getElementById(id);
const stage = byId('site').getContext('2d');
let timer = null, alerts = [];
const paths = [
    {name: 'Outside pass', start: 0, end: 3, x: t => 80 + 150 * t, y: 275},
    {name: 'Brief crossing', start: 3, end: 6, x: t => 60 + 225 * (t - 3), y: 175},
    {name: 'Sustained entry', start: 6, end: 12, x: t => Math.min(365, 100 + 140 * (t - 6)), y: 175},
];
function observation(frame) {
    const t = frame / 10;
    const path = paths.find(item => t >= item.start && t < item.end) || paths[2];
    return {path, x: path.x(t), y: path.y};
}
function compute() {
    let entry = null, prev = null, recorded = false;
    const limit = byId('limit').valueAsNumber;
    const left = +byId('left').value;
    alerts = [];
    for (let frame = 0; frame <= 120; frame++) {
        const {path, x, y} = observation(frame);
        if (path !== prev || x < left || x > 470 || y < 86 || y > 245) {
            entry = null;
            recorded = false;
        }
        prev = path;
        if (x < left || x > 470 || y < 86 || y > 245) continue;
        entry ??= frame;
        if (!recorded && frame - entry >= Math.round(10 * limit)) {
            alerts.push({path, frame, dwell: (frame - entry) / 10});
            recorded = true;
        }
    }
    byId('jump').disabled = !alerts.length;
    const list = byId('moments');
    list.replaceChildren();
    for (const alert of alerts) {
        const row = document.createElement('li');
        const button = document.createElement('button');
        button.className = 'quiet';
        button.textContent = alert.path.name + ' · ' + (alert.frame / 10).toFixed(1) + ' s';
        button.onclick = () => { pause(); show(alert.frame); };
        row.append(button);
        list.append(row);
    }
    if (!alerts.length) list.textContent = 'No incidents at these settings.';
    show(+byId('seek').value);
}
function show(frame) {
    byId('seek').value = frame;
    byId('clock').textContent = (frame / 10).toFixed(1) + ' s';
    stage.fillStyle = '#142235';
    stage.fillRect(0, 0, 640, 360);
    stage.strokeStyle = '#26384d';
    for (let x = 0; x < 640; x += 32) for (let y = 0; y < 360; y += 32) stage.strokeRect(x, y, 32, 32);
    const left = +byId('left').value;
    stage.fillStyle = '#f6bc6133';
    stage.fillRect(left, 86, 470 - left, 159);
    stage.strokeStyle = '#f6bc61';
    stage.lineWidth = 2;
    stage.strokeRect(left, 86, 470 - left, 159);
    stage.fillStyle = '#f6bc61';
    stage.font = '16px system-ui';
    stage.fillText('RESTRICTED AREA', left + 12, 110);
    const {path, x, y} = observation(frame);
    const incident = alerts.find(alert => alert.path === path && alert.frame <= frame);
    stage.beginPath();
    stage.arc(x, y, 15, 0, Math.PI * 2);
    stage.fillStyle = incident ? '#ffa098' : '#9be5db';
    stage.fill();
    stage.fillStyle = '#dcecf7';
    stage.fillText(path.name, Math.min(x + 22, 485), y + 5);
    const message = incident ? 'Alert fired after ' + incident.dwell.toFixed(1) + ' s inside the zone.' : path.name + ' · No alert at this point.';
    if (byId('event').textContent !== message) byId('event').textContent = message;
}
function pause() {
    clearInterval(timer);
    timer = null;
    byId('start').textContent = 'Play demo';
}
byId('start').onclick = () => {
    if (timer) return pause();
    if (+byId('seek').value === 120) show(0);
    byId('start').textContent = 'Pause';
    timer = setInterval(() => {
        const frame = +byId('seek').value + 1;
        show(frame);
        if (frame === 120) pause();
    }, 100);
};
byId('jump').onclick = () => { pause(); show(alerts[0].frame); };
byId('seek').oninput = () => { pause(); show(+byId('seek').value); };
byId('limit').oninput = byId('left').oninput = compute;
compute();
