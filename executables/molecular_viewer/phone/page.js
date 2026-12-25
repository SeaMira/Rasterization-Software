'use strict';
// The page of the phone. The computer decides everything: this sends gestures and orders, and shows what comes back.
// The messages are described in docs/molecular_viewer.md.

const PROTOCOL = 2;
const $ = selector => document.querySelector(selector);
const canvas = $('#image'), pen = canvas.getContext('2d', { alpha: false });
const make = (tag, properties = {}, ...children) => {
  const node = Object.assign(document.createElement(tag), properties);
  node.append(...children);
  return node;
};

// ---------------------------------------------------------------- connection

let socket = null, tries = 0, lastWord = 0, stopped = false, retry = 0;
let key = location.hash.slice(1);
if (key) history.replaceState(null, '', location.pathname);  // it works once: it must not stay in the address

const send = message => {
  if (!socket || socket.readyState !== WebSocket.OPEN) return false;
  socket.send(JSON.stringify(message));
  return true;
};

function connect() {
  clearTimeout(retry);
  const mine = socket = new WebSocket((location.protocol === 'https:' ? 'wss://' : 'ws://') + location.host + '/ws');
  mine.binaryType = 'arraybuffer';
  lastWord = performance.now();
  mine.onopen = () => mine.send(JSON.stringify({ type: 'hello', protocol: PROTOCOL, key, device: localStorage.getItem('device') || '' }));
  mine.onmessage = event => {
    if (mine !== socket) return;
    lastWord = performance.now();
    if (typeof event.data === 'string') {
      const message = JSON.parse(event.data);
      (handlers[message.type] || (() => {}))(message);
    } else imagePart(event.data);
  };
  mine.onclose = event => {
    if (mine !== socket) return;
    socket = null;
    forgetGestures();
    hangUp();
    if (event.code === 4001) return stop('Este código ya no sirve.\nLee uno nuevo en el PC: menú Teléfono.');
    if (event.code === 4002) return stop('Otro teléfono está usando el visor.', 'Usarlo aquí');
    if (event.code === 4003) return stop('El visor se cerró en el PC.', 'Conectar otra vez');
    say('Sin conexión con el PC. Reintentando…');
    if (!document.hidden) retry = setTimeout(connect, Math.min(3000, 300 * 2 ** tries++));
  };
}

function stop(text, again) {
  stopped = true;
  say(text, again, () => { stopped = false; say('Conectando…'); connect(); });
}

setInterval(() => {
  if (!socket) return;
  if (performance.now() - lastWord > 6000) {  // the network went away without saying so
    const old = socket;
    socket = null;
    old.close();
    forgetGestures();
    say('Sin conexión con el PC. Reintentando…');
    connect();
  } else send({ type: 'ping', t: Math.round(performance.now()) });
}, 2000);

document.addEventListener('visibilitychange', () => {
  if (!document.hidden && !socket && !stopped) { tries = 0; connect(); }
  send({ type: 'visible', value: !document.hidden });
  if (!document.hidden) keepAwake();
});
addEventListener('online', () => { if (!socket && !stopped) { tries = 0; connect(); } });

let awake = null;
async function keepAwake() {
  try { if (!awake || awake.released) awake = await navigator.wakeLock.request('screen'); } catch { /* it is only a comfort */ }
}

// ---------------------------------------------------------------- what the computer says

let status = {}, scenes = [], options = [], values = {}, off = new Set(), problemShown = '';
const numbers = { fps: 0, trip: null, delay: [], images: 0, total: 0, bytes: 0, shown: 0, rate: 0, size: '', level: 0, video: false, kbps: 0, wait: 0, encode: 0, decode: null, hold: null };

const handlers = {
  welcome(message) {
    localStorage.setItem('device', message.device);
    key = '';
    tries = 0;
    received = 0;
    parts = null;
    shownImage = -1;
    say('');
    sendSize();
    hangUp();
    if (canShowVideo()) send({ type: 'video', value: true });
    if (document.hidden) send({ type: 'visible', value: false });
    keepAwake();
  },
  ping(message) { send({ type: 'pong', t: message.t }); },
  pong(message) { numbers.trip = performance.now() - message.t; },
  scenes(message) { scenes = message.names; draw('scene'); },
  options(message) { options = message.list; draw('look', 'version'); },
  values(message) {
    Object.assign(values, message.values);
    off = new Set(message.off);
    refreshOptions();
  },
  status(message) {
    const before = status;
    status = message;
    $('#title').textContent = `${message.version} · ${message.scene}`;
    $('#control').hidden = message.control;
    $('#back').disabled = !message.back;
    $('#play').hidden = !message.trajectory;
    $('#play').textContent = message.playing ? 'Pausar' : 'Reproducir';
    $('#selection').hidden = !message.selection.length;
    $('#selection span').textContent = message.selection.join('\n');
    if (message.error !== problemShown) {
      problemShown = message.error;
      say(message.error, 'Entendido', () => send({ type: 'command', id: 'dismiss' }));
    }
    if (before.scene !== message.scene || before.atoms !== message.atoms || before.undo !== message.undo || before.redo !== message.redo) draw('scene');
    draw('data');
  },
  times(message) { Object.assign(numbers, message); },
  offer(message) { answer(message.sdp).catch(() => { hangUp(); send({ type: 'video', value: false }); }); },
  busy(message) { if (message.text || !problemShown) say(message.text); },
  ok() {},
  err(message) {
    toast(message.text);
    pending.delete(message.id);
    refreshOptions();
  },
};

/** Text over the image; empty takes it away. */
function say(text, button = '', action = null) {
  const box = $('#message'), press = box.querySelector('button');
  box.hidden = !text;
  box.querySelector('p').textContent = text;
  press.hidden = !button;
  press.textContent = button;
  press.onclick = () => { box.hidden = true; if (action) action(); };
}

let toastTimer = 0;
function toast(text) {
  $('#toast').textContent = text;
  $('#toast').classList.add('shown');
  clearTimeout(toastTimer);
  toastTimer = setTimeout(() => $('#toast').classList.remove('shown'), 3500);
}

// ---------------------------------------------------------------- image

let received = 0, parts = null, shownImage = -1, shown = null, shownTime = 0, place = { x: 0, y: 0, width: 1, height: 1 };
const sentAt = new Map();  // gestures that no image shows yet

function imagePart(buffer) {
  const head = new DataView(buffer, 0, 28), word = i => head.getUint32(4 * i, true);
  const number = word(0), start = word(1), total = word(2);
  const bytes = new Uint8Array(buffer, 28);
  received += bytes.length;
  send({ type: 'seen', bytes: received });
  if (!parts || parts.number !== number) {
    if (start !== 0) return;  // the rest of one that was given up
    parts = { number, data: new Uint8Array(total), have: 0, gesture: word(3), sharp: word(5) === 1, time: word(6) };
  }
  parts.data.set(bytes, start);
  parts.have += bytes.length;
  if (parts.have === total) { show(parts); parts = null; }
}

async function show(image) {
  let bitmap;
  try { bitmap = await createImageBitmap(new Blob([image.data], { type: 'image/jpeg' })); } catch { return; }
  // A later one was ready first, or the video already shows something newer.
  if (image.number < shownImage || (videoTime !== null && later32(videoTime, image.time))) return bitmap.close();
  shownImage = image.number;
  if (shown) shown.close();
  shown = bitmap;
  shownTime = image.time;
  canvas.classList.remove('clear');
  paint();
  arrived(image.gesture, performance.now());
  numbers.bytes += image.data.length;
  numbers.size = `${bitmap.width} × ${bitmap.height}`;
}

/** Counts an image, and how long the gestures that it shows had to wait. */
function arrived(gesture, now) {
  for (const [number, time] of sentAt) {
    if (number > gesture) continue;
    numbers.delay.push(now - time);
    if (numbers.delay.length > 60) numbers.delay.shift();
    sentAt.delete(number);
  }
  numbers.images++;
  numbers.total++;
}

/** Where an image of this size is in the page. The proportion is the one of the computer for a moment after turning the phone. */
function setPlace(width, height) {
  const scale = Math.min(canvas.width / width, canvas.height / height);
  width *= scale;
  height *= scale;
  place = { x: (canvas.width - width) / 2, y: (canvas.height - height) / 2, width, height };
}

function paint() {
  pen.fillStyle = '#0c0d0f';
  pen.fillRect(0, 0, canvas.width, canvas.height);
  if (!shown) return;
  setPlace(shown.width, shown.height);
  pen.imageSmoothingQuality = 'medium';
  pen.drawImage(shown, place.x, place.y, place.width, place.height);
}

// ---------------------------------------------------------------- video

// What moves comes as video, by packets that do not wait for a lost one. The computer offers it after the welcome.
// Without it everything works the same with the images of above.
const video = $('#video');
let call = null, channel = null, videoTime = null, counted = null;
const gestureOf = new Map();  // time of an image of the video -> last gesture that it shows
/** The clock of the images turns around: the nearest way says which one is later. */
const later32 = (a, b) => ((a - b) | 0) > 0;

function canShowVideo() {
  return 'RTCPeerConnection' in window && 'requestVideoFrameCallback' in HTMLVideoElement.prototype &&
    !!RTCRtpReceiver.getCapabilities('video')?.codecs.some(codec => codec.mimeType.toLowerCase() === 'video/h264');
}

function hangUp() {
  if (call) call.close();
  call = channel = videoTime = counted = null;
  video.srcObject = null;
  gestureOf.clear();
  canvas.classList.remove('clear');
}

async function answer(sdp) {
  hangUp();
  const mine = call = new RTCPeerConnection();
  mine.ontrack = event => {
    try { event.receiver.jitterBufferTarget = 0; } catch { /* an older browser decides by itself */ }
    video.srcObject = new MediaStream([event.track]);
    video.play().catch(() => {});
  };
  mine.ondatachannel = event => {
    channel = event.channel;
    channel.onmessage = ({ data }) => {
      const message = JSON.parse(data);
      gestureOf.set(message.time, message.gesture);
      if (gestureOf.size > 200) gestureOf.delete(gestureOf.keys().next().value);
    };
  };
  await mine.setRemoteDescription({ type: 'offer', sdp });
  await mine.setLocalDescription(await mine.createAnswer());
  if (mine === call) send({ type: 'answer', sdp: mine.localDescription.sdp });
}

function videoFrame(now, frame) {
  video.requestVideoFrameCallback(videoFrame);
  if (!call) return;
  if (frame.rtpTimestamp === undefined) {  // it could not be known which one is newer, the video or the complete image
    hangUp();
    send({ type: 'video', value: false });
    return;
  }
  if (shown && !later32(frame.rtpTimestamp, shownTime)) return;
  videoTime = frame.rtpTimestamp;
  canvas.classList.add('clear');
  setPlace(frame.width, frame.height);
  numbers.size = `${frame.width} × ${frame.height}`;
  arrived(gestureOf.get(videoTime) ?? -1, frame.expectedDisplayTime);
}
if ('requestVideoFrameCallback' in video) video.requestVideoFrameCallback(videoFrame);

// Twice each second the computer learns what arrived, and with that it decides how much to send.
setInterval(async () => {
  const mine = call;
  if (!mine || mine.connectionState !== 'connected' || document.hidden) { counted = null; return; }
  const report = [...(await mine.getStats()).values()].find(entry => entry.type === 'inbound-rtp' && entry.kind === 'video');
  if (!report || mine !== call) return;
  const before = counted ?? report, since = name => Math.max(0, (report[name] ?? 0) - (before[name] ?? 0));
  counted = report;
  const frames = since('framesDecoded'), given = since('jitterBufferEmittedCount');
  numbers.bytes += since('bytesReceived');
  if (frames) numbers.decode = 1000 * since('totalDecodeTime') / frames;
  if (given) numbers.hold = 1000 * since('jitterBufferDelay') / given;
  send({ type: 'watch', received: since('packetsReceived'), // One that came when it was asked for again was lost too.
    lost: Math.max(since('packetsLost'), since('retransmittedPacketsReceived')), frames });
}, 500);


let sizeTimer = 0;
function sendSize() {
  canvas.width = Math.round(canvas.clientWidth * devicePixelRatio);
  canvas.height = Math.round(canvas.clientHeight * devicePixelRatio);
  paint();
  send({ type: 'viewport', width: canvas.width, height: canvas.height });
}
new ResizeObserver(() => { clearTimeout(sizeTimer); sizeTimer = setTimeout(sendSize, 100); }).observe(canvas);

// ---------------------------------------------------------------- gestures

// One finger turns; two move and zoom. A gesture says all that was moved since it began, and another one begins
// when a finger comes or goes, so that nothing jumps.
const fingers = new Map();
let gesture = null, gestureCount = 0, sequence = 0, waiting = false, lastTap = null, down = null;
const SLACK = 8;  // pixels of the page that a tap may move

const middle = () => {
  const list = [...fingers.values()];
  return { x: list.reduce((sum, f) => sum + f.x, 0) / list.length, y: list.reduce((sum, f) => sum + f.y, 0) / list.length,
    spread: list.length > 1 ? Math.hypot(list[0].x - list[1].x, list[0].y - list[1].y) : 1 };
};
/** A place of the page in the image, 0..1. */
const inImage = point => ({
  x: Math.min(1, Math.max(0, (point.x * devicePixelRatio - place.x) / place.width)),
  y: Math.min(1, Math.max(0, (point.y * devicePixelRatio - place.y) / place.height)),
});

function forgetGestures() {
  fingers.clear();
  gesture = down = null;
  sentAt.clear();
}

function beginGesture() {
  gesture = fingers.size ? { n: ++gestureCount, start: middle(), kind: fingers.size > 1 ? 'move' : 'turn', started: fingers.size > 1 } : null;
}

/** @param last Of this gesture: it goes by the connection that loses nothing. */
function sendGesture(last = false) {
  waiting = false;
  if (!gesture || !gesture.started || !fingers.size) return;
  const now = middle(), start = gesture.start, from = inImage(start), height = place.height / devicePixelRatio;
  const message = { type: 'gesture', n: gesture.n, sequence: ++sequence, kind: gesture.kind, x: from.x, y: from.y,
    dx: (now.x - start.x) / height, dy: (now.y - start.y) / height,
    scale: Math.min(1000, Math.max(.001, now.spread / Math.max(start.spread, 1))) };
  if (!last && channel && channel.readyState === 'open') channel.send(JSON.stringify(message));
  else if (!send(message)) return;
  sentAt.set(sequence, performance.now());
  if (sentAt.size > 300) sentAt.delete(sentAt.keys().next().value);
}

canvas.addEventListener('pointerdown', event => {
  if (!status.control || fingers.size > 1) return;
  canvas.setPointerCapture(event.pointerId);
  if (gesture) sendGesture(true);
  fingers.set(event.pointerId, { x: event.clientX, y: event.clientY });
  down = fingers.size === 1 ? { x: event.clientX, y: event.clientY, time: performance.now() } : null;
  beginGesture();
});
canvas.addEventListener('pointermove', event => {
  const finger = fingers.get(event.pointerId);
  if (!finger) return;
  finger.x = event.clientX;
  finger.y = event.clientY;
  if (!gesture.started) {
    if (Math.hypot(event.clientX - gesture.start.x, event.clientY - gesture.start.y) < SLACK) return;
    gesture.started = true;
    down = null;
    // Without the slack, so that the image does not jump when it starts to move.
    gesture.start = middle();
  }
  if (!waiting) { waiting = true; requestAnimationFrame(() => sendGesture()); }
});
const release = event => {
  if (!fingers.has(event.pointerId)) return;
  if (gesture) sendGesture(true);
  fingers.delete(event.pointerId);
  const tapped = down && event.type === 'pointerup' && performance.now() - down.time < 400;
  if (tapped) tap(down);
  down = null;
  beginGesture();
};
canvas.addEventListener('pointerup', release);
canvas.addEventListener('pointercancel', release);

function tap(point) {
  if (!shown) return;
  const now = performance.now();
  const twice = lastTap !== null && now - lastTap.time < 350 && Math.hypot(point.x - lastTap.x, point.y - lastTap.y) < 40;
  lastTap = twice ? null : { ...point, time: now };
  send({ type: 'tap', ...inImage(point), twice });
}

// ---------------------------------------------------------------- buttons and options

const order = id => () => send({ type: 'command', id });
$('#fit').onclick = order('fit');
$('#back').onclick = order('back');
$('#play').onclick = order('play');
$('#deselect').onclick = order('deselect');
$('#control').onclick = () => { send({ type: 'control' }); sendSize(); };

let tab = 'look';
const sheet = $('#sheet'), content = $('#content');
$('#open').onclick = () => showSheet(true);
$('#close').onclick = () => showSheet(false);
function showSheet(open) {
  sheet.hidden = !open;
  $('#bar').hidden = open;
  $('#open').setAttribute('aria-expanded', open);
  if (open) choose(tab);
  else $('#open').focus({ preventScroll: true });
}
for (const button of document.querySelectorAll('[data-tab]')) button.onclick = () => choose(button.dataset.tab);
function choose(name) {
  tab = name;
  for (const button of document.querySelectorAll('[data-tab]')) button.setAttribute('aria-selected', button.dataset.tab === name);
  content.scrollTop = 0;
  draw(name);
}

/** Builds the tab again, if it is one of these and it is open. */
function draw(...names) {
  if (sheet.hidden || !names.includes(tab)) return;
  const opened = !!content.querySelector('details[open]');
  controls.clear();
  content.replaceChildren(...tabs[tab]());
  const more = content.querySelector('details');
  if (more) more.open = opened;
  refreshOptions();
}

const inGroup = (...groups) => {
  const list = options.filter(option => groups.includes(option.group));
  const plain = list.filter(option => !option.advanced).map(optionRow), more = list.filter(option => option.advanced).map(optionRow);
  return more.length ? [...plain, make('details', {}, make('summary', { textContent: 'Avanzado' }), ...more)] : plain;
};
const grouped = number => String(number).replace(/\B(?=(\d{3})+(?!\d))/g, '.');
const median = list => list.length ? [...list].sort((a, b) => a - b)[list.length >> 1] : null;

const tabs = {
  scene: () => [
    make('dl', {}, make('dt', { textContent: 'Átomos' }), make('dd', { textContent: grouped(status.atoms ?? 0) }),
      make('dt', { textContent: 'Enlaces' }), make('dd', { textContent: grouped(status.bonds ?? 0) })),
    make('div', { className: 'row' },
      make('button', { textContent: 'Deshacer', disabled: !status.undo, onclick: order('undo') }),
      make('button', { textContent: 'Rehacer', disabled: !status.redo, onclick: order('redo') })),
    make('h2', { textContent: 'Abrir' }),
    ...scenes.map((name, scene) => {
      const button = make('button', { className: 'scene', textContent: name, onclick: () => send({ type: 'open', scene }) });
      button.setAttribute('aria-current', name === status.scene);
      return button;
    }),
    ...inGroup('Trayectoria').filter(() => status.trajectory),
  ],
  look: () => inGroup('Aspecto', 'Cámara'),
  version: () => [...options.filter(option => option.id === 'viewer.version').map(optionRow), ...inGroup('Versión')],
  data: () => {
    const ms = value => value === null ? '–' : `${Math.round(value)} ms`;
    const rows = [['Dibujo en el PC', `${numbers.fps} cuadros/s`], ['Imagen completa', `${status.width} × ${status.height}`],
      ['Última imagen recibida', numbers.size || '–'], ['Imágenes por segundo', numbers.shown], ['Datos', `${numbers.rate.toFixed(1)} Mb/s`],
      ['Del dedo a la imagen (mediana)', ms(median(numbers.delay))], ['Ida y vuelta de la red', ms(numbers.trip)],
      ...numbers.video ? [['En movimiento', 'video'], ['Límite del video', `${(numbers.kbps / 1000).toFixed(1)} Mb/s`],
        ['Esperar a la tarjeta y comprimir', `${numbers.wait} + ${numbers.encode} ms`], ['Guardar y descomprimir', `${ms(numbers.hold)} + ${ms(numbers.decode)}`]]
        : [['En movimiento', `imágenes, nivel ${numbers.level + 1} de 6`]]];
    return [make('dl', {}, ...rows.flatMap(([name, value]) => [make('dt', { textContent: name }), make('dd', { textContent: value })]))];
  },
};

let lastCount = performance.now();
setInterval(() => {
  const seconds = (performance.now() - lastCount) / 1000;
  lastCount = performance.now();
  numbers.shown = Math.round(numbers.images / seconds);
  numbers.rate = numbers.bytes * 8 / 1e6 / seconds;
  numbers.images = numbers.bytes = 0;
  $('#speed').textContent = numbers.trip === null ? '' : `red ${Math.round(numbers.trip)} ms`;
  draw('data');
}, 1000);

const controls = new Map();  // option -> function that shows a value
const pending = new Map();   // option -> value that the computer has not confirmed

const readable = (option, text) => {
  if (option.kind === 'bool') return text === 'true' ? 'Sí' : 'No';
  if (option.kind === 'choice') return option.labels[option.choices.indexOf(text)] ?? text;
  return option.kind === 'int' ? grouped(text) : String(Number(Number(text).toPrecision(4))).replace('.', ',');
};

/** Sends the last value of an option, and not more than four each second. */
const later = new Map();
function change(option, value, now) {
  pending.set(option.id, { value, time: performance.now() });
  const flush = () => {
    const wait = later.get(option.id);
    wait.timer = 0;
    if (wait.value === null) return;
    send({ type: 'set', id: option.id, value: wait.value });
    wait.value = null;
    wait.timer = setTimeout(flush, 250);
  };
  const wait = later.get(option.id) ?? { value: null, timer: 0 };
  later.set(option.id, wait);
  wait.value = value;
  if (now) clearTimeout(wait.timer);
  if (now || !wait.timer) flush();
}

function optionRow(option) {
  const id = 'o-' + option.id, value = make('span', { className: 'value' });
  const row = make('div', { className: 'option' }), head = make('div', { className: 'head' }, make('label', { textContent: option.label, htmlFor: id }));
  row.append(head);
  let input, show;
  // What may take long waits for its own button, as on the computer.
  let chosen = null;
  const apply = make('button', { className: 'apply', textContent: 'Aplicar', hidden: true, onclick() { change(option, chosen, true); chosen = null; apply.hidden = true; } });
  const give = (text, now) => {
    if (!option.slow) return change(option, text, now);
    chosen = text === values[option.id] ? null : text;
    apply.hidden = chosen === null;
  };
  if (option.kind === 'bool') {
    input = make('input', { type: 'checkbox', id, onchange: () => give(String(input.checked), true) });
    show = text => { input.checked = text === 'true'; };
    head.append(input);
  } else if (option.kind === 'choice') {
    input = make('select', { id, onchange: () => give(input.value, true) }, ...option.choices.map((choice, i) => make('option', { value: choice, textContent: option.labels[i] })));
    show = text => { input.value = text; };
    head.append(input);
  } else if (option.min !== undefined) {
    const whole = option.kind === 'int', log = option.log && option.min > 0;
    const steps = whole && option.max - option.min <= 1000 && !log ? option.max - option.min : 1000;
    const toValue = at => {
      const t = at / steps, raw = log ? option.min * (option.max / option.min) ** t : option.min + t * (option.max - option.min);
      return whole ? Math.round(raw) : Number(raw.toPrecision(5));
    };
    const toStep = number => steps * (log ? Math.log(number / option.min) / Math.log(option.max / option.min) : (number - option.min) / (option.max - option.min));
    input = make('input', { type: 'range', id, min: 0, max: steps, step: 1 });
    input.oninput = () => { const text = String(toValue(Number(input.value))); value.textContent = readable(option, text); give(text, false); };
    show = text => { input.value = toStep(Number(text)); value.textContent = readable(option, text); };
    head.append(value);
    row.append(input);
  } else {
    show = text => { value.textContent = readable(option, text); };
    head.append(value);
  }
  if (option.help) row.append(make('p', { textContent: option.help }));
  row.append(apply);
  controls.set(option.id, text => {
    row.classList.toggle('off', off.has(option.id));
    if (chosen === null) show(text);
  });
  return row;
}

function refreshOptions() {
  for (const [id, show] of controls) {
    if (values[id] === undefined) continue;
    const mine = pending.get(id);
    // While the finger drags, the older values that come back must not move the bar.
    if (mine && mine.value !== values[id] && performance.now() - mine.time < 1000) continue;
    pending.delete(id);
    show(values[id]);
  }
}

// ---------------------------------------------------------------- start

say('Conectando…');
sendSize();
connect();
