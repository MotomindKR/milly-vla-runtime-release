'use strict';

const $ = id => document.getElementById(id);
const owner = crypto.randomUUID();
const phases = {
  idle: '대기', loading: '모델 불러오는 중', warming: '첫 추론 준비 중', ready: '준비 완료',
  connecting: '장치 연결 중', hold: '자세 유지', approach: '시작 자세로 이동 중',
  running: '로봇 실행 중', shadow: '사전 테스트 실행 중', stopping: '정지 중', error: '오류로 정지',
  zeroing: 'Zero 자세로 이동 중', zero_hold: 'Zero 자세 유지 중',
};
const executing = new Set(['connecting', 'hold', 'approach', 'running', 'shadow', 'zeroing', 'zero_hold']);
let projects = [], status = null, socket;
let editing = false, draft = null, previewUntil = 0;
let pending = '', revision = 0, message = '', online = false;

async function api(path, body) {
  const response = await fetch('/api/' + path, {
    method: body ? 'POST' : 'GET',
    headers: body && {'Content-Type': 'application/json', 'X-Milly-Request': '1'},
    body: JSON.stringify(body),
    signal: AbortSignal.timeout(6000),
  });
  const result = await response.json();
  if (!response.ok) throw new Error(result.error || response.statusText);
  return result;
}

function selectProject(step) {
  const project = projects.find(p => p.id === $('project').value);
  const steps = project?.checkpoints.map(c => c.step) ?? [];
  $('checkpoint').replaceChildren(...steps.map(s => new Option(s + ' step', s)));
  $('checkpoint').value = steps.includes(step) ? step : steps.at(-1) || '';
  $('project').title = project?.id || '';
  $('empty').hidden = !!project;
  $('empty-steps').hidden = !project || steps.length > 0;
  $('task').textContent = project?.task || '';
  $('shadow').checked = true;
  render();
}

function showProjects(items) {
  const previous = $('project').value;
  projects = items;
  $('project').replaceChildren(...items.map(p => new Option(p.id, p.id)));
  const retained = items.some(p => p.id === previous);
  if (retained) $('project').value = previous;
  selectProject(retained ? $('checkpoint').value : undefined);
}

function showDevices({devices, hints}) {
  const paths = Object.keys(devices);
  const [base, gripper] = hints;
  for (const id of ['base', 'gripper']) {
    $(id).replaceChildren(...paths.map(p => new Option(devices[p] + ' · ' + p, p)));
    $(id).add(new Option('사용 안 함', ''));
  }
  $('base').value = base === '' || paths.includes(base) ? base : paths.find(p => p !== gripper) || '';
  const others = paths.filter(p => p !== $('base').value);
  $('gripper').value = gripper === '' || others.includes(gripper) ? gripper : others[0] || '';
}

function selectedViews(paths) {
  return ['top', 'wrist'].filter((_, i) => !paths || paths[i]);
}

function cameraDraft(preview) {
  draft = preview;
  for (const [role, field] of [['top', 'base'], ['wrist', 'gripper']]) {
    const jpeg = draft?.images[$(field).value];
    $(role).hidden = !jpeg;
    if (jpeg) $(role).src = 'data:image/jpeg;base64,' + jpeg;
    else $(role).removeAttribute('src');
  }
  render();
}

function setup(locked) {
  const assigned = status.assigned_cameras;
  const base = $('base').value, gripper = $('gripper').value;
  const valid = base !== gripper;
  const views = selectedViews(editing ? [base, gripper] : assigned);
  $('top-frame').hidden = !views.includes('top');
  $('wrist-frame').hidden = !views.includes('wrist');
  $('editor').hidden = $('camera-actions').hidden = !editing;
  $('camera-refresh').hidden = !status.select_cameras;
  $('camera-refresh').textContent = editing ? '장치 새로고침' : '카메라 변경';
  $('camera-refresh').disabled = $('base').disabled = $('gripper').disabled = locked;
  for (const [field, other] of [['base', gripper], ['gripper', base]]) {
    for (const option of $(field).options) option.disabled = !!other && option.value === other;
  }
  $('swap').disabled = $('preview').disabled = locked || !valid;
  $('apply').disabled = locked || !draft || !valid;
  let hint = status.demo ? '합성 카메라와 모델로 실행합니다.' : '카메라를 선택하면 영상이 표시됩니다.';
  if (assigned) hint = [assigned[0] && 'BASE ' + assigned[0], assigned[1] && 'GRIPPER ' + assigned[1]].filter(Boolean).join(' · ');
  if (editing) {
    if (pending === 'devices') hint = 'USB 카메라를 찾고 있습니다.';
    else if (pending === 'preview_cameras') hint = '미리보기를 불러오고 있습니다.';
    else if ($('base').options.length <= 1) hint = 'USB 카메라를 연결하고 장치 새로고침을 누르세요.';
    else if (!base && !gripper) hint = 'BASE나 GRIPPER에 카메라를 한 대 이상 선택하세요.';
    else if (!valid) hint = '두 역할에는 서로 다른 카메라를 선택하세요.';
    else if (!draft) hint = '미리보기를 눌러 카메라 위치를 확인하세요.';
    else hint = '사진의 위치와 방향이 맞으면 이대로 사용을 누르세요.';
  }
  $('camera-message').textContent = hint;
}

function liveViews() {
  if (!status || editing || !online || socket?.readyState !== WebSocket.OPEN ||
      status.catalog_only || status.state === 'error' || (!status.demo && !status.assigned_cameras)) return [];
  return selectedViews(status.assigned_cameras);
}

function render() {
  $('error').textContent = message || status?.error || '';
  $('error').hidden = !$('error').textContent;
  if (!status) return;
  const connected = online && socket?.readyState === WebSocket.OPEN;
  const locked = !!pending || !connected || status.busy || status.gpu_busy;
  const matches = status.selection === $('project').value + ' / ' + $('checkpoint').value;
  const ready = matches && status.prepared && status.can_start;
  const motion = status.allow_motion && !status.demo && !status.catalog_only;
  const canRun = motion || status.demo;
  const held = status.state === 'zero_hold';
  const controlling = canRun && connected && !pending && !editing && matches &&
    status.busy && status.owner === owner && status.shadow === false;
  const phase = status.demo && status.state === 'running' ? '모의 추론 중' : phases[status.state];
  $('state').textContent = !connected ? '재연결 중' : phase || status.state;
  $('state').className = status.state;
  const engine = status.engine === 'flashrt' ? 'FlashRT ' + status.precision.toUpperCase() : status.engine;
  $('mode').textContent = status.catalog_only ? '프로젝트 보기 전용' : status.demo ?
    '데모 · 합성 영상과 모의 동작' :
    engine + (motion ? ' · 실제 실행 허용' : ' · 사전 테스트 전용');
  $('cameras').hidden = status.catalog_only;
  if (!editing && !liveViews().length) $('top').hidden = $('wrist').hidden = true;
  setup(locked);
  const blocked = locked || editing || status.catalog_only || !($('checkpoint').value) ||
    (status.select_cameras && !status.assigned_cameras);
  $('refresh').disabled = locked;
  $('project').disabled = locked || !projects.length;
  $('checkpoint').disabled = locked || !$('checkpoint').value;
  $('prepare').disabled = blocked;
  $('shadow').disabled = !canRun || blocked || !ready;
  if (!canRun || !connected || !matches) $('shadow').checked = true;
  const shadow = $('shadow').checked;
  $('start').disabled = !ready || (held ? !controlling : blocked);
  $('start').classList.toggle('motion', motion && !shadow);
  $('start').textContent = held ? '추론 다시 시작' : shadow ? '사전 테스트 시작' :
    status.demo ? '모의 추론 시작' : '실제 로봇 시작';
  $('zero').hidden = !canRun;
  $('zero').disabled = !controlling || !status.can_zero || !['hold', 'approach', 'running'].includes(status.state);
  let note = shadow ? '로봇은 움직이지 않습니다.' : '시작하면 로봇이 움직입니다. 작업 공간에서 손과 장애물을 치우세요.';
  if (status.catalog_only) note = '보기 전용 모드에서는 모델을 준비할 수 없습니다.';
  else if (!connected) note = '서버에 다시 연결한 뒤 상태를 확인하세요.';
  else if (status.state === 'error') note = '오류 내용을 확인하세요.';
  else if (status.busy && status.owner !== owner) note = '다른 탭에서 사용 중입니다. 여기서도 정지할 수 있습니다.';
  else if (status.state === 'zeroing') note = '추론을 멈추고 팔을 Zero 자세로 옮기며 그리퍼를 완전히 엽니다.';
  else if (held) note = status.demo ? '모의 동작을 멈췄습니다. 추론을 다시 시작하거나 Esc로 종료하세요.' :
    '구동을 유지하고 있습니다. 추론을 다시 시작하거나 정지 또는 Esc로 구동을 종료하세요.';
  else if (status.state === 'stopping' || pending === 'stop') note = '정지가 끝날 때까지 기다리세요.';
  else if (status.state === 'shadow') note += ' 영상과 추론 응답을 확인한 뒤 정지하세요.';
  else if (status.demo) note = shadow ? '로봇은 움직이지 않습니다. 사전 테스트 체크를 해제하면 모의 추론과 Zero 이동을 연습할 수 있습니다.' :
    '실제 장비를 제어하지 않고 모의 추론과 Zero 이동을 연습합니다.';
  else if (executing.has(status.state) && status.shadow === false) note = '로봇의 동작 범위 밖에서 지켜보세요. Zero 이동 시 그리퍼가 완전히 열립니다.';
  else if (shadow && motion && ready) note += ' 실제로 구동하려면 사전 테스트 체크를 해제하세요.';
  $('note').textContent = note;
  $('note').classList.toggle('warning', motion && !shadow);
  $('elapsed').textContent = (status.elapsed_s ?? 0) + ' s';
  $('latency').textContent = status.inference_ms == null ? '—' : status.inference_ms + ' ms';
  $('steps').textContent = (status.steps || 0).toLocaleString();
  for (const [i, row] of Array.from($('joints').rows).entries()) {
    row.cells[1].textContent = status.measured?.[i]?.toFixed(3) ?? '—';
    row.cells[2].textContent = status.target?.[i]?.toFixed(3) ?? '—';
  }
}

function accept(next) {
  const changed = !status || JSON.stringify(status.assigned_cameras) !== JSON.stringify(next.assigned_cameras);
  const stopped = executing.has(status?.state) && !executing.has(next.state);
  status = next;
  online = true;
  if (changed) {
    editing = next.select_cameras && !next.assigned_cameras;
    $('shadow').checked = true;
    if (pending !== 'assign_cameras') cameraDraft(null);
  }
  if (executing.has(next.state)) $('shadow').checked = next.shadow !== false;
  if (stopped) $('shadow').checked = true;
  if (changed && editing) request('devices');
  render();
}

async function request(action) {
  if (pending && action !== 'stop') return;
  const current = ++revision;
  pending = action;
  message = '';
  const base = $('base').value, gripper = $('gripper').value;
  const project = $('project').value, checkpoint = $('checkpoint').value;
  if (action === 'devices') editing = true;
  if (['devices', 'preview_cameras'].includes(action)) cameraDraft(null);
  if (['devices', 'prepare', 'stop'].includes(action)) $('shadow').checked = true;
  render();
  try {
    if (action === 'devices' || action === 'projects') {
      const result = await api(action === 'devices' ? 'cameras' : 'projects');
      if (current === revision) (action === 'devices' ? showDevices : showProjects)(result);
      return;
    }
    const body = {owner, action};
    if (action === 'preview_cameras' || action === 'assign_cameras') Object.assign(body, {base, gripper, token: draft?.token});
    if (['prepare', 'start', 'zero', 'resume'].includes(action)) Object.assign(body, {project, checkpoint});
    if (action === 'start') body.shadow = $('shadow').checked;
    const result = await api('command', body);
    if (current !== revision) return;
    if (action === 'preview_cameras') {
      cameraDraft(result);
      await Promise.all(selectedViews([base, gripper]).map(name => $(name).decode()));
    } else {
      if (action === 'assign_cameras') {
        editing = false;
        draft = null;
        previewUntil = performance.now() + 1200;
      }
      accept(result);
    }
  } catch (e) {
    if (current === revision) {
      message = e.message;
      if (editing) cameraDraft(null);
    }
  } finally {
    if (current === revision) {
      pending = '';
      render();
    }
  }
}

async function poll() {
  const current = revision;
  try {
    if (!pending) {
      const result = await api('status');
      if (current === revision && !pending) accept(result);
    }
  } catch {
    online = false;
    $('state').textContent = '서버 재연결 중';
    render();
  } finally {
    setTimeout(poll, 400);
  }
}

function heartbeat() {
  socket = new WebSocket('ws://' + location.host + '/api/heartbeat?owner=' + owner);
  socket.onopen = render;
  socket.onmessage = event => socket.send(JSON.stringify({sequence: JSON.parse(event.data).sequence}));
  socket.onclose = () => { render(); setTimeout(heartbeat, 1000); };
}

async function stream(name) {
  const current = revision;
  const devices = JSON.stringify(status?.assigned_cameras);
  const active = () => current === revision && devices === JSON.stringify(status?.assigned_cameras) &&
    liveViews().includes(name);
  try {
    if (!active()) return;
    const response = await fetch('/api/preview/' + name, {signal: AbortSignal.timeout(1200)});
    if (!response.ok) throw new Error();
    const image = await response.blob();
    if (!active()) return;
    const url = URL.createObjectURL(image);
    try {
      $(name).src = url;
      await $(name).decode();
      if (active()) $(name).hidden = false;
    } finally {
      URL.revokeObjectURL(url);
    }
  } catch {
    if (active() && performance.now() >= previewUntil) $(name).hidden = true;
  } finally {
    setTimeout(() => stream(name), 300);
  }
}

for (let i = 0; i < 7; i++) {
  const row = $('joints').insertRow();
  row.insertCell().textContent = i === 6 ? '그리퍼' : '관절 ' + (i + 1);
  row.insertCell();
  row.insertCell();
}
$('project').onchange = () => selectProject();
$('checkpoint').onchange = () => { $('shadow').checked = true; render(); };
$('shadow').onchange = render;
$('start').onclick = () => request(status.state === 'zero_hold' ? 'resume' : 'start');
$('base').onchange = $('gripper').onchange = () => cameraDraft(null);
$('swap').onclick = () => {
  [$('base').value, $('gripper').value] = [$('gripper').value, $('base').value];
  cameraDraft(draft);
};
for (const [id, action] of Object.entries({
  'camera-refresh': 'devices', preview: 'preview_cameras', apply: 'assign_cameras',
  refresh: 'projects', prepare: 'prepare', zero: 'zero', stop: 'stop',
})) $(id).onclick = () => request(action);
document.addEventListener('keydown', e => {
  if (e.key === 'Escape' && !e.repeat) request('stop');
});
heartbeat();
request('projects').then(poll);
stream('top');
stream('wrist');
