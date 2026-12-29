(() => {
  'use strict';
  const $ = id => document.getElementById(id);
  RebotUI.init();
  const {text: put, t, option: choice} = RebotUI;
  const CAMERA_NAMES = Object.freeze({gemini2:'Orbbec Gemini 2', gemini305:'Orbbec Gemini 305', gemini336:'Orbbec Gemini 336', d435i:'RealSense D435i', webcam:'电脑摄像头'});
  $('joints').innerHTML = Array.from({length: 6}, (_, i) => `<div class="joint"><span>J0${i+1}</span><div class="bar"><i id="bar${i}"></i></div><b id="joint${i}">—</b></div>`).join('');
  const viewer = createArmView();
  function jointReading(i, degrees) {
    const text = degrees === null ? '—' : degrees.toFixed(1) + '°';
    const label = $('joint' + i);
    if (label.textContent === text) return;
    label.textContent = text;
    const bar = $('bar' + i);
    const end = Math.max(-50, Math.min(50, (degrees || 0) / 3.6));
    bar.style.left = (50 + Math.min(end, 0)) + '%';
    bar.style.width = Math.abs(end) + '%';
  }
  let mode = 'monitor';
  let pausePending = false, pauseGeneration = 0, spaceCaptured = false;
  let controllerState = {running:false, ready:false, stopping:false}, robotActionPending = false, currentFollowing = false, telemetryOnline = false;
  let controllerConnected = false, speedPresets = null, servoFault = false;
  let homeProfiles = [], defaultHome = null, homesLoaded = false, homeSavePending = false, latestActualJoints = null, latestActualAt = 0;
  let gravityState = '', gravityHomeReady = false;
  let zeroCalibration = null, previewZero = false;
  let initialHomeSelection = null;
  try { initialHomeSelection = localStorage.getItem('rebot_hand_home_profile') || ''; } catch (_) {}
  let selectedCamera = null, camerasScanned = false;
  function displayCamera() {
    const model = mode === 'camera' ? 'webcam' : selectedCamera;
    const lens = camerasScanned ? RebotUI.wristModel(model, controllerState, telemetryOnline) : null;
    put($('previewTitle'), CAMERA_NAMES[model] || '未选相机');
    put($('modelHeading'), !model && lens ? '模型预览 · D435i' : '模型预览');
    viewer.wrist(lens);
  }
  let simulationJoints = WebcamControl.middle.slice(), simulationTarget = simulationJoints.slice();
  const motionSmoother = new WebcamControl.MotionSmoother(simulationJoints);
  let grip = .035, gripTarget = .035, renderAt = performance.now();
  let monitorTarget = null, monitorJoints = null;
  // Display only. Never populate HOME, encoder readings or a device command.
  const examplePose = [-22, 62, 32, 4, -6, 3].map(degrees => degrees * Math.PI / 180);
  let monitorGrip = null, monitorGripTarget = null;
  // Match the simulation's input range. Preview never touches the device mapper.
  const previewOpening = $('gripPreviewValue');
  previewOpening.addEventListener('input', () => {
    $('gripPreviewLabel').textContent = previewOpening.value + '%';
  });
  function render(now){
    requestAnimationFrame(render);
    const dt = Math.min(.1, Math.max(0, (now - renderAt) / 1000)); renderAt = now;
    if (mode === 'camera') {
      simulationJoints = motionSmoother.update(simulationTarget, dt);
      simulationJoints.forEach((v, i) => jointReading(i, v * 180 / Math.PI));
      grip += Math.max(-.08 * dt, Math.min(.08 * dt, gripTarget - grip));
      viewer.sync(simulationJoints, grip);
    } else {
      if (monitorTarget && monitorJoints) {
        const alpha = 1 - Math.exp(-dt / .035);
        monitorJoints = monitorJoints.map((value, i) => value + (monitorTarget[i] - value) * alpha);
      }
      if (monitorGripTarget !== null) {
        if (monitorGrip === null) monitorGrip = monitorGripTarget;
        monitorGrip += Math.max(-.08 * dt, Math.min(.08 * dt, monitorGripTarget - monitorGrip));
      }
      const opening = $('gripPreview').hidden ? (monitorGripTarget === null ? null : monitorGrip)
        : previewOpening.valueAsNumber * .0715 / 100;
      viewer.sync(monitorTarget ? monitorJoints : null, opening);
    }
  }
  requestAnimationFrame(render);

  const video = $('cameraVideo'), controls = $('cameraControls');
  const cameraPane = $('liveCameraFrame').parentElement;
  const stage = document.querySelector('.stage');
  const panel = document.querySelector('.panel');
  const panelToggle = $('panelToggle');
  const compactLayout = matchMedia('(max-width:800px), (max-height:560px)');
  function showPanel(visible) {
    panel.hidden = !visible;
    panelToggle.setAttribute('aria-expanded', String(visible));
    put(panelToggle, visible ? '隐藏面板' : '显示面板');
  }
  panelToggle.addEventListener('click', () => showPanel(panel.hidden));
  compactLayout.addEventListener('change', updateRobotButtons);
  const expandCamera = $('expandCamera');
  function focusCamera(expanded) {
    if (stage.hidden === expanded) return;
    const focused = document.activeElement === expandCamera;
    stage.hidden = expanded;
    if (expanded) stage.before(cameraPane);
    else panel.prepend(cameraPane);
    expandCamera.setAttribute('aria-pressed', String(expanded));
    put(expandCamera, expanded ? '返回模型' : '放大画面');
    if (video.srcObject && mode === 'camera') video.play().catch(() => {});
    if (focused) expandCamera.focus({preventScroll:true});
    if (expanded) cameraPane.scrollIntoView({block:'nearest'});
  }
  expandCamera.addEventListener('click', () => focusCamera(!stage.hidden));
  let stream = null, worker = null, epoch = 0, enabled = false, busy = false, starting = false;
  let frameId = 0, lastSent = 0, lastSeen = 0, anchor = null, anchorType = null;
  let fpsWindow = performance.now(), fpsFrames = 0, lastPreviewFrame = null, captureRate = null, videoFrameCallback = null;
  function resetFps() { fpsWindow = performance.now(); fpsFrames = 0; lastPreviewFrame = null; captureRate = null; put($('previewFps'), '采集 — · 预览 — FPS'); }
  function countPreviewFrame(id, rate) {
    if (Number.isFinite(rate)) captureRate = rate;
    if (id != null && id === lastPreviewFrame) return;
    lastPreviewFrame = id;
    fpsFrames++;
    const now = performance.now(), seconds = (now - fpsWindow) / 1000;
    if (seconds >= 1) {
      const preview = (fpsFrames / seconds).toFixed(1);
      if (mode === 'camera') put($('previewFps'), '预览 {0} FPS', preview);
      else put($('previewFps'), '采集 {0} · 预览 {1} FPS', captureRate === null ? '—' : captureRate.toFixed(1), preview);
      fpsWindow = now; fpsFrames = 0;
    }
  }
  function countVideoFrame(_now, metadata) {
    if (mode !== 'camera' || !stream) return;
    countPreviewFrame(metadata.presentedFrames, null);
    videoFrameCallback = video.requestVideoFrameCallback(countVideoFrame);
  }

  let pinch = new RebotHandPolicy.PinchGripper();
  const inputFilter = new WebcamControl.InputFilter();
  function message(value, error = false) { put($('cameraMessage'), value); $('cameraMessage').classList.toggle('error', error); }
  function stopCamera(reason = '摄像头已关闭。') {
    if (videoFrameCallback !== null && video.cancelVideoFrameCallback) video.cancelVideoFrameCallback(videoFrameCallback); videoFrameCallback = null; resetFps();
    epoch++; enabled = false; busy = false; starting = false; anchor = null; anchorType = null; inputFilter.reset();
    cancelAnimationFrame(frameId); frameId = 0;
    if (worker) { worker.terminate(); worker = null; }
    if (stream) { stream.getTracks().forEach(track => track.stop()); stream = null; }
    video.srcObject = null; video.parentElement.classList.remove('active'); if (mode === 'camera') { put($('previewHint'), '摄像头未开启'); put($('previewStatus'), '未开启'); }
    $('cameraToggle').disabled = false; put($('cameraToggle'), '开启摄像头');
    $('cameraDevice').disabled = false; $('recenter').disabled = true; pinch.reset();
    if (mode === 'camera') { put($('connection'), '模拟已暂停'); $('dot').classList.remove('online'); put($('palm'), '—'); put($('hold'), '已保持'); }
    message(reason);
  }
  function chooseMode(next) {
    if (next === mode) return;
    if (next === 'camera' && controllerState.preview_running) { cameraPreviewAction('stop').then(ok => { if (ok) chooseMode(next); }); return; }
    if (next === 'camera' && controllerState.running) { robotMessage('请先退出真机程序，再切换网页模拟。', true); return; }
    focusCamera(false);
    if (next === 'monitor') stopCamera();
    mode = next;
    monitorTarget = null; monitorJoints = null; monitorGrip = null; monitorGripTarget = null;
    resetRealPreview();
    video.hidden = mode !== 'camera';
    $('realCameraImage').hidden = true;
    put($('previewHint'), mode === 'camera' ? '摄像头未开启' : '等待真机启动');
    put($('previewStatus'), mode === 'camera' ? '未开启' : '等待真机启动');
    $('modeMonitor').setAttribute('aria-pressed', String(mode === 'monitor'));
    $('modeCamera').setAttribute('aria-pressed', String(mode === 'camera'));
    controls.hidden = mode !== 'camera';
    $('robotControls').hidden = mode !== 'monitor';
    const nextSection = mode === 'camera' ? controls.querySelector('.camera-actions') : $('homeSettings');
    nextSection.before($('modelSettings'));
    updateRobotButtons();
    if (mode === 'camera') {
      simulationTarget = WebcamControl.middle.slice(); simulationJoints = simulationTarget.slice(); motionSmoother.reset(simulationJoints);
      put($('source'), '电脑摄像头 · 网页模拟'); put($('connection'), '模拟已暂停'); $('dot').classList.remove('online');
      put($('follow'), '等待摄像头'); put($('palm'), '—'); put($('hold'), '已保持'); put($('gripperStatus'), '模拟模式');
    } else update();
  }
  $('modeMonitor').addEventListener('click', () => chooseMode('monitor'));
  $('modeCamera').addEventListener('click', () => chooseMode('camera'));
  $('trySimulation').addEventListener('click', () => {
    chooseMode('camera');
    if (mode === 'camera') $('cameraToggle').focus();
  });
  $('recenter').addEventListener('click', () => { anchor = null; anchorType = null; inputFilter.reset(); message('请保持手掌在画面中，正在重新定位。'); });
  async function updateDevices() {
    if (!navigator.mediaDevices?.enumerateDevices) return;
    const devices = await navigator.mediaDevices.enumerateDevices();
    const selected = $('cameraDevice').value;
    $('cameraDevice').replaceChildren(choice('默认摄像头', ''));
    devices.filter(d => d.kind === 'videoinput').forEach((d, i) => {
      $('cameraDevice').add(d.label ? new Option(d.label, d.deviceId) : choice('摄像头 {0}', d.deviceId, i + 1));
    });
    if ([...$('cameraDevice').options].some(option => option.value === selected)) $('cameraDevice').value = selected;
  }
  async function startCamera() {
    if (!navigator.mediaDevices?.getUserMedia) { message('浏览器无法访问摄像头，请使用支持摄像头的浏览器并通过 localhost 打开。', true); return; }
    const token = ++epoch;
    starting = true; $('cameraToggle').disabled = false; put($('cameraToggle'), '取消启动'); $('cameraDevice').disabled = true; message('正在请求摄像头权限…');
    try {
      const deviceId = $('cameraDevice').value;
      const captured = await navigator.mediaDevices.getUserMedia({video: deviceId ? {deviceId: {exact: deviceId}} : {facingMode:'user'}, audio:false});
      if (token !== epoch || mode !== 'camera') { captured.getTracks().forEach(t => t.stop()); return; }
      stream = captured; video.srcObject = stream; await video.play();
      if (token !== epoch || mode !== 'camera') return;
      video.parentElement.classList.add('active'); put($('previewStatus'), '实时画面');
      if (video.requestVideoFrameCallback) videoFrameCallback = video.requestVideoFrameCallback(countVideoFrame);
      stream.getVideoTracks()[0]?.addEventListener('ended', () => { if (token === epoch) stopCamera('摄像头连接已结束。'); });
      await updateDevices().catch(() => {});
      if (token !== epoch || mode !== 'camera') return;
      worker = new Worker('hand-follow-worker.js', {type:'module'});
      worker.onmessage = event => {
        if (token !== epoch || mode !== 'camera') return;
        const data = event.data;
        if (data.type === 'ready') {
          enabled = true; starting = false; busy = false; $('cameraToggle').disabled = false; put($('cameraToggle'), '关闭摄像头');
          $('recenter').disabled = false; $('cameraDevice').disabled = false; put($('connection'), '摄像头模拟'); $('dot').classList.add('online');
          put($('follow'), '等待手掌'); message('摄像头已开启，展示手掌开始模拟。'); frameId = requestAnimationFrame(captureFrame);
        } else if (data.type === 'error') stopCamera('手势识别失败：' + (data.message || '请检查模型资源。'));
        else if (data.type === 'result') {
          busy = false;
          const now = performance.now();
          if (now - data.timestamp > 400) return;
          const sample = RebotHandPolicy.measureHand(data.landmarks, video.videoWidth / video.videoHeight || 4 / 3);
          if (!sample) { anchor = null; anchorType = null; inputFilter.reset(); put($('palm'), '未检测'); put($('follow'), '手掌丢失，保持'); put($('hold'), '已保持'); return; }
          lastSeen = now;
          if (anchor && anchorType !== sample.anchor) { anchor = null; inputFilter.reset(); }
          const point = inputFilter.hand(sample, data.timestamp);
          if (!anchor) {
            anchor = point; anchorType = sample.anchor;
            // Reanchor around current pose to avoid a jump after hand loss.
            controlBase = simulationTarget.slice();
          }
          const goal = WebcamControl.target(point, anchor);
          if (goal) simulationTarget = WebcamControl.boundedFromAnchor(goal, controlBase);
          const nextGrip = pinch.observe(sample.pinchWidthRatio);
          if (nextGrip !== null) gripTarget = inputFilter.gripper(nextGrip, data.timestamp);
          put($('palm'), '已检测'); put($('follow'), '网页模型跟随中'); put($('hold'), '跟随中');
          message('移动手掌控制模型，捏合控制夹爪。');
        }
      };
      worker.onerror = () => { if (token === epoch) stopCamera('手势识别加载失败，请检查数字孪生资源路径。'); };
      worker.postMessage({type:'init', wasmUrl:new URL('/assets/mediapipe/wasm', location.href).href, modelUrl:new URL('/assets/hand_landmarker.task', location.href).href});
      message('正在加载手势识别模型…');
    } catch (error) {
      if (token === epoch) { stopCamera(); message(error.name === 'NotAllowedError' ? '摄像头权限被拒绝，请在浏览器中允许访问。' : '无法启动摄像头：' + error.message, true); }
    }
  }
  let controlBase = simulationTarget.slice();
  async function captureFrame(now) {
    if (!enabled || mode !== 'camera') return;
    frameId = requestAnimationFrame(captureFrame);
    if (lastSeen && now - lastSeen > 400) { anchor = null; anchorType = null; inputFilter.reset(); put($('follow'), '等待画面，保持'); put($('hold'), '已保持'); }
    if (busy || now - lastSent < 45 || video.readyState < 2) return;
    busy = true; lastSent = now; const token = epoch;
    try {
      const bitmap = await createImageBitmap(video);
      if (token !== epoch || !worker || !enabled) { bitmap.close(); return; }
      worker.postMessage({type:'frame', bitmap, timestamp:now}, [bitmap]);
    } catch (error) { busy = false; if (token === epoch) stopCamera('无法读取摄像头画面：' + error.message); }
  }
  $('cameraDevice').addEventListener('change', () => { if (stream) { stopCamera('正在切换摄像头…'); startCamera(); } });
  $('cameraToggle').addEventListener('click', () => { if (stream || starting) stopCamera(); else startCamera(); });
  document.addEventListener('visibilitychange', () => { if (document.hidden && mode === 'camera' && (stream || starting)) stopCamera('页面已切到后台，摄像头已关闭。'); });
  window.addEventListener('pagehide', () => stopCamera());

  const homeJointInputs = Array.from({length:6}, (_, i) => $('homeJ' + (i + 1)));
  // Keep the original precision when copying a pose or editing just one joint.
  let inputDegrees = [];
  function fillHomeInputs(degrees) {
    inputDegrees = degrees.slice();
    homeJointInputs.forEach((input, i) => { input.value = degrees[i]?.toFixed(2) ?? ''; });
  }
  homeJointInputs.forEach((input, i) => input.addEventListener('input', () => {
    inputDegrees[i] = undefined;
  }));
  function setHomeMessage(message, error=false) {
    const output = $('homeMessage');
    $('homeEditor').open = true;
    if ($('manualHome').open && !controllerState.running) $('manualHome').after(output);
    else $('homeEditor').append(output);
    put(output, message);
    output.style.color = error ? 'var(--warn)' : '';
  }
  function selectedHome() {
    const id = $('homeProfile').value;
    return id ? homeProfiles.find(item => item.id === id) : defaultHome;
  }
  function settingsPage(home) {
    $('homeSettings').hidden = !home;
    $('deviceSettings').hidden = home;
    if (home && homesLoaded && !homeProfiles.length && !defaultHome) $('homeEditor').open = true;
    document.querySelector('.settings-scroll').scrollTop = 0;
    updateRobotButtons();
  }
  function editHome() {
    settingsPage(true);
    $('deviceTab').focus();
  }
  $('homeShortcut').onclick = $('setupHome').onclick = editHome;
  $('deviceTab').onclick = () => {
    settingsPage(false);
    $('homeShortcut').focus();
  };
  function homeError() {
    if (!homesLoaded || !zeroCalibration) return '正在读取 HOME 和关节限位';
    if (zeroCalibration.error) return zeroCalibration.error;
    const profile = selectedHome();
    if (!profile && !homeProfiles.length) return '请先保存一个 HOME，再初始化真机。';
    return profile ? profile.error || '' : '请选择 HOME 或新建起始位置';
  }
  function sampleAvailable() {
    return homesLoaded && zeroCalibration && !zeroCalibration.error && !homeProfiles.length && !defaultHome;
  }
  function selectPreview(zero) {
    previewZero = zero;
    $('previewHome').setAttribute('aria-pressed', String(!zero && (sampleAvailable() || !homeError())));
    $('previewZero').setAttribute('aria-pressed', String(zero));
    $('robotSafetyConfirm').checked = false;
    updateRobotButtons();
    if (!controllerState.running && mode === 'monitor') showHomePreview();
  }
  function showSelection(message = '') {
    const profile = selectedHome();
    if (profile?.id) {
      put($('homeTarget'), '{0}', profile.name);
      put($('startDestination'), '初始化会使能机械臂并移至「{0}」。', profile.name);
    } else {
      put($('homeTarget'), profile?.name || (homeProfiles.length ? '选择 HOME' : '设置 HOME'));
      put($('startDestination'), '初始化会使能机械臂并移至所选 HOME。');
    }
    put($('previewHome'), sampleAvailable() ? '预览示例' : '预览 HOME');
    const error = zeroCalibration?.error ? '' : homeError();
    put($('homeMessage'), '');
    $('homeSelectionMessage').classList.toggle('error', !!message || !!profile?.error);
    put($('homeSelectionMessage'), message || (homeProfiles.length || defaultHome ? error : ''));
    // The saved destination stays visible even while previewing motor zero.
    const angles = homeError() ? [] : profile.degrees;
    $('homeAngles').hidden = !angles.length;
    $('homeAngles').replaceChildren(...angles.map((angle, i) => {
      const cell = document.createElement('div');
      const joint = document.createElement('dt'), value = document.createElement('dd');
      joint.textContent = 'J' + (i + 1);
      value.textContent = angle.toFixed(2) + '°';
      cell.append(joint, value);
      return cell;
    }));
    fillHomeInputs(angles);
    $('homeName').value = profile?.id && angles.length ? profile.name : '';
    selectPreview(false);
  }
  async function loadHomes(selected=null) {
    try {
      const response = await fetch('/api/home', {cache:'no-store'}), data = await response.json();
      if (!response.ok) throw Error(data.error || 'HOME 列表读取失败');
      const prior = selected === null ? (initialHomeSelection ?? $('homeProfile').value) : selected;
      initialHomeSelection = null;
      if (!Array.isArray(data.profiles) || !data.zero) throw Error('HOME 或零点信息无效');
      homeProfiles = data.profiles;
      defaultHome = data.default;
      zeroCalibration = data.zero;
      homesLoaded = true;
      const limits = zeroCalibration.j6_limits_deg;
      const origin = zeroCalibration.zero_changed_at ? '自定义零点' :
        zeroCalibration.model_joints?.some(v => v !== 0) ? '固定零点 · 已应用模型修正' : '固定零点 · 六轴无偏移';
      put($('zeroCalibration'), zeroCalibration.error || origin);
      if (zeroCalibration.error) put($('j6Range'), '');
      else {
        const range = zeroCalibration.j6_limit_source === 'measured'
          ? 'J6 模型与实测软限位 {0}° 至 {1}°' : 'J6 模型软限位 {0}° 至 {1}°';
        put($('j6Range'), range, ...limits.map(v => v.toFixed(1)));
      }
      $('zeroCalibration').classList.toggle('error', !!zeroCalibration.error);
      const label = item => item.name + (item.error ? '（待核实）' : '');
      const empty = !defaultHome && !homeProfiles.length;
      const prompt = empty ? '请先设置 HOME' : '请选择 HOME';
      $('homeProfile').replaceChildren(choice(defaultHome ? label(defaultHome) : prompt, ''));
      for (const item of homeProfiles) {
        $('homeProfile').add(choice(item.error ? '{0}（待核实）' : '{0}', item.id, item.name));
      }
      const onlyHome = !prior && !defaultHome && homeProfiles.length === 1 && !homeProfiles[0].error
        ? homeProfiles[0].id : '';
      $('homeProfile').value = homeProfiles.some(item => item.id === prior) ? prior : onlyHome;
      const missing = prior && !$('homeProfile').value;
      if (missing) { try { localStorage.removeItem('rebot_hand_home_profile'); } catch (_) {} }
      $('homePicker').hidden = empty;
      $('jointLimits').open = !!zeroCalibration.error;
      if (empty && !$('homeSettings').hidden) $('homeEditor').open = true;
      showSelection(missing && !empty ? '之前选择的 HOME 已不存在，请重新选择。' : '');
      return !missing;
    } catch (error) {
      homesLoaded = false;
      zeroCalibration = null;
      $('homeAngles').hidden = true;
      put($('homeTarget'), '读取失败');
      put($('zeroCalibration'), '');
      put($('j6Range'), '');
      $('homeSelectionMessage').classList.add('error');
      put($('homeSelectionMessage'), error.message);
      updateRobotButtons();
      return false;
    }
  }
  $('homeProfile').addEventListener('change', () => {
    try { localStorage.setItem('rebot_hand_home_profile', $('homeProfile').value); } catch (_) {}
    showSelection();
  });
  $('previewHome').addEventListener('click', () => selectPreview(false));
  $('previewZero').addEventListener('click', () => selectPreview(true));
  $('homeCapture').addEventListener('click',()=>{
    if(!controllerState.running || !latestActualJoints || Date.now()-latestActualAt>300){setHomeMessage('没有新鲜的实际关节反馈，无法填入。',true);return;}
    fillHomeInputs(latestActualJoints.map(value => value * 180 / Math.PI));
    setHomeMessage('已填入实际角度，退出真机程序后可保存。');
  });
  $('homeSave').addEventListener('click',async()=>{
    const name=$('homeName').value.trim();
    const degrees=homeJointInputs.map((input,i)=>input.value.trim()==='' ? NaN : inputDegrees[i] ?? Number(input.value));
    if(!name || degrees.some(value=>!Number.isFinite(value))){setHomeMessage('请输入名称和六个有效角度。',true);return;}
    if(homeProfiles.some(item=>item.name===name) && !window.confirm(t('同名 HOME 已存在，确认替换？'))) return;
    homeSavePending=true;updateRobotButtons();
    try{
      const response=await fetch('/api/home/save',{method:'POST',headers:{'Content-Type':'application/json'},body:JSON.stringify({name,degrees,calibration_id:zeroCalibration.calibration_id})});
      const data=await response.json();if(!response.ok)throw Error(data.error || '保存失败');
      const loaded=await loadHomes(data.id);$('robotSafetyConfirm').checked=false;
      if(loaded){try { localStorage.setItem('rebot_hand_home_profile', data.id); } catch (_) {}
        setHomeMessage('已保存并选择该 HOME，下次初始化使用。');}
    }catch(error){setHomeMessage(error.message,true);}finally{homeSavePending=false;updateRobotButtons();}
  });
  function robotMessage(value, error = false) { put($('robotMessage'), value); $('robotMessage').classList.toggle('error', error); }
  let motionPreset = null;
  const radioValue = id => $(id).querySelector('input:checked')?.value;
  function checkRadio(id, value) {
    for (const input of $(id).querySelectorAll('input')) input.checked = input.value === String(value);
  }
  function showDistanceFov() {
    // Estimate spans from the 848 x 480 RGB calibration.
    const cm = Number(radioValue('d435iDistance'));
    put($('distanceFov'), cm ? '视野约 {0} × {1} cm' : '',
      Math.round(cm * 848 / 605.36), Math.round(cm * 480 / 603.80));
  }
  function loadDistanceOptions() {
    const range = speedPresets?.d435i_distance;
    if (!range) return;
    $('d435iDistance').replaceChildren(...range.choices_cm.map(cm => {
      const label = document.createElement('label');
      const input = document.createElement('input'), span = document.createElement('span');
      input.type = 'radio';
      input.name = 'distance';
      input.value = String(cm);
      span.textContent = cm + ' cm';
      label.append(input, span);
      return label;
    }));
    checkRadio('d435iDistance', controllerState.distance_cm ?? range.default_cm);
    showDistanceFov();
  }
  $('d435iDistance').addEventListener('change', showDistanceFov);
  function updatePalmDistance(state) {
    const valid = controllerState.ready && controllerState.camera_model === 'd435i'
      && state?.online && Number.isFinite(state.palm_distance_cm);
    put($('palmDistanceLive'), valid ? state.palm_distance_cm.toFixed(1) + ' cm' : '—');
  }
  const webcamActive = () => controllerState.running && controllerState.camera_model === 'webcam';
  let heartbeatPending = false;
  async function webcamHeartbeat() {
    if (heartbeatPending || !webcamActive() || !controllerState.ready || document.hidden ||
        mode !== 'monitor' || controllerState.stopping) return;
    heartbeatPending = true;
    try {
      const response = await fetch('/api/robot/webcam-heartbeat', {method:'POST',
        headers:{'Content-Type':'application/json'}, body:'{}'});
      if (!response.ok) throw Error('heartbeat');
    } catch (_) {
      robotMessage('电脑摄像头控制连接中断，请核对真机暂停状态。', true);
    } finally { heartbeatPending = false; }
  }
  setInterval(webcamHeartbeat, 250);
  const pauseOnHide = () => { if (webcamActive() && controllerState.ready) pauseRobot(); };
  document.addEventListener('visibilitychange', () => { if (document.hidden) pauseOnHide(); });
  window.addEventListener('pagehide', pauseOnHide);
  const motionFields = {gain:'robotGain', gain_x:'robotGainX'};
  function showMotion(settings) {
    for (const [key, id] of Object.entries(motionFields)) $(id).value = settings?.[key] ?? '';
    put($('robotSpeed'), Number.isFinite(settings?.max_vel) ? Math.round(settings.max_vel * 100) + ' cm/s' : '—');
  }
  function loadCameraDefaults() {
    motionPreset = RebotUI.motionPreset(speedPresets, selectedCamera);
    if (controllerState.running) {
      showMotion(controllerState.motion_settings);
      return;
    }
    showMotion(motionPreset?.settings);
    $('robotSafetyConfirm').checked = false;
    put($('robotParameterHint'), selectedCamera === 'webcam'
      ? '相对目标最多偏移 10 cm。跟随速度设置不影响初始化、回零或夹爪。'
      : selectedCamera === 'gemini305' ? '使用 D435i 的增益和限速。初始化前请核对速度。' : '');
  }
  for (const id of Object.values(motionFields)) $(id).addEventListener('input', () => {
    $('robotSafetyConfirm').checked = false;
    put($('robotParameterHint'), '参数已调整，仅在下次初始化时生效。');
    updateRobotButtons();
  });
  for (const id of ['robotGripper', 'robotCameraFps', 'd435iDistance', 'robotStationaryHold']) $(id).addEventListener('change', () => {
    $('robotSafetyConfirm').checked = false;
    updateRobotButtons();
  });
  async function loadSpeedPresets() {
    try {
      const response = await fetch('/api/robot/presets', {cache:'no-store'}), data = await response.json();
      if (!response.ok) throw Error(data.error || '读取速度配置失败');
      speedPresets = data;
      loadDistanceOptions();
      loadCameraDefaults();
      const revision = $('robotRevision');
      revision.hidden = !data.revision;
      if (data.revision) put(revision, '设备版本 {0}', data.revision.slice(0, 8));
      updateRobotButtons();
    } catch (error) { speedPresets = null; robotMessage(error.message, true); updateRobotButtons(); }
  }
  function updateRobotButtons() {
    displayCamera();
    const active = controllerState.running, ready = active && controllerState.ready && !controllerState.stopping;
    const gravityMode = active && controllerState.process_mode === 'gravity';
    const savingPose = controllerState.home_save?.state === 'returning';
    const unavailable = !controllerConnected || robotActionPending || homeSavePending || savingPose;
    const showCamera = mode === 'camera' || (active && !gravityMode) || controllerState.preview_running;
    if (!showCamera) focusCamera(false);
    cameraPane.classList.toggle('pose-only', !showCamera);
    const hasCamera = !!$('robotCameraDevice').value;
    const onMain = $('homeSettings').hidden;
    // A widened model is for idle inspection only. Never hide camera,
    // running or recovery controls, including a start from another tab.
    const canHide = onMain && !showCamera && !active && !telemetryOnline && !unavailable && !compactLayout.matches;
    panelToggle.hidden = !canHide;
    if (!canHide && panel.hidden) showPanel(true);
    $('modelSettings').hidden = mode === 'monitor' && !onMain;
    $('telemetry').classList.toggle('empty', mode === 'monitor' && !active && !telemetryOnline &&
      !previewZero && !!homeError());
    $('motionSettings').hidden = !onMain || !selectedCamera;
    $('liveStatus').hidden = mode === 'camera' ? !enabled : !active && !telemetryOnline;
    $('startup').hidden = active || !onMain;
    $('robotActions').hidden = !active;
    $('robotShortcuts').hidden = !active || gravityMode;
    $('robotFollow').hidden = $('robotPause').hidden = gravityMode;
    $('homeCapture').hidden = !active;
    $('cameraEmpty').hidden = hasCamera || showCamera;
    $('robotCameraDevice').hidden = !hasCamera || active;
    $('robotCameraToggle').hidden = active || (!hasCamera && !controllerState.preview_running);
    $('robotCameraRefresh').hidden = active || !!controllerState.preview_running;
    $('simulationShortcut').hidden = hasCamera || showCamera;
    $('gripPreview').hidden = mode !== 'monitor' || active || telemetryOnline || !controllerConnected || robotActionPending;
    document.body.classList.toggle('running', !!active && mode === 'monitor');
    document.body.classList.toggle('teaching', !!gravityMode && mode === 'monitor');
    const needsCalibration = !homesLoaded || !zeroCalibration || !!zeroCalibration.error;
    const startBlock = homeError() || (previewZero ? '请切回 HOME 预览并确认路径' : '');
    $('setupHome').hidden = !hasCamera || !startBlock;
    $('setupHome').disabled = unavailable || !homesLoaded;
    $('startConfirm').hidden = !hasCamera || !!startBlock;
    $('previewHome').disabled = unavailable || active || (!sampleAvailable() && (!!homeError() || !selectedHome()?.model_joints));
    $('previewZero').disabled = unavailable || active || !zeroCalibration?.model_joints;
    const webcam = selectedCamera === 'webcam';
    const wristRGB = selectedCamera === 'd435i';
    $('autoHomeHint').hidden = gravityMode || !(webcam || wristRGB) || !selectedCamera || (!active && (!onMain || !!startBlock));
    const needsRestart = speedPresets && selectedCamera && (!motionPreset
      || (wristRGB && !radioValue('d435iDistance')));
    $('d435iDistance').disabled = !wristRGB || unavailable || active || !speedPresets || needsRestart;
    $('robotStart').disabled = unavailable || !motionPreset || needsRestart || !!startBlock || active || !$('robotCameraDevice').value || !$('robotSafetyConfirm').checked;
    // During setup, show one next action instead of a stack of disabled controls.
    $('robotStartReason').classList.toggle('error', !!zeroCalibration?.error || (hasCamera && !!selectedHome()?.error));
    put($('robotStartReason'), !controllerConnected ? '网页服务未连接'
      : zeroCalibration?.error || (savingPose ? '正在回零并保存姿态'
      : robotActionPending || homeSavePending ? '正在处理请求'
      : needsRestart ? '请重启网页服务并刷新，加载相机的新跟随设置'
      : hasCamera && !speedPresets ? '速度配置尚未就绪'
      : hasCamera && startBlock ? startBlock : ''));
    $('robotGripper').disabled = unavailable || active;
    $('robotStationaryHold').disabled = unavailable || active || ['gemini305', 'd435i', 'webcam'].includes(selectedCamera);
    $('homeProfile').disabled = unavailable || active || !homesLoaded || (!defaultHome && !homeProfiles.length);
    $('homeSave').disabled = unavailable || needsCalibration || active;
    $('homeName').disabled = unavailable || (active && !gravityMode);
    homeJointInputs.forEach(input=>input.disabled=unavailable || active);
    $('homeCapture').disabled = unavailable || !active || !telemetryOnline || !latestActualJoints || Date.now()-latestActualAt>300;
    $('robotSafetyConfirm').disabled = unavailable || active || !!startBlock;
    for (const id of Object.values(motionFields)) $(id).disabled = unavailable || !motionPreset || webcam || active;
    $('gravitySave').disabled = unavailable || !gravityMode || !ready || servoFault || controllerState.gravity_fault || !gravityHomeReady || !latestActualJoints || Date.now()-latestActualAt>300;
    $('gravityConfirm').disabled = unavailable || needsCalibration || active;
    $('gravityStart').disabled = unavailable || needsCalibration || active || !$('gravityConfirm').checked;
    put($('gravityStatus'), gravityMode ? ((servoFault || controllerState.gravity_fault) ? '反馈异常：请支撑机械臂并检查硬件急停' : controllerState.stopping ? '正在回零' : !ready ? '正在启动' : ({STARTUP:'正在过渡', FOLLOW:'正在手推', LOCKED:gravityHomeReady?'已锁定，可保存姿态':'等待关节稳定'}[gravityState] || '等待反馈')) : '示教未启动');
    if(gravityMode && !gravityHomeReady) $('homeCapture').disabled = true;
    $('robotFollow').disabled = unavailable || pausePending || gravityMode || !ready || !telemetryOnline || currentFollowing || servoFault;
    $('robotPause').disabled = pausePending || gravityMode || !ready || servoFault;
    put($('robotStop'), gravityMode ? '结束示教并回零' : '退出并回零');
    $('robotStop').disabled = !controllerConnected || robotActionPending || !active || controllerState.stopping;
    $('modeCamera').disabled = active || robotActionPending;
    $('robotCameraDevice').disabled = unavailable || active || controllerState.preview_running;
    $('robotCameraFps').disabled = unavailable || active;
    $('robotCameraRefresh').disabled = unavailable || active || controllerState.preview_running || $('robotCameraRefresh').hasAttribute('aria-busy');
    $('robotCameraToggle').disabled = unavailable || active || (!hasCamera && !controllerState.preview_running);
    put($('robotCameraToggle'), controllerState.preview_running ? '关闭摄像头' : '打开摄像头');
  }
  // Pause can overtake a slow start request. Never queue it behind a UI refresh.
  async function pauseRobot() {
    if (mode !== 'monitor' || !controllerState.running || controllerState.stopping ||
        controllerState.process_mode === 'gravity' || pausePending) return;
    pauseGeneration++;
    pausePending = true;
    updateRobotButtons();
    robotMessage('正在请求暂停，等待控制器反馈…');
    try {
      const response = await fetch('/api/robot/follow', {method:'POST', keepalive:true,
        headers:{'Content-Type':'application/json'}, body:JSON.stringify({enabled:false})});
      const result = await response.json();
      if (!response.ok) throw new Error(result.error || '暂停请求失败');
      robotMessage(result.message + '，请核对跟随状态。');
    } catch (error) { robotMessage('暂停未确认，请检查真机。' + error.message, true); }
    finally { pausePending = false; updateRobotButtons(); }
  }
  async function robotAction(action, body = {}) {
    if (mode !== 'monitor' || robotActionPending || (action === 'follow' && pausePending)) return;
    const generation = pauseGeneration;
    robotActionPending = true; updateRobotButtons();
    try {
      const response = await fetch('/api/robot/' + action, {method:'POST', headers:{'Content-Type':'application/json'}, body:JSON.stringify(body)});
      const result = await response.json();
      if (!response.ok) throw new Error(result.error || '请求失败');
      if (action === 'follow' && generation !== pauseGeneration) {
        // Also cover a start POST that arrived at the server after the pause.
        await pauseRobot();
      } else {
        robotMessage(result.message);
      }
      await updateController();
    } catch (error) { robotMessage(error.message, true); }
    finally { robotActionPending = false; updateRobotButtons(); }
  }
  $('robotStart').addEventListener('click', () => {
    if (!motionPreset || !selectedCamera) return;
    for (const id of Object.values(motionFields)) {
      if (!$(id).checkValidity()) {
        $('moreSettings').open = true;
        $(id).reportValidity();
        return;
      }
    }
    const model = selectedCamera;
    const motion = {...motionPreset.settings};
    if (model !== 'webcam') {
      for (const [key, id] of Object.entries(motionFields)) motion[key] = Number($(id).value);
    }
    const fps = model === 'gemini305' ? Number(radioValue('robotCameraFps')) : undefined;
    const distance_cm = model === 'd435i' ? Number(radioValue('d435iDistance')) : undefined;
    robotAction('start', {speed:motionPreset.speed, gripper:$('gripGesture').checked,
      serial:$('robotCameraDevice').value || null, camera:model, fps, distance_cm, motion,
      home_profile:$('homeProfile').value, stationary_joint_hold:$('robotStationaryHold').checked,
      confirm_home:$('robotSafetyConfirm').checked});
  });
  $('robotSafetyConfirm').addEventListener('change', updateRobotButtons);
  $('gravityConfirm').addEventListener('change', updateRobotButtons);
  $('gravityStart').addEventListener('click', () => robotAction('gravity/start', {confirm_workspace:$('gravityConfirm').checked}));
  $('gravitySave').addEventListener('click', async () => {
    const name = $('homeName').value.trim();
    if (!name) { setHomeMessage('请输入 HOME 名称。', true); return; }
    const replace = homeProfiles.some(item => item.name === name);
    if (replace && !window.confirm(t('同名 HOME 已存在，回零后替换？'))) return;
    homeSavePending = true; updateRobotButtons();
    try {
      const response = await fetch('/api/home/gravity-save', {method:'POST', headers:{'Content-Type':'application/json'}, body:JSON.stringify({name, replace})});
      const result = await response.json();
      if (!response.ok) throw Error(result.error || '无法记录姿态');
      setHomeMessage(result.message); await updateController();
    } catch (error) { setHomeMessage(error.message, true); }
    finally { homeSavePending = false; updateRobotButtons(); }
  });
  $('robotFollow').addEventListener('click', () => robotAction('follow', {enabled:true}));
  $('robotPause').addEventListener('click', pauseRobot);
  $('robotStop').addEventListener('click', () => robotAction('shutdown'));
  const isSpace = event => event.code === 'Space' || event.key === ' ';
  document.addEventListener('keydown', event => {
    // A focused button otherwise receives a synthetic click on Space release
    // (including "退出并回零"). Suppress repeats as well as the first keydown.
    if (isSpace(event) && mode === 'monitor' && controllerState.running &&
        controllerState.process_mode !== 'gravity') {
      event.preventDefault();
      spaceCaptured = true;
      if (!event.repeat && controllerState.ready && !controllerState.stopping) pauseRobot();
      return;
    }
    if (mode !== 'monitor' || event.repeat || event.ctrlKey || event.metaKey || event.altKey) return;
    const tag = event.target?.tagName;
    if ((tag === 'INPUT' || tag === 'TEXTAREA' || event.target?.isContentEditable) && event.key !== 'Escape') return;
    if ((event.key === 'q' || event.key === 'Q' || event.key === 'Escape') && controllerState.running && !controllerState.stopping) {
      event.preventDefault(); if (!$('robotStop').disabled) $('robotStop').click();
    } else if ((event.key === 'r' || event.key === 'R') && tag !== 'SELECT') {
      event.preventDefault(); if (!$('robotFollow').disabled) $('robotFollow').click();
    }
  }, true);
  document.addEventListener('keyup', event => {
    if (isSpace(event) && spaceCaptured) {
      event.preventDefault();
      spaceCaptured = false;
    }
  }, true);
  window.addEventListener('blur', () => { spaceCaptured = false; });
  async function refreshRobotCameras() {
    put($('cameraEmptyText'), '正在查找相机…');
    $('robotCameraRefresh').setAttribute('aria-busy', 'true');
    $('robotCameraRefresh').disabled = true;
    try {
      const response = await fetch('/api/cameras', {cache:'no-store'}), data = await response.json();
      if (!response.ok) throw Error(data.error || '无法查找相机');
      const select = $('robotCameraDevice'), selected = controllerState.camera_serial || select.value;
      select.replaceChildren();
      if (!data.cameras.length) select.add(choice('未找到支持的相机', ''));
      data.cameras.forEach(camera => {
        const detail = camera.model === 'webcam' ? camera.name + ' · ' + camera.serial.slice(-4) : camera.serial;
        const option = camera.model === 'webcam' ? choice('电脑摄像头 · {0}', camera.serial, detail)
          : new Option((CAMERA_NAMES[camera.model] || camera.name) + ' · ' + detail, camera.serial);
        option.dataset.model = camera.model;
        select.add(option);
      });
      if ([...select.options].some(option => option.value === selected)) select.value = selected;
      else if (!selected) {
        const wrist = [...select.options].find(option => option.dataset.model === 'd435i');
        if (wrist) select.value = wrist.value;
      }
      if (select.value !== selected) $('robotSafetyConfirm').checked = false;
      put($('cameraEmptyText'), '未检测到相机');
      put($('robotCameraMessage'), '');
      updateSelectedCamera();
    } catch (error) {
      // A failed scan must not offer the last camera's settings for a new run.
      if (!controllerState.running && !controllerState.preview_running) {
        $('robotCameraDevice').replaceChildren();
        $('robotSafetyConfirm').checked = false;
        updateSelectedCamera();
      }
      put($('cameraEmptyText'), '无法查找相机');
      put($('robotCameraMessage'), error.message === '无法查找相机' ? '' : error.message);
    } finally {
      $('robotCameraRefresh').removeAttribute('aria-busy');
      updateRobotButtons();
    }
  }
  async function cameraPreviewAction(action) {
    if (robotActionPending) return;
    robotActionPending = true; updateRobotButtons();
    try {
      const response = await fetch('/api/camera/' + action, {method:'POST', headers:{'Content-Type':'application/json'}, body:JSON.stringify({serial:$('robotCameraDevice').value})});
      const result = await response.json();
      if (!response.ok) throw Error(result.error || '相机操作失败');
      put($('robotCameraMessage'), result.message);
      await updateController();
      return true;
    } catch (error) { put($('robotCameraMessage'), error.message); return false; }
    finally { robotActionPending = false; updateRobotButtons(); }
  }
  function updateSelectedCamera() {
    camerasScanned = true;
    const previous = selectedCamera;
    const detected = $('robotCameraDevice').selectedOptions[0]?.dataset.model;
    const model = selectedCamera = CAMERA_NAMES[detected] ? detected : null;
    $('palmRingHelp').hidden = model !== 'webcam' && model !== 'd435i';
    $('d435iRange').hidden = $('d435iDistanceHint').hidden = model !== 'd435i';
    const webcam = model === 'webcam';
    put($('ringOrigin'), webcam
      ? '圈心随末端指令位置移动。目标距起点最多 10 cm，角度按 60° 水平视场估算。'
      : '圈心对准 D435i 光轴。掌心接近画面边缘时，优先左右和上下跟随。');
    if (model !== previous) {
      loadCameraDefaults();
      $('webcamGuide').hidden = !webcam;
      $('wristGuide').hidden = webcam;
      $('robotMotionFields').hidden = webcam;
      $('robotMotionLimits').hidden = webcam;
      const hold = $('robotStationaryHold');
      const automaticHold = model === 'gemini305' || model === 'd435i' || webcam;
      hold.closest('.robot-hold-setting').hidden = automaticHold;
      hold.checked = !automaticHold && (controllerState.running && typeof controllerState.stationary_joint_hold === 'boolean'
        ? controllerState.stationary_joint_hold : model === 'gemini336');
    }
    $('robotCameraFpsLabel').hidden = model !== 'gemini305';
    $('liveCameraFrame').classList.toggle('webcam-real', webcam);
  }
  $('robotCameraDevice').addEventListener('change', () => {
    $('robotSafetyConfirm').checked = false;
    updateSelectedCamera();
    updateRobotButtons();
  });
  $('robotCameraRefresh').addEventListener('click', refreshRobotCameras);
  $('robotCameraToggle').addEventListener('click', () => cameraPreviewAction(controllerState.preview_running ? 'stop' : 'start'));
  refreshRobotCameras();

  function showReturnStatus(state) {
    const {zero, thermal} = state;
    const status = $('zeroStatus');
    status.hidden = !zero;
    put(status, zero?.message || '');
    status.classList.toggle('error', ['protecting', 'fault', 'residual', 'abort'].includes(zero?.phase));
    const warning = $('thermalStatus');
    warning.hidden = !thermal;
    if (thermal) {
      const label = {warning:'温度预警', return:'高温回零', disconnect:'高温紧急停机'}[thermal.action];
      put(warning, label + ' · ' + thermal.joint + ' ' + thermal.celsius.toFixed(1) + '°C');
    }
  }

  async function updateController() {
    try {
      const response = await fetch('/api/controller', {cache:'no-store'});
      if (!response.ok) throw Error('service');
      const state = await response.json(), old = controllerState;
      controllerConnected = true;
      controllerState = state;
      const cameraSelect = $('robotCameraDevice');
      if (state.camera_serial && cameraSelect.value !== state.camera_serial && state.camera_model) {
        if (![...cameraSelect.options].some(o => o.value === state.camera_serial)) {
          const current = choice(CAMERA_NAMES[state.camera_model] + ' · 使用中', state.camera_serial);
          current.dataset.model = state.camera_model;
          cameraSelect.add(current);
        }
        cameraSelect.value = state.camera_serial;
        updateSelectedCamera();
      }
      showReturnStatus(state);
      if (state.running && !old.running) {
        const teaching = state.process_mode === 'gravity';
        settingsPage(teaching);
        if (teaching) $('homeEditor').open = $('gravityTeaching').open = true;
        selectPreview(false);
        $('gravityConfirm').checked = false;
        $('robotSafetyConfirm').checked = false;
        if (state.camera_fps) checkRadio('robotCameraFps', state.camera_fps);
        if (state.distance_cm != null) {
          checkRadio('d435iDistance', state.distance_cm);
          showDistanceFov();
        }
        if (typeof state.stationary_joint_hold === 'boolean') $('robotStationaryHold').checked = state.stationary_joint_hold;
        if(state.process_mode !== 'gravity') {
          showMotion(state.motion_settings);
          if (!state.motion_settings) put($('robotParameterHint'), '当前运行的参数不可用；请查看程序日志。');
        }
      }
      if (!state.running && old.running) loadCameraDefaults();
      if (state.home_save?.state === 'saved' && old.home_save?.state !== 'saved') {
        const loaded = await loadHomes(state.home_save.id);
        if (loaded) {
          try { localStorage.setItem('rebot_hand_home_profile', state.home_save.id); } catch (_) {}
          $('robotSafetyConfirm').checked = false;
          setHomeMessage('姿态已保存并选中；初始化前请确认路径和相机。');
        }
      } else if (state.home_save?.state === 'failed' && old.home_save?.state !== 'failed') {
        setHomeMessage(state.home_save.error || '保存失败', true);
      }
      if (state.preview_failed && !old.preview_failed) put($('robotCameraMessage'), '相机打开失败，请检查连接或其他程序占用后重试。');
      if (state.running && !old.running) robotMessage(state.process_mode === 'gravity' ? '正在启动重力示教，请扶持机械臂。' : '程序启动中：机械臂将移动到 HOME。');
      if (state.ready && !old.ready) robotMessage(state.process_mode === 'gravity' ? '重力示教已就绪，请轻推并保持扶持。' : '跟随控制器已初始化。');
      if (state.stopping && !old.stopping) robotMessage('正在退出：机械臂将回零并失能。');
      if (!state.running && (old.running || state.error_summary)) robotMessage(state.exit_code === 0 ? '真机程序已退出。' : (state.error_summary || '真机程序已退出，请检查程序信息。'), state.exit_code !== 0);
      $('robotError').hidden = !state.error_log; $('robotErrorText').textContent = state.error_log || '';
      if (state.running && mode === 'camera') chooseMode('monitor');
      updateRobotButtons();
    } catch (_) {
      controllerConnected = false;
      // Retain the last active state so a failed poll never disables Space.
      updateRobotButtons();
      robotMessage('网页服务未连接，无法操作真机。', true);
    }
  }
  updateController(); loadSpeedPresets(); loadHomes(); setInterval(updateController, 500);

  let previewURL = null, previewPending = false, previewEpoch = 0;
  function resetRealPreview() {
    previewEpoch++;
    resetFps();
    if (previewURL) URL.revokeObjectURL(previewURL);
    previewURL = null;
    $('realCameraImage').removeAttribute('src');
    $('realCameraImage').hidden = true;
    $('liveCameraFrame').classList.remove('active');
  }
  async function updateRealPreview() {
    if (mode !== 'monitor' || document.hidden || !(controllerState.running || controllerState.preview_running)) {
      if (mode === 'monitor') {
        resetRealPreview();
        put($('previewHint'), '请打开摄像头');
        put($('previewStatus'), '未开启');
      }
      return;
    }
    if (previewPending) return;
    previewPending = true;
    const requestEpoch = previewEpoch;
    try {
      const response = await fetch('/api/camera.jpg', {cache:'no-store'});
      if (!response.ok || response.status === 204) throw Error('no frame');
      const frameKey = response.headers.get('X-Frame-Id');
      const rawCaptureFps = response.headers.get('X-Capture-Fps');
      const captureFps = rawCaptureFps === null ? null : Number(rawCaptureFps);
      const blob = await response.blob();
      if (requestEpoch !== previewEpoch || mode !== 'monitor' || !(controllerState.running || controllerState.preview_running)) return;
      const nextURL = URL.createObjectURL(blob), oldURL = previewURL;
      previewURL = nextURL;
      $('realCameraImage').onload = () => { if (requestEpoch === previewEpoch && mode === 'monitor') countPreviewFrame(frameKey, captureFps); };
      $('realCameraImage').src = nextURL;
      $('realCameraImage').hidden = false;
      $('liveCameraFrame').classList.add('active');
      put($('previewStatus'), '实时画面');
      if (oldURL) URL.revokeObjectURL(oldURL);
    } catch (_) {
      if (requestEpoch !== previewEpoch || mode !== 'monitor') return;
      resetRealPreview();
      put($('previewHint'), '等待相机画面');
      put($('previewStatus'), '等待画面');
    } finally { previewPending = false; }
  }
  setInterval(updateRealPreview, 100);

  function showHomePreview() {
    if (!controllerConnected || controllerState.running || telemetryOnline) return false;
    if (!previewZero && homeError()) {
      // Never display relative or incompatible coordinates as absolute angles.
      for (let i = 0; i < 6; ++i) {
        jointReading(i, null);
      }
      if (sampleAvailable()) {
        monitorJoints = monitorTarget = examplePose;
        put($('source'), '示例姿态（非实际位置）');
        put($('follow'), '尚未设置 HOME');
        return true;
      }
      monitorTarget = null;
      return false;
    }
    const profile = previewZero ? {model_joints:zeroCalibration?.model_joints, degrees:Array(6).fill(0)} : selectedHome();
    if (!profile || !Array.isArray(profile.model_joints) || profile.model_joints.length !== 6 ||
        !profile.model_joints.every(Number.isFinite) || !Array.isArray(profile.degrees) || profile.degrees.length !== 6 || !profile.degrees.every(Number.isFinite)) return false;
    monitorTarget = profile.model_joints.slice();
    if (!monitorJoints || matchMedia('(prefers-reduced-motion: reduce)').matches) monitorJoints = monitorTarget.slice();
    profile.degrees.forEach((degrees, i) => {
      jointReading(i, degrees);
    });
    const label = previewZero ? '电机零位' : 'HOME';
    put($('source'), label + (zeroCalibration?.error ? ' 参考预览 · 待核实' : ' 姿态预览（非实际位置）'));
    put($('follow'), label + ' 模型预览');
    return true;
  }

  let stateRequestPending = false;
  const motionLabels = {full:'完整跟随', planar:'平面跟随', prediction:'短时预测', waiting:'等待重识别',
    hold:'保持位置', following:'正在跟随', standby:'保持位置 · 等待移出外圈', confirming:'掌心在圈外 · 确认中',
    planar_limit:'保持位置 · 目标已限制在 10 cm 内'};
  function palmStatus(state) {
    if (!state.hand_mode) return state.visible ? '已检测' : '未检测';
    if (state.hand_mode === 'selecting') return state.depth_status;
    const source = {rgb:'RGB 已识别', lk:'光流估计', none:'未识别'}[state.hand_source];
    const sample = state.depth_source === 'palm_interior' ? '掌内多点' : '';
    return [source, sample, state.depth_status].filter(Boolean).join(' · ');
  }
  function followStatus(state) {
    if (!state.online) return '等待数据';
    if (state.phase === 'return') return '正在回零';
    if (state.phase === 'gravity') return '重力示教';
    if (state.phase === 'home') return '正在前往 HOME';
    const countdown = state.error?.match(/[0-9.]+ 秒后自动回零/);
    if (state.following && countdown) return countdown[0];
    if (state.following && state.recentering) {
      if (state.error?.includes('贴墙')) return '接近工作区边界 · 请向中心收手';
      if (state.motion_mode === 'following') return '掌心靠近画面边缘 · 正在回中';
    }
    if (state.following && state.motion_mode === 'hold') {
      const error = state.error || '';
      if (error.includes('掌心坐标无效')) return '保持位置 · 请把手掌移回画面内';
      if (error.includes('等待原手')) return '保持位置 · 等待原手重新出现';
      if (error.includes('无法确认目标手')) return '保持位置 · 等待确认目标手';
      if (error.includes('等待单手')) return '保持位置 · 定位中';
      if (error.includes('请只显示一只手')) return '保持位置 · 等待单手';
      if (error.includes('手掌丢失')) return '保持位置 · 手掌丢失';
      if (error.includes('关节反馈')) return '保持位置 · 等待反馈';
      if (error.includes('深度')) return '保持位置 · 等待深度';
      if (state.solo_follow && state.in_deadband) return '死区内防抖';
      if (state.hold) return '静止保持';
    }
    if (state.following) return motionLabels[state.motion_mode] || '正在跟随';
    if (state.error?.startsWith('边界返回 HOME 已暂停')) return '边界回 HOME 已暂停';
    if (state.error?.startsWith('已返回 HOME')) return '已到 HOME，等待重新跟随';
    return '等待跟随';
  }
  const validJoints = values => Array.isArray(values) && values.length === 6 && values.every(Number.isFinite);
  function showTelemetry(s) {
    const jointsAvailable = s.online && validJoints(s.joints);
    const feedbackAgeMs = Number(s.feedback_age_ms) + Number(s.age_s) * 1000;
    if (jointsAvailable && s.source === 'actual' && s.feedback_age_ms !== '' && s.feedback_age_ms != null &&
        Number.isFinite(feedbackAgeMs) && feedbackAgeMs >= 0 && feedbackAgeMs <= 300) {
      latestActualJoints = s.joints.slice();
      latestActualAt = Date.now() - feedbackAgeMs;
    } else {
      latestActualJoints = null;
    }
    monitorGripTarget = s.online && Number.isFinite(s.gripper_open_fraction)
      ? Math.max(0, Math.min(1, s.gripper_open_fraction)) * .0715 : null;
    if (monitorGripTarget === null) put($('gripperStatus'), '暂无数据');
    else put($('gripperStatus'), '目标 {0}%', Math.round(s.gripper_open_fraction * 100));
    $('dot').classList.toggle('online', !!s.online);
    put($('connection'), s.online ? '数据更新中' : '未连接');
    put($('follow'), followStatus(s));
    put($('palm'), s.online ? palmStatus(s) : '—');
    put($('hold'), s.online ? (s.hold ? '已保持' : '未保持') : '—');
    const error = s.error || '';
    const important = (!s.following && /暂停|丢失|反馈|错误|无效|异常|超时/.test(error))
      || /深度估算|低速恢复|深度跳变|单手|电脑摄像头|画面过期|手掌移回/.test(error);
    put($('robotSafetyStatus'), s.online && s.following && error.includes('秒后自动回零')
      ? '未检测到手，按空格暂停可取消自动回零。'
      : (s.online && important ? error : ''));

    if (!s.online && showHomePreview()) return;
    if (!jointsAvailable) {
      for (let i = 0; i < 6; ++i) jointReading(i, null);
      monitorTarget = null;
      put($('source'), s.online ? '等待有效关节数据' : '暂无实时数据');
      return;
    }
    s.joints.forEach((v,i) => jointReading(i, v * 180 / Math.PI));
    // Estimated positions are for the viewer only. HOME capture always uses
    // fresh encoder samples above, independent of preview/model selection.
    const estimate = validJoints(s.estimated_model_joints);
    const nextModel = estimate ? s.estimated_model_joints : s.model_joints;
    let label = s.source === 'command' ? '关节指令（非实测）' : '等待有效关节数据';
    if (s.source === 'actual') label = estimate
      ? '模型估算 · 数值为实际反馈（目标 ' + (s.feedback_rate_hz || '—') + ' Hz）' : '实际反馈';
    if (validJoints(nextModel)) {
      monitorTarget = nextModel.slice();
      if (!monitorJoints) monitorJoints = monitorTarget.slice();
    } else {
      monitorTarget = null;
      label += ' · 缺少零位修正，模型未更新';
    }
    put($('source'), label);
  }

  async function update() {
    if (mode !== 'monitor' || stateRequestPending) return;
    stateRequestPending = true;
    try {
      const res = await fetch('/api/state', {cache:'no-store'});
      if (!res.ok) throw Error('network');
      const s = await res.json();
      if (mode !== 'monitor') return;
      telemetryOnline = !!s.online;
      updatePalmDistance(s);
      gravityState = s.gravity_state || '';
      gravityHomeReady = !!s.home_ready;
      currentFollowing = !!s.following;
      servoFault = !!s.servo_failed;
      showTelemetry(s);
      updateRobotButtons();
    } catch (_) {
      if (mode !== 'monitor') return;
      monitorTarget = monitorGripTarget = latestActualJoints = null;
      for (let i = 0; i < 6; ++i) jointReading(i, null);
      put($('gripperStatus'), '暂无数据');
      telemetryOnline = false;
      updatePalmDistance(null);
      updateRobotButtons();
      $('dot').classList.remove('online');
      put($('connection'), '服务未连接');
      put($('source'), '暂无实时数据');
      put($('follow'), '等待数据');
      put($('palm'), '—'); put($('hold'), '—');
    } finally {
      stateRequestPending = false;
    }
  }
  update();
  setInterval(update,33);
})();
