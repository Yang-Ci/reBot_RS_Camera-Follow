/* Browser-only model. No control configuration or robot commands live here. */
function createArmView() {
  'use strict';
  const $ = id => document.getElementById(id);
  const host = $('scene');
  const status = $('modelStatus');
  let renderer;
  try {
    renderer = new THREE.WebGLRenderer({ antialias: true, alpha: true, powerPreference: 'high-performance' });
  } catch (_) {
    RebotUI.text(status, 'WebGL 不可用，无法显示机械臂');
    host.classList.add('unavailable');
    document.querySelectorAll('[data-view], .view-tools button:not(#panelToggle), #modelVariant').forEach(el => el.disabled = true);
    return { sync() {}, wrist() {}, fit() {} };
  }
  renderer.outputEncoding = THREE.sRGBEncoding;
  renderer.setPixelRatio(Math.min(window.devicePixelRatio || 1, 1.6));
  host.appendChild(renderer.domElement);
  const scene = new THREE.Scene();
  const camera = new THREE.PerspectiveCamera(34, 1, .01, 18);
  const base = new THREE.Group();
  base.rotation.x = -Math.PI / 2;  // robot Z up
  scene.add(base);
  scene.add(new THREE.HemisphereLight(0xf5faff, 0xc1c6cc, .62));
  function directional(color, intensity, x, y, z) {
    const light = new THREE.DirectionalLight(color, intensity);
    light.position.set(x, y, z);
    scene.add(light);
  }
  directional(0xfff6ea, .78, 4, 5, 3);
  directional(0xe1ebff, .38, -5, 2, 3);
  directional(0xffffff, .73, 1, 3, -5);

  // Soft contact at the fixed base only. No per-frame shadow-map pass.
  const pad = document.createElement('canvas');
  pad.width = pad.height = 192;
  const ctx = pad.getContext('2d');
  const gradient = ctx.createRadialGradient(96,96,0,96,96,96);
  gradient.addColorStop(0,'rgba(26,39,45,.44)');
  gradient.addColorStop(.45,'rgba(26,39,45,.21)');
  gradient.addColorStop(1,'rgba(26,39,45,0)');
  ctx.fillStyle = gradient;
  ctx.fillRect(0,0,192,192);
  const shadow = new THREE.Mesh(new THREE.PlaneGeometry(.38,.33),
    new THREE.MeshBasicMaterial({map: new THREE.CanvasTexture(pad), transparent:true, depthWrite:false}));
  shadow.rotation.x = -Math.PI/2;
  shadow.position.set(-.018, -.0004, -.012);
  scene.add(shadow);

  // In metres, with heavier lines every 25 cm. Fade out before the horizon.
  const grid = new THREE.Mesh(new THREE.PlaneGeometry(5,5), new THREE.ShaderMaterial({
    extensions: { derivatives: true }, transparent: true, depthWrite: false,
    uniforms: { gridColor: {value: new THREE.Color()} },
    vertexShader: 'varying vec2 p; void main(){ p=position.xy; gl_Position=projectionMatrix*modelViewMatrix*vec4(position,1.); }',
    fragmentShader: `
      varying vec2 p;
      uniform vec3 gridColor;
      float lines(vec2 x) {
        vec2 d=abs(fract(x-.5)-.5)/max(fwidth(x),vec2(.0001));
        return 1.-min(min(d.x,d.y),1.);
      }
      void main() {
        float a = (.135*lines(p*20.)+.12*lines(p*4.))*(1.-smoothstep(.19,1.22,length(p)));
        gl_FragColor=vec4(gridColor,a);
      }`
  }));
  grid.rotation.x = -Math.PI/2;
  grid.position.y = -.001;
  grid.visible = $('gridView').getAttribute('aria-pressed') === 'true';
  scene.add(grid);

  function applyTheme() {
    const dark = document.documentElement.dataset.theme === 'dark';
    grid.material.uniforms.gridColor.value.setHex(dark ? 0x96b2ca : 0x536f80);
    shadow.material.color.setHex(dark ? 0x060606 : 0xffffff);
    changed();
  }
  document.addEventListener('rebot-theme', applyTheme);

  // Show the front of the wrist camera as well as the arm in the initial pose.
  const views = {iso:[1.22,.13], front:[0,.015], side:[Math.PI/2,.015], top:[0,Math.PI/2-.0001]};
  const target = new THREE.Vector3(.10,.25,0);
  let [azimuth, elevation] = views.iso;
  let distance = 1.55, dirty = true, autoFrame = true, currentView = 'iso';
  let arm = null, attachment = null, displayLens = null, pose = null, travel = null;
  const changed = () => { dirty = true; };
  applyTheme();
  function positionCamera() {
    const radius = distance * Math.cos(elevation);
    camera.position.set(target.x + radius*Math.sin(azimuth), target.y + distance*Math.sin(elevation),
      target.z + radius*Math.cos(azimuth));
    camera.lookAt(target);
    camera.updateMatrixWorld();
    document.querySelectorAll('[data-view]').forEach(b => b.setAttribute('aria-pressed', String(currentView === b.dataset.view)));
    changed();
  }
  function aimAtWrist(reorient) {
    const wrist = arm.links.gripper_end;
    wrist.updateWorldMatrix(true, false);
    // With no camera mounted, look across both pads so closure is visible.
    // Leave room for the camera body and lenses in the mounted view.
    if (displayLens) target.set(-.06, 0, .025);
    else target.set(-.043, 0, .01);
    target.applyMatrix4(wrist.matrixWorld);
    if (reorient) {
      const dir = displayLens ? new THREE.Vector3(1, -.64, .37) : new THREE.Vector3(.32, -.115, 1);
      dir.transformDirection(wrist.matrixWorld);
      azimuth = Math.atan2(dir.x,dir.z);
      elevation = Math.min(1.5,Math.max(-.08,Math.asin(dir.y)));
      distance = .39 * Math.max(1, 1.05/camera.aspect);
    }
    if (reorient) positionCamera();
    else {
      // The viewing direction remains fixed while the wrist translates.
      camera.position.set(0,0,distance).applyQuaternion(camera.quaternion).add(target);
    }
  }
  function fit() {
    autoFrame = true;
    if (arm && currentView === 'wrist') return aimAtWrist(true);
    if (arm) {
      base.updateMatrixWorld(true);
      const box = new THREE.Box3().setFromObject(base);
      if (!box.isEmpty()) {
        box.getCenter(target);
        // Frame the visual extents once. Never chase the hand with the display camera.
        positionCamera();
        const up = new THREE.Vector3().setFromMatrixColumn(camera.matrixWorld,1);
        const right = new THREE.Vector3().setFromMatrixColumn(camera.matrixWorld,0);
        const back = new THREE.Vector3().setFromMatrixColumn(camera.matrixWorld,2);
        const slope = Math.tan(camera.fov * Math.PI / 360);
        const p = new THREE.Vector3();
        let required = 0;
        base.traverse(mesh => {
          if (!mesh.isMesh || !mesh.visible) return;
          const g = mesh.geometry;
          if (!g.boundingBox) g.computeBoundingBox();
          const {min, max} = g.boundingBox;
          for (const x of [min.x,max.x]) for (const y of [min.y,max.y]) for (const z of [min.z,max.z]) {
            p.set(x,y,z).applyMatrix4(mesh.matrixWorld).sub(target);
            required = Math.max(required, p.dot(back) + Math.max(
              Math.abs(p.dot(up))/.88, Math.abs(p.dot(right)) / (.82*camera.aspect)) / slope);
          }
        });
        distance = Math.min(3.5, Math.max(.86, required));
      }
    }
    positionCamera();
  }
  function resize() {
    const w = host.clientWidth, h = host.clientHeight;
    if (!w || !h) return;
    camera.aspect = w/h;
    camera.updateProjectionMatrix();
    renderer.setSize(w,h);
    if (autoFrame) fit(); else changed();
  }
  const observer = new ResizeObserver(resize);
  observer.observe(host);
  resize();
  const pointers = new Map();
  const spread = () => {
    const [a,b] = [...pointers.values()];
    return Math.hypot(a.x-b.x,a.y-b.y);
  };
  function zoom(factor) {
    const next = Math.max(.25, Math.min(3.5, distance * factor));
    if (distance === next) return false;
    distance = next;
    autoFrame = false;
    positionCamera();
    return true;
  }
  function rotate(dx,dy) {
    currentView = '';
    azimuth -= dx;
    elevation = Math.max(-.1,Math.min(1.56,elevation+dy));
    autoFrame = false;
    positionCamera();
  }
  host.addEventListener('pointerdown', e => {
    if (e.button !== 0 || pointers.size >= 2) return;
    pointers.set(e.pointerId,{x:e.clientX,y:e.clientY});
    host.setPointerCapture(e.pointerId);
  });
  host.addEventListener('pointermove', e => {
    const prev = pointers.get(e.pointerId);
    if (!prev) return;
    const before = pointers.size === 2 ? spread() : 0;
    pointers.set(e.pointerId,{x:e.clientX,y:e.clientY});
    if (pointers.size === 2) {
      if (before > 3 && spread() > 3) zoom(before / spread());
    } else rotate((e.clientX-prev.x)*.008,(e.clientY-prev.y)*.006);
  });
  for (const type of ['pointerup','pointercancel','lostpointercapture']) {
    host.addEventListener(type, e => pointers.delete(e.pointerId));
  }
  host.addEventListener('wheel', e => {
    if (!e.ctrlKey && zoom(Math.exp(Math.max(-.4, Math.min(.4, e.deltaY*(e.deltaMode ? .025 : .001))))))
      e.preventDefault();
  },{passive:false});
  host.addEventListener('keydown', e => {
    const move = {ArrowLeft:[-.12,0], ArrowRight:[.12,0], ArrowUp:[0,.1], ArrowDown:[0,-.1]}[e.key];
    if (move) { e.preventDefault(); rotate(...move); }
  });
  function preset(name) {
    currentView = name;
    if (views[name]) [azimuth, elevation] = views[name];
    fit();
  }
  document.querySelectorAll('[data-view]').forEach(btn => btn.addEventListener('click', () => preset(btn.dataset.view)));
  $('resetView').onclick = () => preset('iso');
  $('zoomIn').onclick = () => zoom(.83);
  $('zoomOut').onclick = () => zoom(1/.83);
  $('gridView').onclick = () => {
    grid.visible = !grid.visible;
    $('gridView').setAttribute('aria-pressed',String(grid.visible));
    changed();
  };

  const paths = {
    arm:'/assets/description/rs-step/urdf/ReBot_Arm_RS.urdf',
    d435i:'/model/d435i_level.urdf', gemini305:'/model/gemini305_centered.urdf',
    gemini336:'/model/gemini336_level.urdf', gemini2:'/model/gemini2_level.urdf'
  };
  // URDFLoader assigns materials in its mesh callback. Adjust shared colours
  // only once after all parts (including the mimic gear) have arrived.
  function finish(root) {
    const seen = new Set();
    root.traverse(obj => {
      if (!obj.isMesh || seen.has(obj.material)) return;
      const m = obj.material;
      seen.add(m);
      if (!m.name.startsWith('rs_')) return;
      m.color.convertSRGBToLinear();
      const metal = /silver|steel/.test(m.name);
      m.specular.setHex(metal ? 0x656e78 : /motor/.test(m.name) ? 0x434751 : 0x161819);
      m.shininess = metal ? 64 : 36;
    });
  }
  const library = new Map();
  function load(name) {
    if (library.has(name)) return library.get(name);
    const pending = new Promise((resolve,reject) => {
      const manager = new THREE.LoadingManager();
      let root;
      manager.onProgress = (_, count, total) => {
        if (name === 'arm' && !arm) RebotUI.text(status, '加载模型 {0} / {1}', count, total);
      };
      manager.onError = url => reject(new Error('缺少模型资源 ' + url));
      manager.onLoad = () => {
        if (!root) return reject(new Error('模型读取失败'));
        finish(root);
        resolve(root);
      };
      const loader = new URDFLoader(manager);
      loader.packages = {rebot_mount:'/model', twin_camera:'/assets/camera', rebotarm_bringup:'/assets'};
      loader.loadMeshCb = (url, m, done) => new THREE.STLLoader(m).load(url,
        geometry => done(new THREE.Mesh(geometry,null)), undefined, error => done(null,error));
      loader.load(paths[name], r => {root = r;}, undefined, reject);
    }).then(async root => {
      if (name === 'gemini305' && root.links.camera_color_optical_frame) {
        const frame = root.links.camera_color_optical_frame;
        frame.children.filter(c => c.isURDFVisual).forEach(c => {c.visible = false;});
        frame.add(createGemini305Visual(THREE));
      } else if (name === 'd435i' || name === 'gemini2') {
        try { root.userData.basicVisual = !await enhanceWristCamera(THREE,name,root); }
        catch (_) { root.userData.basicVisual = true; }
      }
      return root;
    });
    library.set(name, pending);
    pending.catch(() => library.delete(name));
    return pending;
  }
  function applyPose() {
    if (!arm) return;
    if (pose) pose.forEach((v,i) => arm.setJointValue('joint'+(i+1),v));
    if (travel !== null) {
      arm.setJointValue('gripper_joint1',travel[0]);
      arm.setJointValue('gripper_joint2',travel[1]);
      softKit?.updateContact();
    }
    if (currentView === 'wrist') aimAtWrist(false);
    changed();
  }
  let version = 0, softLoading = null, softKit = null;
  async function show() {
    const request = ++version, soft = $('showSoft').checked;
    const lens = displayLens;
    if (!arm) {
      RebotUI.text(status, '加载模型…');
      try {
        const model = await load('arm');
        if (request !== version) return;
        arm = model;
        base.add(model);
        applyPose();
        if (autoFrame) fit();
      } catch (_) {
        if (request === version) RebotUI.text(status, '模型加载失败，请检查模型资源');
        return;
      }
    }
    let missingTips = false;
    if (soft && !softKit) {
      RebotUI.text(status, '加载柔性夹爪…');
      try {
        softLoading ??= loadSoftGripper(THREE, arm);
        softKit = await softLoading;
      } catch (_) {
        softLoading = null;
        if (request !== version) return;
        missingTips = true;
        $('showStandard').checked = true;
      }
    }
    if (request !== version) return;
    softKit?.setEnabled(soft && !missingTips);
    if (attachment && attachment.userData.lens !== lens) {
      attachment.parent?.remove(attachment);
      attachment = null;
    }
    changed();
    if (autoFrame) fit();
    if (lens && paths[lens] && !attachment) {
      RebotUI.text(status, '加载腕部相机…');
      try {
        const next = await load(lens);
        if (request !== version) return;
        attachment = next;
        attachment.userData.lens = lens;
        arm.links.gripper_end.add(next);
        if (autoFrame) fit();
        changed();
      } catch (_) {
        if (request === version) RebotUI.text(status, '相机模型加载失败');
        return;
      }
    }
    if (request !== version) return;
    RebotUI.text(status, missingTips ? '柔性夹爪加载失败，已显示标准夹爪'
      : attachment?.userData.basicVisual ? '相机简化外观' : '');
  }
  $('modelVariant').addEventListener('change', show);
  show();
  return {
    fit,
    wrist(name) {
      if (name === displayLens) return;
      displayLens = name;
      show();
    },
    sync(joints, opening) {
      let update = false;
      if (joints && (!pose || joints.some((v,i) => Math.abs(v-pose[i]) > .00001))) {
        pose = joints.slice();
        update = true;
      }
      if (opening !== null) {
        const widths = WebcamControl.gripperJointValues(opening);
        if (widths && (!travel || Math.abs(widths[0] - travel[0]) > .000001)) {
          travel = widths;
          update = true;
        }
      }
      if (update) applyPose();
      if (dirty && !document.hidden && host.clientWidth) {
        renderer.render(scene,camera);
        dirty = false;
      }
    }
  };
}
