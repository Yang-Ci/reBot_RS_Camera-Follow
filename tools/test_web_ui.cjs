const test = require('node:test');
const assert = require('node:assert/strict');
const fs = require('node:fs');
const path = require('node:path');
const vm = require('node:vm');
const THREE = require('../web/lib/three-r128.min.js');
const {gripperJointValues} = require('../web/webcam-control.js');

const read = file => fs.readFileSync(path.join(__dirname, '..', file), 'utf8');
const web = file => read('web/' + file);
const urdf = read('assets/robot/description/rs-step/urdf/ReBot_Arm_RS.urdf');
const sides = ['left', 'right'];

// Use the bundled Three.js and STL parser, substituting local files for HTTP.
vm.runInNewContext(web('lib/STLLoader-umd.js'), {THREE});
class LocalLoader extends THREE.STLLoader {
  async loadAsync(url) {
    assert.match(url, /^\/assets\/description\/meshes_rs\/soft_gripper_(left|right)_(mount|finger)\.STL$/);
    const bytes = fs.readFileSync(path.join(__dirname, '../assets/robot', url.slice('/assets/'.length)));
    return this.parse(bytes.buffer.slice(bytes.byteOffset, bytes.byteOffset + bytes.byteLength));
  }
}
const loadSoftGripper = vm.runInNewContext(web('gripper-visual.js') + '\nloadSoftGripper');

test('the standard gripper opens by default and the preview controls live outside the canvas', () => {
  const html = web('index.html');
  const inspector = html.split('<aside ')[1].split('</aside>')[0];
  assert.match(inspector, /<input id="showStandard"[^>]+value="standard" checked>/);
  assert.doesNotMatch(html, /<input id="showSoft"[^>]+checked/);
  assert.match(inspector, /id="gripPreviewValue" type="range"/);
  assert.match(inspector, /<output id="robotSpeed"/);
  assert.doesNotMatch(html, /id="(?:robotMaxVel|webcamCustomSpeed)"/);
});

test('the D435i sample is visual only and yields to webcam, other devices and live state', () => {
  const ui = vm.runInNewContext(web('ui.js') + '\nRebotUI', {document:{documentElement:{dataset:{}}}});
  assert.equal(ui.wristModel(null, {}, false), 'd435i');
  assert.equal(ui.motionPreset({d435i:{configured:{max_vel:.70}}}, null), null);
  assert.equal(ui.wristModel(null, {running:true}, false), null);
  assert.equal(ui.wristModel(null, {preview_running:true}, false), null);
  assert.equal(ui.wristModel(null, {}, true), null);
  for (const online of [false, true]) {
    assert.equal(ui.wristModel('webcam', {}, online), null);
    for (const camera of ['d435i', 'gemini305', 'gemini336', 'gemini2']) {
      assert.equal(ui.wristModel(camera, {}, online), camera);
    }
  }
});

test('only D435i and Gemini 305 use the tuned D435i form values, with no offline fallback', () => {
  const ui = vm.runInNewContext(web('ui.js') + '\nRebotUI', {document:{documentElement:{dataset:{}}}});
  const presets = {
    d435i:{configured:{gain:3.5, gain_x:2.5, max_vel:.70}},
    gemini305:{configured:{gain:2.1, gain_x:2.1, max_vel:.40}},
    presets:{medium:{gain:1.9, gain_x:1.9, max_vel:.25}},
    webcam:{slow:{gain:1.5, gain_x:1.5, max_vel:.10}}
  };
  for (const [camera, profile, key] of [
    ['d435i','d435i','configured'], ['gemini305','d435i','configured'],
    ['gemini2','presets','medium'], ['gemini336','presets','medium'], ['webcam','webcam','slow']
  ]) {
    const choice = ui.motionPreset(presets, camera);
    assert.equal(choice.speed, key);
    assert.equal(choice.settings, presets[profile][key]);
  }
  for (const camera of [null, '', 'unknown']) assert.equal(ui.motionPreset(presets, camera), null);
  assert.equal(ui.motionPreset(null, 'd435i'), null);
  assert.equal(ui.motionPreset({presets:presets.presets}, 'gemini305'), null);
});

// Build only the two slider frames, using the actual STEP joint origins.
function makeArm() {
  const arm = {links:{}, visual:{}};
  for (const [i, side] of sides.entries()) {
    const link = 'gripper_' + side;
    const slider = arm.links[link] = new THREE.Group();
    const joint = new THREE.Group();
    const tag = urdf.split('<joint name="gripper_joint' + (i+1) + '"')[1].split('</joint>')[0];
    const [_, xyz, rpy] = tag.match(/<origin xyz="([^"]+)" rpy="([^"]+)"/);
    joint.origPosition = new THREE.Vector3(...xyz.split(' ').map(Number));
    joint.rotation.set(...rpy.split(' ').map(Number), 'ZYX');
    joint.add(slider);
    const body = urdf.split('<link name="' + link + '">')[1].split('</link>')[0];
    for (const [, name] of body.matchAll(/<visual name="([^"]+)"/g)) {
      const part = arm.visual[name] = new THREE.Group();
      part.name = name;
      slider.add(part);
    }
  }
  setOpening(arm, 45);
  return arm;
}

function setOpening(arm, percent) {
  const travel = gripperJointValues(.0715 * percent / 100);
  for (const [i, side] of sides.entries()) {
    const joint = arm.links['gripper_' + side].parent;
    joint.jointValue = [travel[i]];
    joint.position.set(0, 0, travel[i]).applyQuaternion(joint.quaternion).add(joint.origPosition);
    joint.updateMatrixWorld(true);
  }
}

test('only tips change on the STEP sliders, including repeated switches', async () => {
  const arm = makeArm();
  const kit = await loadSoftGripper({...THREE, STLLoader: LocalLoader}, arm);
  for (const enabled of [true, true, false, false, true]) {
    kit.setEnabled(enabled);
    for (const side of sides) {
      const link = 'gripper_' + side, slider = arm.links[link];
      assert.equal(slider.parent.jointValue[0], gripperJointValues(.0715 * .45)[0]);
      for (const part of ['anodized_silver', 'fastener_steel', 'mount_graphite']) {
        assert.equal(arm.visual['step_' + link + '_' + part].parent, slider);
      }
      for (const part of ['pla_black', 'wordmark_black']) {
        assert.equal(arm.visual['step_' + link + '_' + part].parent, enabled ? null : slider);
      }
      assert.equal(slider.children.filter(item => item.name === 'soft_' + link).length, Number(enabled));
      if (enabled) {
        const mount = slider.getObjectByName('soft_' + link + '_mount');
        assert.equal(mount.geometry.morphAttributes.position, undefined);
        assert.equal(slider.getObjectByName('soft_' + link + '_finger').morphTargetInfluences[0], 0);
      }
    }
  }
});

test('screw centers match the actual STL bores on both cheeks and slider faces', async () => {
  const arm = makeArm();
  const kit = await loadSoftGripper({...THREE, STLLoader: LocalLoader}, arm);
  kit.setEnabled(true);
  const p = new THREE.Vector3(), frame = new THREE.Matrix4();
  for (const side of sides) {
    const link = arm.links['gripper_' + side];
    const part = suffix => link.getObjectByName('soft_gripper_' + side + '_' + suffix);
    const vertices = part('mount').geometry.attributes.position;
    const centers = new Set();
    for (const [kind, count, radius] of [['finger', 6, 1.65], ['base', 4, 3.25]]) {
      const screws = part(kind + '_heads'), shafts = part(kind + '_shafts');
      assert.equal(screws.count, count);
      assert.equal(shafts.count, count);
      assert.equal(screws.parent.scale.x, .001);
      for (let i = 0; i < count; i++) {
        screws.getMatrixAt(i, frame);
        centers.add(p.setFromMatrixPosition(frame).toArray().join(','));
        frame.invert();
        let nearest = Infinity;
        for (let j = 0; j < vertices.count; j++) {
          // Measure the rim in the screw's own seating plane in millimetres.
          p.fromBufferAttribute(vertices, j).multiplyScalar(1000).applyMatrix4(frame);
          if (Math.abs(p.z) < .005) nearest = Math.min(nearest, Math.hypot(p.x,p.y));
        }
        assert.ok(Math.abs(nearest - radius) < .005, side + ' ' + kind + ' ' + i);
      }
    }
    assert.equal(centers.size, 10);
  }
});

test('soft tips and pads meet at zero, separate monotonically and never cross the center', async () => {
  const arm = makeArm();
  const kit = await loadSoftGripper({...THREE, STLLoader: LocalLoader}, arm);
  kit.setEnabled(true);
  const previous = [-1, -1];
  for (let percent = 0; percent <= 100; percent++) {
    setOpening(arm, percent);
    kit.updateContact();
    for (const [i, side] of sides.entries()) {
      const finger = arm.links['gripper_' + side].getObjectByName('soft_gripper_' + side + '_finger');
      assert.equal(finger.material.morphTargets, true);
      const {attributes, morphAttributes} = finger.geometry;
      const open = attributes.position, closed = morphAttributes.position[0];
      const weight = finger.morphTargetInfluences[0], m = finger.matrixWorld.elements;
      if (percent >= 15) assert.equal(weight, 0);
      let nearest = Infinity, tip = Infinity, pad = Infinity;
      for (let v = 0; v < open.count; v++) {
        const x = open.getX(v), y = open.getY(v), z = open.getZ(v);
        const current = z + weight * (closed.getZ(v) - z);
        const distance = (i ? 1 : -1) * (m[1]*x + m[5]*y + m[9]*current + m[13]);
        nearest = Math.min(distance, nearest);
        if (Math.abs(y) > .063) tip = Math.min(tip, distance);
        if (Math.abs(y) < .050) pad = Math.min(pad, distance);
        // Check the entire flat contact surface, not just its nearest vertex.
        const onPad = Math.abs(y) < .05974 && Math.abs(z - .0041595) < 1e-8;
        const onTip = Math.abs(z - .0018595) < 1e-8;
        if (!percent && (onPad || onTip)) assert.ok(Math.abs(distance) < 1e-8);
        const atMount = (i ? -y : y) >= .012 && z >= .0074;
        if (!percent && (atMount || z >= .017)) assert.equal(current, z);
      }
      if (!percent) {
        assert.ok(Math.abs(tip) < 1e-8 && Math.abs(pad) < 1e-8, side + ' contact');
      }
      assert.ok(nearest >= -1e-8 && nearest > previous[i], side + ' at ' + percent + '%');
      previous[i] = nearest;
    }
  }
  setOpening(arm, 0);
  kit.setEnabled(false);
  kit.setEnabled(true);
  assert.equal(arm.links.gripper_left.getObjectByName('soft_gripper_left_finger').morphTargetInfluences[0], 1);
});

test('a missing mesh leaves the complete standard pair in place', async () => {
  class MissingPart extends LocalLoader {
    async loadAsync(url) {
      if (url.endsWith('right_finger.STL')) throw Error('missing finger');
      return super.loadAsync(url);
    }
  }
  const arm = makeArm();
  await assert.rejects(loadSoftGripper({...THREE, STLLoader:MissingPart}, arm), /missing finger/);
  for (const visual of Object.values(arm.visual)) assert.ok(visual.parent);
});

test('English covers the console, including labels, limits and composed feedback', () => {
  const html = web('index.html');
  const translate = vm.runInNewContext(web('english.js') + '\nrebotEnglish');
  const labels = html.replace(/<[^>]+>/g, '\n').split('\n').map(line => line.trim());
  for (const [, value] of html.matchAll(/(?:aria-label|title|alt|placeholder)="([^"]+)"/g)) labels.push(value);
  labels.push('模型预览 · D435i', 'J6 实测行程无效', '实际反馈 · 缺少零位修正，模型未更新', '温度预警 · J3 65.3°C');
  for (const label of labels) assert.doesNotMatch(translate(label), /[\u3400-\u9fff]/, label);
});

test('preferences preserve user-supplied names and tolerate unavailable storage', () => {
  const root = {dataset:{}};
  const localStorage = {getItem: key => key === 'rebot_theme' ? 'dark' : 'en'};
  const source = web('english.js') + '\n' + web('ui.js') + '\nRebotUI';
  const ui = vm.runInNewContext(source, {document:{documentElement:root}, localStorage});
  assert.equal(root.dataset.theme, 'dark');
  assert.equal(ui.t('J6 模型软限位 {0}° 至 {1}°', -169.9, 169.9), 'J6 model soft limits · -169.9° to 169.9°');
  assert.equal(ui.t('{0}', '桌面工位 01'), '桌面工位 01');
  localStorage.getItem = () => {throw Error('private browser');};
  vm.runInNewContext(source, {document:{documentElement:root}, localStorage});
  assert.equal(root.dataset.theme, 'light');
  assert.equal(root.lang, 'zh-CN');
});
