/* Display-only finger kit for the STEP arm. No device or motion settings. */
function addClosedFingerShape(THREE, geometry, joint) {
  // In the zero-travel frame the faces meet at gripper_end Y = 0. Account
  // for the two opposite joint axes and the small offsets in the STEP URDF.
  const origin = joint.origPosition || joint.position;
  const rotation = joint.origQuaternion || joint.quaternion;
  const normal = new THREE.Vector3(0, 1, 0).applyQuaternion(rotation.clone().invert());
  const closed = geometry.clone();
  const positions = closed.getAttribute('position');
  geometry.computeBoundingBox();
  const {min, max} = geometry.boundingBox;
  // The last 7.5 mm of each pad protrudes 2.3 mm beyond the ribbed face.
  // Follow the 2.5 mm ramp to the tip, retaining its rounded end and grooves.
  const tipStart = Math.max(Math.abs(min.y), Math.abs(max.y)) - .0075;
  const towardMount = Math.abs(min.y) > Math.abs(max.y) ? 1 : -1;
  for (let i = 0; i < positions.count; i++) {
    const x = positions.getX(i), y = positions.getY(i), z = positions.getZ(i);
    const center = -(origin.y + normal.x * x + normal.y * y) / normal.z;
    const ramp = THREE.MathUtils.clamp((tipStart - Math.abs(y)) / .0025, 0, 1);
    const face = Math.min(z, min.z + .0023 * ramp);
    // Near the mount the innermost screw bore starts at Z = 7.41 mm.
    // Fade sooner there to keep all three holes aligned with the bracket.
    const root = THREE.MathUtils.smoothstep(y * towardMount, .002, .012);
    const anchorZ = THREE.MathUtils.lerp(.017, .0072, root);
    const weight = 1 - THREE.MathUtils.smoothstep(z, .005, anchorZ);
    positions.setZ(i, z - (face - center) * weight);
  }
  closed.computeVertexNormals();
  geometry.morphAttributes.position = [positions];
  geometry.morphAttributes.normal = [closed.getAttribute('normal')];
  geometry.computeBoundingBox();
}

// Socket screws are illustrative. Dimensions and hole centers below are in
// the mount's millimetre frame. Share geometry and instance repeated hardware.
function softGripperFasteners(THREE) {
  const steel = new THREE.MeshPhongMaterial({
    color: new THREE.Color(0x939fa8).convertSRGBToLinear(),
    specular: 0x656e78, shininess: 56
  });
  const recessed = new THREE.MeshPhongMaterial({color:0x090d11, specular:0x111518, shininess:25});
  function screw(flush) {
    // A bevelled rim with an actual hexagonal recess, facing local +Z.
    const outline = new THREE.Shape(), socket = new THREE.Path();
    outline.absarc(0, 0, flush ? 3.05 : 2.60, 0, Math.PI * 2, false);
    const radius = flush ? 1.15 : 1.45;
    for (let i = 0; i < 6; i++) {
      const angle = -Math.PI * i / 3;
      const x = radius * Math.cos(angle), y = radius * Math.sin(angle);
      if (i) socket.lineTo(x, y);
      else socket.moveTo(x, y);
    }
    socket.closePath();
    outline.holes.push(socket);
    const bevel = flush ? .04 : .15;
    const head = new THREE.ExtrudeGeometry(outline, {
      depth:flush ? .10 : 2.35, curveSegments:16, bevelSegments:3,
      bevelThickness:bevel, bevelSize:bevel
    }).translate(0, 0, flush ? -.16 : bevel);
    const profile = flush
      ? [[0,-12],[1.45,-12],[1.45,-1.85],[3.09,-.2],[0,-.2]]
      : [[0,-8],[1.3,-8],[1.3,0],[1.8,0],[1.8,1.15],[0,1.15]];
    const shaft = new THREE.LatheGeometry(profile.map(([r, z]) => new THREE.Vector2(r, z)), 24);
    return [[head, steel], [shaft.rotateX(Math.PI/2), recessed]];
  }
  const caps = screw(false), countersunk = screw(true);
  return function attach(kit, side) {
    const sign = side === 'left' ? 1 : -1;
    const hardware = new THREE.Group();
    hardware.name = kit.name + '_hardware';
    hardware.scale.setScalar(.001);
    kit.add(hardware);
    function instances(name, parts, matrices) {
      for (const [geometry, material] of parts) {
        const mesh = new THREE.InstancedMesh(geometry, material, matrices.length);
        mesh.name = kit.name + '_' + name + (material === steel ? '_heads' : '_shafts');
        matrices.forEach((matrix, i) => mesh.setMatrixAt(i, matrix));
        hardware.add(mesh);
      }
    }
    // Both cheeks of each bracket have the same three 3.3 mm bores.
    const finger = [], base = [];
    for (const face of [-1, 1]) {
      for (const [y,z] of [[13.370356,8.7595],[13.370356,28.7595],[-.629644,28.7595]]) {
        finger.push(new THREE.Matrix4().makeRotationY(face * Math.PI/2)
          .setPosition(face * 16.75 - sign * .006966, sign * y, z));
      }
    }
    // Four flush seats face the finger, on the 15 x 10 mm slider interface.
    for (const x of [-7.506966,7.493034]) for (const z of [14.776618,24.776618]) {
      base.push(new THREE.Matrix4().makeRotationX(sign * Math.PI/2)
        .setPosition(sign * x, sign * 16.970356, z));
    }
    instances('finger', caps, finger);
    instances('base', countersunk, base);
  };
}

async function loadSoftGripper(THREE, arm) {
  const loader = new THREE.STLLoader();
  const attachFasteners = softGripperFasteners(THREE);
  const material = (color, shininess) => new THREE.MeshPhongMaterial({
    color: new THREE.Color(color).convertSRGBToLinear(),
    specular: 0x171b1d, shininess
  });
  const materials = {mount: material(0x21272a, 35), finger: material(0x333b3d, 14)};
  materials.finger.morphTargets = materials.finger.morphNormals = true;
  const sides = await Promise.all(['left', 'right'].map(async side => {
    const slider = arm.links['gripper_' + side];
    const rigid = ['pla_black', 'wordmark_black'].map(part => arm.visual['step_gripper_' + side + '_' + part]);
    if (!slider || rigid.some(visual => visual?.parent !== slider)) throw Error('Missing STEP jaw assembly');

    // Both kits use the same 15 x 10 mm bolt pattern. The exported STLs
    // already use metres and the corresponding left/right slider frames.
    const kit = new THREE.Group();
    kit.name = 'soft_gripper_' + side;
    const parts = await Promise.all(['mount', 'finger'].map(async part => {
      const name = kit.name + '_' + part;
      const geometry = await loader.loadAsync('/assets/description/meshes_rs/' + name + '.STL');
      if (part === 'finger') addClosedFingerShape(THREE, geometry, slider.parent);
      const mesh = new THREE.Mesh(geometry, materials[part]);
      mesh.name = name;
      return mesh;
    }));
    kit.add(...parts);
    attachFasteners(kit, side);
    return {slider, rigid, kit, finger: parts[1]};
  }));

  function updateContact() {
    for (const {slider, finger} of sides) {
      // Blend only within the last 7.5 mm of travel. No negative joint travel.
      finger.morphTargetInfluences[0] = 1 - THREE.MathUtils.smoothstep(slider.parent.jointValue[0], 0, .0075);
    }
  }

  // Commit both sides together. Detach inactive tips so auto-framing ignores
  // their bounds. The metal racks, slide blocks, screws and pinion stay put.
  function setEnabled(enabled) {
    for (const {slider, rigid, kit} of sides) {
      if ((kit.parent === slider) === enabled) continue;
      if (enabled) {
        slider.remove(...rigid);
        slider.add(kit);
      } else {
        slider.remove(kit);
        slider.add(...rigid);
      }
    }
    if (enabled) updateContact();
  }
  return {setEnabled, updateContact};
}
