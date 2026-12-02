/* Visual geometry in millimetres, attached to the existing optical frame. */
function createGemini305Visual(THREE) {
  const camera = new THREE.Group();
  camera.name = 'gemini305_visual';
  camera.scale.setScalar(0.001);

  function finish(color, shininess, specular) {
    return new THREE.MeshPhongMaterial({
      color: new THREE.Color(color).convertSRGBToLinear(),
      specular: new THREE.Color(specular).convertSRGBToLinear(),
      shininess,
    });
  }
  const housing = finish(0x829098, 50, 0x474e52);
  const panel = finish(0x172027, 30, 0x303b46);
  const gasket = finish(0x303a40, 24, 0x263038);
  const lensRim = finish(0x627580, 65, 0x607987);
  const lensBarrel = finish(0x090f17, 24, 0x17222d);
  const glass = finish(0x215f83, 115, 0x8cc6ed);
  glass.emissive.setHex(0x10273b).convertSRGBToLinear();

  function roundedPlate(width, height, corner, zBack, zFront, bevel, material) {
    const x = width / 2 - bevel;
    const y = height / 2 - bevel;
    const r = corner - bevel;
    const outline = new THREE.Shape();
    outline.moveTo(-x + r, -y);
    outline.lineTo(x - r, -y);
    outline.quadraticCurveTo(x, -y, x, -y + r);
    outline.lineTo(x, y - r);
    outline.quadraticCurveTo(x, y, x - r, y);
    outline.lineTo(-x + r, y);
    outline.quadraticCurveTo(-x, y, -x, y - r);
    outline.lineTo(-x, -y + r);
    outline.quadraticCurveTo(-x, -y, -x + r, -y);
    const geometry = new THREE.ExtrudeGeometry(outline, {
      depth: zFront - zBack - 2 * bevel,
      bevelSize: bevel, bevelThickness: bevel, bevelSegments: 3, curveSegments: 8,
    });
    const mesh = new THREE.Mesh(geometry, material);
    mesh.position.set(0, -1, zBack + bevel);
    camera.add(mesh);
    return mesh;
  }

  // The positive optical Z axis points out through the front of the camera.
  roundedPlate(42, 42, 4, -22.5, -1.2, 0.85, housing);
  roundedPlate(41.3, 41.3, 3.9, -1.8, -0.35, 0.3, gasket);
  roundedPlate(39, 39, 5.3, -0.8, 0.24, 0.38, panel);

  const rimGeometry = new THREE.CylinderGeometry(5.35, 5.55, 0.62, 32).rotateX(Math.PI / 2);
  const barrelGeometry = new THREE.CylinderGeometry(4.78, 4.78, 0.33, 32).rotateX(Math.PI / 2);
  const glassGeometry = new THREE.SphereGeometry(1, 24, 16).scale(4.03, 4.03, 0.66);
  for (const x of [-9, 9]) {
    const rim = new THREE.Mesh(rimGeometry, lensRim);
    rim.position.set(x, 0, 0.38);
    const barrel = new THREE.Mesh(barrelGeometry, lensBarrel);
    barrel.position.set(x, 0, 0.65);
    const optic = new THREE.Mesh(glassGeometry, glass);
    optic.position.set(x, 0, 0.62);
    camera.add(rim, barrel, optic);
  }

  const port = roundedPlate(8.6, 3.6, 1.4, -0.3, 0.3, 0.12, panel);
  port.rotation.y = Math.PI / 2;
  port.position.set(21, -1, -12.6);
  return camera;
}
