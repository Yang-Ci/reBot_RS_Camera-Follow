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

// Seeed RS camera_link visuals only. Keep the local level mount, optical
// frames and control URDF intact. One cached template per camera shares GPU
// resources across repeated camera and mode switches.
const loadWristVisual = (() => {
  const base = '/assets/description/rs-cameras/';
  const models = new Map(), textures = new Map();
  const finishes = {
    // sRGB, shininess, specular strength
    body: [0xc7ccd1, 36, .26], silver: [0xc7ccd1, 36, .26],
    mask: [0x0d0e11, 78, .06], barrel: [0x212429, 47, .07],
    trim: [0x525961, 48, .25], pupil: [0x05070a, 75, .06],
    glass: [0x173347, 92, .44], projector: [0x30574d, 76, .28],
  };

  // Seeed's textured_obj projection. The mask spans one texture. Each lens
  // has its own centre at the crown apex and its own measured radius.
  function mapOptics(THREE, geometry, part) {
    const v = geometry.attributes.position;
    const uv = new THREE.BufferAttribute(new Float32Array(v.count * 2), 2);
    geometry.computeBoundingBox();
    const {min, max} = geometry.boundingBox;
    if (part === 'mask') {
      for (let i = 0; i < v.count; i++) {
        uv.setXY(i, (v.getX(i) - min.x) / (max.x - min.x), (v.getY(i) - min.y) / (max.y - min.y));
      }
    } else {
      const centres = new Set();
      for (let i = 0; i < v.count; i++) if (v.getZ(i) === max.z) centres.add(v.getX(i));
      const lenses = Array.from(centres, x => ({x, radius: 0}));
      const owners = Array.from({length: v.count}, (_, i) => {
        const lens = lenses.reduce((a, b) => Math.abs(v.getX(i) - a.x) < Math.abs(v.getX(i) - b.x) ? a : b);
        lens.radius = Math.max(lens.radius, Math.abs(v.getY(i)));
        return lens;
      });
      owners.forEach(({x, radius}, i) => uv.setXY(i,
        .5 + (v.getX(i) - x) / (2 * radius), .5 + v.getY(i) / (2 * radius)));
    }
    geometry.setAttribute('uv', uv);
  }

  function texture(THREE, part) {
    if (!['mask', 'glass', 'projector'].includes(part)) return null;
    if (!textures.has(part)) {
      textures.set(part, new THREE.TextureLoader().loadAsync(base + part + '.png').then(map => {
        map.encoding = THREE.sRGBEncoding;
        return map;
      }).catch(() => {
        textures.delete(part);
        return null; // Keep the URDF finish if a texture is unavailable.
      }));
    }
    return textures.get(part);
  }

  async function build(THREE, model) {
    const group = new THREE.Group();
    group.name = model + '_rs_visual';
    const d435 = model === 'd435i';
    group.position.set(d435 ? .0043 : .00519, d435 ? -.0175 : -.025, 0);
    group.rotation.set(Math.PI / 2, 0, Math.PI / 2, 'ZYX');
    const loader = new THREE.STLLoader();
    const parts = ['mask', 'barrel', 'trim', 'pupil', 'glass', 'projector', d435 ? 'body' : 'silver'];
    const meshes = await Promise.all(parts.map(async part => {
      const [geometry, map] = await Promise.all([
        loader.loadAsync(base + model + '_' + part + '.stl'), texture(THREE, part),
      ]);
      if (map) mapOptics(THREE, geometry, part);
      const [rgb, shininess, spec] = finishes[part];
      const material = new THREE.MeshPhongMaterial({
        color: new THREE.Color(map ? 0xffffff : rgb).convertSRGBToLinear(),
        specular: new THREE.Color(spec, spec, spec), shininess, map,
      });
      material.name = 'camera_' + part;
      const mesh = new THREE.Mesh(geometry, material);
      if (part !== 'body') mesh.scale.setScalar(.001);
      return mesh;
    }));
    group.add(...meshes);
    return group;
  }

  return (THREE, model) => {
    if (!models.has(model)) {
      models.set(model, build(THREE, model).catch(error => {
        models.delete(model);
        throw error;
      }));
    }
    return models.get(model);
  };
})();

async function enhanceWristCamera(THREE, model, root) {
  const link = root?.links?.camera_link;
  if (!link || (model !== 'd435i' && model !== 'gemini2')) return false;
  try {
    const template = await loadWristVisual(THREE, model);
    if (link.getObjectByName(template.name)) return true;
    link.add(template.clone());
    for (const child of link.children) {
      if (!child.isURDFVisual) continue;
      if (model === 'd435i') child.visible = false;
      else {
        // The level Gemini 2 URDF already carries the official body mesh.
        child.traverse(part => {
          if (part.isMesh) part.material.color.setHex(0x42454d).convertSRGBToLinear();
        });
      }
    }
    return true;
  } catch (error) {
    console.warn('相机细节加载失败，保留基础模型', error);
    return false;
  }
}
