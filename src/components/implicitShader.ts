import {
  BackSide, BoxGeometry, Color, Data3DTexture, FloatType, GLSL3, LinearFilter, Matrix4, Mesh,
  RedFormat, RGBAFormat, ShaderMaterial, Vector3, type PerspectiveCamera, type Plane, type Raycaster, type WebGLRenderer,
} from 'three'
import { createImplicitEvaluator, tpmsGradientFloor, tpmsTypes, type ImplicitField, type ImplicitSettings } from '../solver3d/implicitSdf'

export type ImplicitColorMode = 'titanium' | 'stress'
export const implicitStressPalette = ['#182840', '#127ba8', '#3cc39c', '#f4d568', '#f86b60'].map(value => new Color(value))
const marchSteps = 384
const hitEpsilon = (field: ImplicitField, settings: ImplicitSettings) =>
  Math.min(settings.minWallMm * 0.025, Math.max(...field.size) * 0.000045)

const vertexShader = `
out vec3 worldPoint;
void main() {
  vec4 world = modelMatrix * vec4(position, 1.0);
  worldPoint = world.xyz;
  gl_Position = projectionMatrix * viewMatrix * world;
}
`

// The scalar composition and analytical derivatives mirror implicitSdf.ts.
const fragmentShader = `
precision highp sampler3D;
in vec3 worldPoint;
out vec4 fragColor;
#define gl_FragColor fragColor
uniform highp sampler3D fieldTexture;
uniform highp sampler3D voidTexture;
uniform vec3 domainSize;
uniform vec3 sectionMax;
uniform mat4 worldToClip;
uniform float cameraNear;
uniform float wave;
uniform float cellSizeMm;
uniform float minWall;
uniform float maxWall;
uniform float shellMm;
uniform float blendMm;
uniform float epsilon;
uniform int lattice;
uniform int driver;
uniform bool hybrid;
uniform bool hasSolid;
uniform bool hasVoid;
uniform bool colorByStress;
uniform vec3 stressPalette[5];

float sdBox(vec3 p) {
  vec3 q = max(-p, p - domainSize);
  return length(max(q, 0.0)) + min(max(q.x, max(q.y, q.z)), 0.0);
}

float smin(float a, float b, float k) {
  float h = k > 0.0 ? max(k - abs(a - b), 0.0) / k : 0.0;
  return min(a, b) - 0.25 * k * h * h;
}

float smax(float a, float b, float k) {
  return -smin(-a, -b, k);
}

vec4 tpms(vec3 p) {
  vec3 s = sin(p);
  vec3 c = cos(p);
  if (lattice == 0) {
    return vec4(dot(s, c.yzx), c * c.yzx - s.zxy * s);
  }
  if (lattice == 1) {
    return vec4(c.x + c.y + c.z, -s);
  }
  if (lattice == 2) {
    return vec4(s.x * s.y * s.z + dot(s, c.yzx * c.zxy),
      c * (s.yzx * s.zxy + c.yzx * c.zxy) - s * (s.yzx * c.zxy + c.yzx * s.zxy));
  }
  vec3 s2 = 2.0 * s * c;
  vec3 c2 = c * c - s * s;
  return vec4(0.5 * (dot(s2, c.yzx * s.zxy) - dot(c2, c2.yzx)) + 0.15,
    0.5 * (2.0 * c2 * c.yzx * s.zxy + s2.yzx * c.zxy * c - s2.zxy * s * s.yzx) + s2 * (c2.yzx + c2.zxy));
}

float sceneSdf(vec3 p) {
  vec3 uvw = p / domainSize;
  vec4 field = texture(fieldTexture, uvw);
  vec4 raw = tpms(p * wave);
  float grade = driver == 0 ? field.r : driver == 1 ? field.g : 0.5;
  float phi = abs(raw.x) / (wave * max(length(raw.yzw), ${tpmsGradientFloor})) - 0.5 * mix(minWall, maxWall, grade);
  float domain = sdBox(p);
  if (hybrid || shellMm > 0.0) {
    float envelope = hybrid ? field.a : domain;
    float skin = shellMm > 0.0 ? shellMm : minWall;
    phi = smin(phi, -envelope - skin, blendMm);
    if (hybrid) phi = max(phi, envelope);
  }
  if (hasSolid) phi = smin(phi, field.b, blendMm);
  if (hasVoid) phi = smax(phi, -texture(voidTexture, uvw).r, blendMm);
  return max(domain, phi);
}

vec3 calcNormal(vec3 p) {
  const vec3 a = vec3(1.0, -1.0, -1.0);
  const vec3 b = vec3(-1.0, -1.0, 1.0);
  const vec3 c = vec3(-1.0, 1.0, -1.0);
  const vec3 d = vec3(1.0, 1.0, 1.0);
  float e = 2.0 * epsilon;
  return normalize(a * sceneSdf(p + e * a) + b * sceneSdf(p + e * b)
    + c * sceneSdf(p + e * c) + d * sceneSdf(p + e * d));
}

float ambientOcclusion(vec3 p, vec3 normal) {
  float occlusion = 0.0;
  float weight = 1.0;
  float stride = min(0.075 * cellSizeMm, 0.55 * maxWall);
  for (int i = 1; i <= 5; ++i) {
    float distance = stride * float(i);
    vec3 q = p + normal * distance;
    vec3 overflow = q - sectionMax;
    float phi = max(sceneSdf(q), max(overflow.x, max(overflow.y, overflow.z)));
    occlusion += weight * max(distance - phi, 0.0) / distance;
    weight *= 0.72;
  }
  return clamp(1.0 - 0.34 * occlusion, 0.18, 1.0);
}

vec3 lightSurface(vec3 n, vec3 v, vec3 base, vec3 l, vec3 light, float roughness) {
  float diffuse = max(dot(n, l), 0.0);
  float highlight = pow(max(dot(n, normalize(l + v)), 0.0), roughness);
  return light * (base * (0.38 * diffuse) + mix(0.2 * base, base, 0.65) * highlight * diffuse);
}

void main() {
  if (any(lessThanEqual(sectionMax, vec3(0.0)))) discard;
  vec3 ray = normalize(worldPoint - cameraPosition);
  vec3 origin = cameraPosition;
  vec3 grazing = step(abs(ray), vec3(1e-8));
  if (any(greaterThan(grazing * max(-origin, origin - sectionMax), vec3(0.0)))) discard;
  vec3 safeRay = mix(ray, vec3(1e-8), grazing);
  vec3 t0 = -origin / safeRay;
  vec3 t1 = (sectionMax - origin) / safeRay;
  vec3 enters = mix(min(t0, t1), vec3(-1e15), grazing);
  vec3 leaves = mix(max(t0, t1), vec3(1e15), grazing);
  float enter = max(enters.x, max(enters.y, enters.z));
  float leave = min(leaves.x, min(leaves.y, leaves.z));
  float nearPlane = cameraNear / max(1e-8, -(viewMatrix * vec4(ray, 0.0)).z);
  float t = max(enter, nearPlane);
  if (leave < t) discard;

  float phi = sceneSdf(origin + ray * t);
  bool boundary = enter >= nearPlane && phi <= epsilon;
  vec3 faceNormal = vec3(0.0);
  if (boundary) {
    int axis = enters.x == enter ? 0 : enters.y == enter ? 1 : 2;
    faceNormal[axis] = -sign(ray[axis]);
  } else {
    float maxStep = min(cellSizeMm / 10.0, 1.25 * minWall);
    bool hit = abs(phi) <= epsilon;
    for (int i = 0; i < ${marchSteps}; ++i) {
      if (hit || t >= leave) break;
      float next = min(leave, t + clamp(0.55 * abs(phi), 0.5 * epsilon, maxStep));
      float nextPhi = sceneSdf(origin + next * ray);
      if ((phi < 0.0) != (nextPhi < 0.0)) {
        float lo = t;
        float hi = next;
        for (int j = 0; j < 6; ++j) {
          float mid = 0.5 * (lo + hi);
          if ((sceneSdf(origin + mid * ray) < 0.0) == (phi < 0.0)) lo = mid;
          else hi = mid;
        }
        t = 0.5 * (lo + hi);
        hit = true;
        break;
      }
      t = next;
      phi = nextPhi;
      hit = abs(phi) <= epsilon;
    }
    if (t >= leave && phi < 0.0) {
      boundary = true;
      int axis = leaves.x == leave ? 0 : leaves.y == leave ? 1 : 2;
      faceNormal[axis] = sign(ray[axis]);
    } else if (!hit) discard;
  }

  vec3 p = origin + t * ray;
  bool cut = boundary && dot(faceNormal, domainSize - sectionMax) > 0.0;
  vec3 n = boundary ? faceNormal : calcNormal(p);
  if (dot(n, ray) > 0.0) n = -n;
  vec3 base = vec3(0.35, 0.43, 0.52);
  if (colorByStress) {
    float stress = clamp(texture(fieldTexture, p / domainSize).g, 0.0, 1.0) * 4.0;
    int band = min(3, int(floor(stress)));
    base = mix(stressPalette[band], stressPalette[band + 1], stress - float(band));
  }
  float ao = cut ? 1.0 : ambientOcclusion(p, n);
  vec3 v = -ray;
  vec3 lit = base * (0.42 + 0.22 * n.y);
  lit += lightSurface(n, v, base, normalize(vec3(0.65, 0.95, 0.48)), vec3(2.9, 2.7, 2.5), 34.0);
  lit += lightSurface(n, v, base, normalize(vec3(-0.8, 0.24, 0.75)), vec3(0.95, 1.25, 1.58), 20.0);
  lit += lightSurface(n, v, base, normalize(vec3(-0.25, 0.5, -1.0)), vec3(0.75, 1.52, 1.8), 24.0);
  if (cut) lit = mix(lit, base * vec3(1.64, 1.44, 1.15), 0.76);
  vec4 clip = worldToClip * vec4(p, 1.0);
  gl_FragDepth = 0.5 + 0.5 * clip.z / clip.w;
  fragColor = vec4(lit * ao, 1.0);
  #include <tonemapping_fragment>
  #include <colorspace_fragment>
}
`

export function canRaymarchImplicit(renderer: WebGLRenderer, field: ImplicitField) {
  const gl = renderer.getContext()
  if (!('texImage3D' in gl) || typeof gl.texImage3D !== 'function') return false
  const limit = gl.getParameter(gl.MAX_3D_TEXTURE_SIZE) as number
  return field.dimensions.every(count => count <= limit)
}

export function makeImplicitPicker(field: ImplicitField, settings: ImplicitSettings, planes: Plane[]) {
  const evaluate = createImplicitEvaluator(field, settings)
  const epsilon = hitEpsilon(field, settings)
  const maxStep = Math.min(settings.cellSizeMm / 10, 1.25 * settings.minWallMm)
  const point = new Vector3()
  return ({ ray, near, far }: Raycaster) => {
    let enter = -Infinity, leave = far
    for (let axis = 0; axis < 3; axis++) {
      const end = planes.find(plane => plane.normal.getComponent(axis) < 0)?.constant ?? field.size[axis]
      const start = ray.origin.getComponent(axis), direction = ray.direction.getComponent(axis)
      if (end <= 0) return
      if (Math.abs(direction) <= 1e-8) {
        if (start < 0 || start > end) return
        continue
      }
      const a = -start / direction, b = (end - start) / direction
      enter = Math.max(enter, Math.min(a, b))
      leave = Math.min(leave, Math.max(a, b))
    }
    let distance = Math.max(near, enter)
    if (distance > leave) return
    function sdf(at: number) {
      ray.at(at, point)
      return evaluate(point.x, point.y, point.z)
    }
    let phi = sdf(distance)
    if (enter >= near && phi <= epsilon) return { distance, point: point.clone() }
    for (let i = 0; i <= marchSteps; i++) {
      if (Math.abs(phi) <= epsilon || (distance === leave && leave < far && phi < 0)) return { distance, point: point.clone() }
      if (distance >= leave) return
      const next = Math.min(leave, distance + Math.min(maxStep, Math.max(0.5 * epsilon, 0.55 * Math.abs(phi))))
      const following = sdf(next)
      if ((phi < 0) !== (following < 0)) {
        let lo = distance, hi = next
        for (let j = 0; j < 6; j++) {
          const mid = (lo + hi) / 2
          if ((sdf(mid) < 0) === (phi < 0)) lo = mid
          else hi = mid
        }
        const hit = (lo + hi) / 2
        return { distance: hit, point: ray.at(hit, point).clone() }
      }
      distance = next
      phi = following
    }
  }
}

function fieldTexture(data: Float32Array, dimensions: ImplicitField['dimensions'], red = false) {
  const texture = new Data3DTexture(data, ...dimensions)
  texture.format = red ? RedFormat : RGBAFormat
  texture.type = FloatType
  texture.internalFormat = red ? 'R16F' : 'RGBA16F'
  texture.minFilter = texture.magFilter = LinearFilter
  texture.needsUpdate = true
  return texture
}

export function makeImplicitRaymarch(field: ImplicitField, planes: Plane[]) {
  const size = new Vector3(...field.size)
  const texture = fieldTexture(field.rgba, field.dimensions)
  const cutouts = field.voidSdf && fieldTexture(field.voidSdf, field.dimensions, true)
  const uniforms = {
    fieldTexture: { value: texture }, voidTexture: { value: cutouts ?? texture },
    domainSize: { value: size }, sectionMax: { value: size.clone() }, worldToClip: { value: new Matrix4() },
    cameraNear: { value: 0 }, wave: { value: 0 }, cellSizeMm: { value: 0 }, minWall: { value: 0 }, maxWall: { value: 0 },
    shellMm: { value: 0 }, blendMm: { value: 0 }, epsilon: { value: 0 }, lattice: { value: 0 }, driver: { value: 0 },
    hybrid: { value: false }, hasSolid: { value: field.hasSolid }, hasVoid: { value: !!cutouts },
    colorByStress: { value: false }, stressPalette: { value: implicitStressPalette },
  }
  const material = new ShaderMaterial({ glslVersion: GLSL3, vertexShader, fragmentShader, uniforms, side: BackSide })
  material.addEventListener('dispose', () => {
    texture.dispose()
    cutouts?.dispose()
  })
  const geometry = new BoxGeometry(...field.size)
  geometry.translate(size.x / 2, size.y / 2, size.z / 2)
  const mesh = new Mesh(geometry, material)
  // The proxy has no surface of its own. Picking uses the same CPU scalar field.
  mesh.raycast = () => {}
  mesh.onBeforeRender = (_renderer, _scene, camera) => {
    const max = uniforms.sectionMax.value.copy(size)
    for (const plane of planes) {
      const axis = plane.normal.x ? 0 : plane.normal.y ? 1 : 2
      max.setComponent(axis, plane.constant)
    }
    uniforms.worldToClip.value.multiplyMatrices(camera.projectionMatrix, camera.matrixWorldInverse)
    uniforms.cameraNear.value = (camera as PerspectiveCamera).near
    material.uniformsNeedUpdate = true
  }
  return { mesh, update(settings: ImplicitSettings, color: ImplicitColorMode) {
    uniforms.wave.value = 2 * Math.PI / settings.cellSizeMm
    uniforms.cellSizeMm.value = settings.cellSizeMm
    uniforms.minWall.value = settings.minWallMm
    uniforms.maxWall.value = settings.maxWallMm
    uniforms.shellMm.value = settings.shellThicknessMm
    uniforms.blendMm.value = settings.blendMm
    uniforms.epsilon.value = hitEpsilon(field, settings)
    uniforms.lattice.value = tpmsTypes.indexOf(settings.lattice)
    uniforms.driver.value = settings.driver === 'density' ? 0 : settings.driver === 'stress' ? 1 : 2
    uniforms.hybrid.value = settings.composition === 'hybridCore'
    uniforms.colorByStress.value = color === 'stress'
  } }
}
