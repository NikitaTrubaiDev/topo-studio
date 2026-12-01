import {
  BackSide, BoxGeometry, Color, Data3DTexture, FloatType, GLSL3, Matrix4, Mesh,
  RedFormat, RGBAFormat, ShaderMaterial, Vector3, Vector4, type PerspectiveCamera, type Plane, type Raycaster, type WebGLRenderer,
} from 'three'
import { createImplicitEvaluator, implicitSkinThickness, isSolidImplicit, tpmsCurvature, tpmsGradientFloor, tpmsTypes, type ImplicitField, type ImplicitSettings } from '../solver3d/implicitSdf'

export type ImplicitColorMode = 'titanium' | 'bone' | 'stress'
export const implicitStressPalette = ['#182840', '#127ba8', '#3cc39c', '#f4d568', '#f86b60'].map(value => new Color(value))
const marchSteps = 768
const analyticalCapacity = 16
const hitEpsilon = (field: ImplicitField, settings: ImplicitSettings) =>
  Math.min(isSolidImplicit(settings.style) ? Infinity : settings.minWallMm * 0.025,
    Math.max(...field.size) * 0.000045, field.analyticalFeatures?.length ? 0.002 : Infinity)

const vertexShader = `
out vec3 worldPoint;
void main() {
  vec4 world = modelMatrix * vec4(position, 1.0);
  worldPoint = world.xyz;
  gl_Position = projectionMatrix * viewMatrix * world;
  // The back face only launches rays. Keep it drawable when a material
  // surface falls before the far plane but the back face falls beyond it.
  gl_Position.z = min(gl_Position.z, gl_Position.w);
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
uniform vec3 fieldDimensions;
uniform vec3 domainSize;
uniform vec3 sectionMax;
uniform mat4 worldToClip;
uniform float cameraNear;
uniform float cameraFar;
uniform float wave;
uniform float curvature;
uniform vec3 gradeSlopes;
uniform vec3 solidSlopes;
uniform vec3 topologySlopes;
uniform vec3 voidSlopes;
uniform float cellSizeMm;
uniform float minWall;
uniform float maxWall;
uniform float skinMm;
uniform float blendMm;
uniform float epsilon;
uniform int lattice;
uniform int driver;
uniform bool usesTopology;
uniform bool hasSolid;
uniform bool hasVoid;
uniform bool colorByStress;
uniform bool organicBionic;
uniform bool boneFinish;
uniform float organicPitch;
uniform vec3 stressPalette[5];
uniform int featureCount;
uniform vec4 featureA[${analyticalCapacity}];
uniform vec4 featureB[${analyticalCapacity}];

float sdBox(vec3 p, vec3 lo, vec3 hi) {
  vec3 q = max(lo - p, p - hi);
  return length(max(q, 0.0)) + min(max(q.x, max(q.y, q.z)), 0.0);
}

float sdCylinder(vec3 p, int axis, vec2 dimensions) {
  vec2 section = axis == 0 ? p.yz : axis == 1 ? p.xz : p.xy;
  float height = axis == 0 ? p.x : axis == 1 ? p.y : p.z;
  vec2 q = vec2(length(section), abs(height)) - dimensions;
  return length(max(q, 0.0)) + min(max(q.x, q.y), 0.0);
}

vec2 analyticalDistances(vec3 p) {
  vec2 distance = vec2(1e20);
  for (int i = 0; i < ${analyticalCapacity} && i < featureCount; ++i) {
    vec4 a = featureA[i], b = featureB[i];
    int kind = int(abs(a.w));
    float phi = kind == 4 ? sdBox(p, a.xyz, b.xyz) : sdCylinder(p - a.xyz, kind - 1, b.xy);
    if (a.w > 0.0) distance.x = min(distance.x, phi);
    else distance.y = min(distance.y, phi);
  }
  return distance;
}

float smin(float a, float b, float k) {
  float h = k > 0.0 ? max(k - abs(a - b), 0.0) / k : 0.0;
  return min(a, b) - 0.25 * k * h * h;
}

float smax(float a, float b, float k) {
  return -smin(-a, -b, k);
}

float composeAnalytical(vec3 p, float phi) {
  vec2 distance = analyticalDistances(p);
  return max(smin(phi, distance.x, blendMm), -distance.y);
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

vec4 implicitRaw(vec3 p) {
  return organicBionic ? vec4(0.0) : tpms(p * wave);
}

struct FieldTaps {
  ivec3 lo;
  ivec3 hi;
  vec3 fraction;
};

FieldTaps fieldTaps(vec3 p) {
  vec3 last = fieldDimensions - 1.0;
  vec3 at = clamp(p * fieldDimensions / domainSize - 0.5, vec3(0.0), last);
  ivec3 lo = ivec3(at);
  return FieldTaps(lo, min(lo + 1, ivec3(last)), at - vec3(lo));
}

// Some drivers quantize the hardware filter weights. Interpolate the same
// half-float texels as the CPU so the samples obey the same slope bounds.
vec4 sampleField(highp sampler3D textureData, FieldTaps taps) {
  ivec3 lo = taps.lo, hi = taps.hi;
  vec3 f = taps.fraction;
  vec4 a = mix(texelFetch(textureData, lo, 0), texelFetch(textureData, ivec3(hi.x, lo.yz), 0), f.x);
  vec4 b = mix(texelFetch(textureData, ivec3(lo.x, hi.y, lo.z), 0), texelFetch(textureData, ivec3(hi.xy, lo.z), 0), f.x);
  vec4 c = mix(texelFetch(textureData, ivec3(lo.xy, hi.z), 0), texelFetch(textureData, ivec3(hi.x, lo.y, hi.z), 0), f.x);
  vec4 d = mix(texelFetch(textureData, ivec3(lo.x, hi.yz), 0), texelFetch(textureData, hi, 0), f.x);
  return mix(mix(a, b, f.y), mix(c, d, f.y), f.z);
}

float materialSdf(vec3 p, float domain, vec4 raw, out float distance, out float norm, out vec3 caps) {
  FieldTaps taps = fieldTaps(p);
  vec4 field = (organicBionic || driver != 2 || usesTopology || hasSolid) ? sampleField(fieldTexture, taps) : vec4(0.0);
  float cutout = hasVoid ? -sampleField(voidTexture, taps).r : 0.0;
  caps = vec3(field.a, cutout, field.b);
  distance = 0.0;
  norm = 1.0;
  float phi = field.a;
  if (!organicBionic) {
    float grade = driver == 0 ? field.r : driver == 1 ? field.g : 0.5;
    norm = max(length(raw.yzw), ${tpmsGradientFloor});
    distance = abs(raw.x) / (wave * norm);
    phi = distance - 0.5 * mix(minWall, maxWall, grade);
    if (skinMm > 0.0) phi = smin(phi, -(usesTopology ? max(field.a, domain) : domain) - skinMm, blendMm);
    if (usesTopology) phi = max(phi, field.a);
  }
  if (hasSolid) phi = smin(phi, field.b, blendMm);
  phi = composeAnalytical(p, phi);
  if (hasVoid) phi = organicBionic ? max(phi, cutout) : smax(phi, cutout, blendMm);
  return phi;
}

float sceneSdf(vec3 p) {
  float domain = sdBox(p, vec3(0.0), domainSize);
  float distance, norm;
  vec3 caps;
  return max(domain, materialSdf(p, domain, implicitRaw(p), distance, norm, caps));
}

float boxInterior(vec3 p) {
  vec3 box = max(-p, p - domainSize);
  return max(box.x, max(box.y, box.z));
}

float refineMaterial(vec3 p) {
  float distance, norm;
  vec3 caps;
  return materialSdf(p, boxInterior(p), implicitRaw(p), distance, norm, caps);
}

vec3 calcNormal(vec3 p) {
  const vec3 a = vec3(1.0, -1.0, -1.0);
  const vec3 b = vec3(-1.0, -1.0, 1.0);
  const vec3 c = vec3(-1.0, 1.0, -1.0);
  const vec3 d = vec3(1.0, 1.0, 1.0);
  vec2 hardware = abs(analyticalDistances(p));
  float e = organicBionic && min(hardware.x, hardware.y) > 0.2 * organicPitch
    ? max(2.0 * epsilon, 0.40 * organicPitch) : 2.0 * epsilon;
  return a * sceneSdf(p + e * a) + b * sceneSdf(p + e * b)
    + c * sceneSdf(p + e * c) + d * sceneSdf(p + e * d);
}

float ambientOcclusion(vec3 p, vec3 normal) {
  float occlusion = 0.0;
  float weight = 1.0;
  float stride = organicBionic ? 1.25 * organicPitch : min(0.075 * cellSizeMm, 0.55 * maxWall);
  for (int i = 1; i <= 5; ++i) {
    float distance = stride * float(i);
    vec3 q = p + normal * distance;
    vec3 overflow = q - sectionMax;
    float phi = max(sceneSdf(q), max(overflow.x, max(overflow.y, overflow.z)));
    occlusion += weight * max(distance - phi, 0.0) / distance;
    weight *= 0.72;
  }
  return clamp(1.0 - (boneFinish ? 0.40 : 0.34) * occlusion, 0.18, 1.0);
}

vec3 lightSurface(vec3 n, vec3 v, vec3 base, vec3 l, vec3 light, float roughness) {
  float diffuse = max(dot(n, l), 0.0);
  float highlight = pow(max(dot(n, normalize(l + v)), 0.0), roughness);
  return light * (base * (0.38 * diffuse) + mix(0.2 * base, base, 0.65) * highlight * diffuse);
}

vec3 boxFaceNormal(vec3 distances, float hit, vec3 ray) {
  if (distances.x == hit) return vec3(sign(ray.x), 0.0, 0.0);
  if (distances.y == hit) return vec3(0.0, sign(ray.y), 0.0);
  return vec3(0.0, 0.0, sign(ray.z));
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
  float viewForward = max(1e-8, -(viewMatrix * vec4(ray, 0.0)).z);
  float nearPlane = cameraNear / viewForward;
  float t = max(enter, nearPlane);
  float end = min(leave, cameraFar / viewForward);
  if (end < t) discard;

  vec3 absRay = abs(ray);
  float gradeSlope = dot(gradeSlopes, absRay);
  float topologySlope = dot(topologySlopes, absRay);
  float voidSlope = dot(voidSlopes, absRay);
  float solidSlope = dot(solidSlopes, absRay);
  float shellSlope = skinMm > 0.0 ? max(absRay.x, max(absRay.y, absRay.z)) : 0.0;
  float otherSlope = max(max(topologySlope, voidSlope), max(shellSlope, solidSlope));
  if (featureCount > 0) otherSlope = max(otherSlope, 1.0);
  bool boundary = false;
  bool hit = false;
  bool priorInside = false;
  float priorT = t;
  vec3 faceNormal = vec3(0.0);
  for (int i = 0; i < ${marchSteps}; ++i) {
    vec3 at = origin + ray * t;
    vec4 raw = implicitRaw(at);
    float distance, norm;
    vec3 caps;
    float phi = materialSdf(at, boxInterior(at), raw, distance, norm, caps);
    bool inside = phi < 0.0;
    // Filtering and shader arithmetic have finite precision. Recover a
    // bracket if quantization moves the sampled value across the zero set.
    if (i > 0 && inside != priorInside) {
      float lo = priorT, hi = t;
      for (int j = 0; j < 6; ++j) {
        float mid = 0.5 * (lo + hi);
        if ((refineMaterial(origin + ray * mid) < 0.0) == priorInside) lo = mid;
        else hi = mid;
      }
      t = 0.5 * (lo + hi);
      hit = true;
      break;
    }
    if (i == 0 && enter >= nearPlane && phi <= 0.0) {
      faceNormal = -boxFaceNormal(enters, enter, ray);
      boundary = hit = true;
      break;
    }
    if (t >= leave && phi <= 0.0) {
      faceNormal = boxFaceNormal(leaves, leave, ray);
      boundary = hit = true;
      break;
    }
    float margin = abs(phi);
    if (margin <= epsilon) { hit = true; break; }
    if (t >= end) break;
    // Same trilinear slope and TPMS Taylor bounds as the CPU picker.
    float clear = margin / max(otherSlope, 1e-20);
    if (!organicBionic) {
      float b = abs(dot(raw.yzw, ray)) + curvature * max(0.0, distance - phi) + gradeSlope * norm;
      float c = margin * norm;
      float twiceA = curvature * (phi > 0.0 ? 1.0 + 2.0 * gradeSlope : 1.0);
      clear = min(clear, 2.0 * c / (b + sqrt(b * b + 2.0 * twiceA * c)));
    }
    if (featureCount == 0 && !organicBionic && usesTopology && phi > 0.0) {
      float clearance = hasSolid ? 0.25 * blendMm : 0.0;
      float outside = (caps.x - clearance) / max(topologySlope, 1e-20);
      float awayFromBoss = hasSolid ? (caps.z - clearance) / max(solidSlope, 1e-20) : 1e30;
      clear = max(clear, min(outside, awayFromBoss));
    }
    if (!organicBionic && hasVoid) clear = max(clear, caps.y / max(voidSlope, 1e-20));
    if (featureCount == 0 && !organicBionic && hasSolid && phi < 0.0) {
      float margin = hasVoid ? 0.25 * blendMm : 0.0;
      float bossStep = (-caps.z - margin) / max(solidSlope, 1e-20);
      float cutStep = hasVoid ? (-caps.y - margin) / max(voidSlope, 1e-20) : 1e30;
      clear = max(clear, min(bossStep, cutStep));
    }
    float next = min(end, t + 0.98 * clear);
    if (next <= t) break;
    priorInside = inside;
    priorT = t;
    t = next;
  }
  if (!hit) discard;

  vec3 p = origin + t * ray;
  bool cut = boundary && dot(faceNormal, domainSize - sectionMax) > 0.0;
  vec3 n = boundary ? faceNormal : calcNormal(p);
  n = dot(n, n) > 0.0 ? normalize(n) : -ray;
  if (dot(n, ray) > 0.0) n = -n;
  vec3 base = boneFinish ? vec3(0.66, 0.52, 0.36) : vec3(0.35, 0.43, 0.52);
  if (colorByStress) {
    float stress = clamp(sampleField(fieldTexture, fieldTaps(p)).g, 0.0, 1.0) * 4.0;
    int band = min(3, int(floor(stress)));
    base = mix(stressPalette[band], stressPalette[band + 1], stress - float(band));
  }
  float ao = cut ? 1.0 : ambientOcclusion(p, n);
  vec3 v = -ray;
  vec3 lit = base * (0.42 + 0.22 * n.y);
  if (boneFinish) {
    lit += base * (0.72 * max(dot(n, normalize(vec3(0.65, 0.95, 0.48))), 0.0)
      + 0.45 * max(dot(n, normalize(vec3(-0.8, 0.24, 0.75))), 0.0));
    lit += 0.16 * lightSurface(n, v, base, normalize(vec3(-0.25, 0.5, -1.0)), vec3(1.0, 0.94, 0.82), 12.0);
  } else {
    lit += lightSurface(n, v, base, normalize(vec3(0.65, 0.95, 0.48)), vec3(2.9, 2.7, 2.5), organicBionic ? 64.0 : 34.0);
    lit += lightSurface(n, v, base, normalize(vec3(-0.8, 0.24, 0.75)), vec3(0.95, 1.25, 1.58), 20.0);
    lit += lightSurface(n, v, base, normalize(vec3(-0.25, 0.5, -1.0)), vec3(0.75, 1.52, 1.8), 24.0);
    if (organicBionic && !colorByStress) lit += vec3(0.09, 0.15, 0.21) * pow(1.0 - max(dot(n, v), 0.0), 3.0);
  }
  if (cut) lit = mix(lit, base * vec3(1.64, 1.44, 1.15), 0.76);
  vec4 clip = worldToClip * vec4(p, 1.0);
  gl_FragDepth = 0.5 + 0.5 * (clip.z / clip.w);
  fragColor = vec4(lit * ao, 1.0);
  #include <tonemapping_fragment>
  #include <colorspace_fragment>
}
`

const textureLimits = new WeakMap<WebGLRenderer, number>()
export function canRaymarchImplicit(renderer: WebGLRenderer, field: ImplicitField) {
  let limit = textureLimits.get(renderer)
  if (limit === undefined) {
    const gl = renderer.getContext()
    limit = 'texImage3D' in gl && typeof gl.texImage3D === 'function' ? gl.getParameter(gl.MAX_3D_TEXTURE_SIZE) as number : 0
    textureLimits.set(renderer, limit)
  }
  return field.dimensions.every(count => count <= limit) && (field.analyticalFeatures?.length ?? 0) <= analyticalCapacity
}

export function makeImplicitPicker(field: ImplicitField, settings: ImplicitSettings, planes: Plane[]) {
  const evaluate = createImplicitEvaluator(field, settings)
  const epsilon = hitEpsilon(field, settings)
  const point = new Vector3()
  const state = { phi: 0, step: 0 }
  return ({ ray, near, far }: Raycaster) => {
    let enter = -Infinity, leave = Infinity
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
    const end = Math.min(leave, far)
    if (distance > end) return
    const sample = evaluate.ray(ray.direction.x, ray.direction.y, ray.direction.z)
    function at(distance: number) {
      ray.at(distance, point)
      sample(point.x, point.y, point.z, state)
      return state.phi < 0
    }
    let priorInside = false, previous = distance
    for (let i = 0; i < marchSteps; i++) {
      const inside = at(distance)
      if (i > 0 && inside !== priorInside) {
        let lo = previous, hi = distance
        for (let j = 0; j < 6; j++) {
          const mid = 0.5 * (lo + hi)
          if (at(mid) === priorInside) lo = mid
          else hi = mid
        }
        const hit = 0.5 * (lo + hi)
        return { distance: hit, point: ray.at(hit, point).clone() }
      }
      if (Math.abs(state.phi) <= epsilon ||
        (state.phi <= 0 && ((i === 0 && enter >= near) || distance === leave))) return { distance, point: point.clone() }
      const next = Math.min(end, distance + state.step)
      if (next <= distance) return
      priorInside = inside
      previous = distance
      distance = next
    }
  }
}

function fieldTexture(data: Float32Array, dimensions: ImplicitField['dimensions'], red = false) {
  const texture = new Data3DTexture(data, ...dimensions)
  texture.format = red ? RedFormat : RGBAFormat
  texture.type = FloatType
  texture.internalFormat = red ? 'R16F' : 'RGBA16F'
  texture.needsUpdate = true
  return texture
}

export function makeImplicitRaymarch(field: ImplicitField, planes: Plane[]) {
  const { dimensions, size: extent } = field
  const size = new Vector3(...extent)
  const texture = fieldTexture(field.rgba, dimensions)
  let cutouts = field.voidSdf && fieldTexture(field.voidSdf, dimensions, true)
  const uniforms = {
    fieldTexture: { value: texture }, voidTexture: { value: cutouts ?? texture },
    domainSize: { value: size }, fieldDimensions: { value: new Vector3(...dimensions) },
    sectionMax: { value: size.clone() }, worldToClip: { value: new Matrix4() },
    cameraNear: { value: 0 }, cameraFar: { value: 0 }, wave: { value: 0 }, cellSizeMm: { value: 0 },
    minWall: { value: 0 }, maxWall: { value: 0 },
    curvature: { value: 0 }, gradeSlopes: { value: new Vector3() }, solidSlopes: { value: new Vector3() },
    topologySlopes: { value: new Vector3() }, voidSlopes: { value: new Vector3() },
    skinMm: { value: 0 }, blendMm: { value: 0 }, epsilon: { value: 0 }, lattice: { value: 0 }, driver: { value: 0 },
    usesTopology: { value: false }, hasSolid: { value: field.hasSolid }, hasVoid: { value: !!cutouts },
    colorByStress: { value: false }, stressPalette: { value: implicitStressPalette },
    organicBionic: { value: false }, boneFinish: { value: false }, organicPitch: { value: 0 },
    featureCount: { value: 0 },
    featureA: { value: Array.from({ length: analyticalCapacity }, () => new Vector4()) },
    featureB: { value: Array.from({ length: analyticalCapacity }, () => new Vector4()) },
  }
  const material = new ShaderMaterial({ glslVersion: GLSL3, vertexShader, fragmentShader, uniforms, side: BackSide })
  material.addEventListener('dispose', () => {
    texture.dispose()
    cutouts?.dispose()
  })
  const geometry = new BoxGeometry(...extent)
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
    uniforms.cameraFar.value = (camera as PerspectiveCamera).far
    material.uniformsNeedUpdate = true
  }
  return {
    mesh,
    matches(next: ImplicitField) {
      return extent.every((mm, axis) => mm === next.size[axis] && dimensions[axis] === next.dimensions[axis])
    },
    update(next: ImplicitField, settings: ImplicitSettings, color: ImplicitColorMode) {
      if (next.rgba !== texture.image.data) {
        texture.image.data = next.rgba
        texture.needsUpdate = true
      }
      if (!next.voidSdf && cutouts) {
        cutouts.dispose()
        cutouts = undefined
      } else if (next.voidSdf && !cutouts) {
        cutouts = fieldTexture(next.voidSdf, next.dimensions, true)
      } else if (next.voidSdf && cutouts && next.voidSdf !== cutouts.image.data) {
        cutouts.image.data = next.voidSdf
        cutouts.needsUpdate = true
      }
      uniforms.voidTexture.value = cutouts ?? texture
      uniforms.hasSolid.value = next.hasSolid
      uniforms.hasVoid.value = !!cutouts
      uniforms.wave.value = 2 * Math.PI / settings.cellSizeMm
      uniforms.curvature.value = tpmsCurvature[settings.lattice] * uniforms.wave.value
      uniforms.cellSizeMm.value = settings.cellSizeMm
      uniforms.minWall.value = settings.minWallMm
      uniforms.maxWall.value = settings.maxWallMm
      const organic = isSolidImplicit(settings.style)
      const features = next.analyticalFeatures ?? []
      if (features.length > analyticalCapacity) throw new RangeError('Analytical feature budget exceeded')
      uniforms.featureCount.value = features.length
      features.forEach((feature, i) => {
        const role = feature.role === 'solid' ? 1 : -1
        if (feature.kind === 'cylinder') {
          uniforms.featureA.value[i].set(...feature.center, role * ('xyz'.indexOf(feature.axis) + 1))
          uniforms.featureB.value[i].set(feature.radius, feature.halfLength, 0, 0)
        } else {
          uniforms.featureA.value[i].set(...feature.min, 4 * role)
          uniforms.featureB.value[i].set(...feature.max, 0)
        }
      })
      uniforms.organicBionic.value = organic
      uniforms.organicPitch.value = Math.min(...next.size.map((span, axis) => span / next.dimensions[axis]))
      uniforms.skinMm.value = organic ? 0 : implicitSkinThickness(settings)
      uniforms.blendMm.value = settings.blendMm
      uniforms.epsilon.value = hitEpsilon(next, settings)
      uniforms.lattice.value = tpmsTypes.indexOf(settings.lattice)
      const usesTopology = organic || settings.composition !== 'gradedLattice'
      const wallRange = 0.5 * (settings.maxWallMm - settings.minWallMm)
      const driver = wallRange === 0 || settings.driver === 'uniform' ? 2 : settings.driver === 'density' ? 0 : 1
      uniforms.driver.value = driver
      uniforms.usesTopology.value = usesTopology
      uniforms.colorByStress.value = color === 'stress'
      uniforms.boneFinish.value = color === 'bone'
      uniforms.gradeSlopes.value.set(...(driver < 2 ? next.slopes[driver] : next.slopes[0])).multiplyScalar(driver < 2 ? wallRange : 0)
      uniforms.solidSlopes.value.set(...next.slopes[2]).multiplyScalar(Number(next.hasSolid))
      uniforms.topologySlopes.value.set(...next.slopes[3]).multiplyScalar(Number(usesTopology))
      uniforms.voidSlopes.value.set(...next.slopes[4])
    },
  }
}
