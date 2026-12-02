import {
  BackSide, BoxGeometry, Color, Data3DTexture, FloatType, FrontSide, GLSL3, MathUtils, Matrix4, Mesh, PlaneGeometry,
  RedFormat, RGBAFormat, ShaderMaterial, Vector2, Vector3, Vector4, type PerspectiveCamera, type Plane, type Raycaster, type WebGLRenderer,
} from 'three'
import { createImplicitEvaluator, implicitSkinThickness, isSolidImplicit, shellInfillWalls, tpmsCurvature, tpmsGradientFloor, tpmsTypes,
  type ImplicitField, type ImplicitSettings } from '../solver3d/implicitSdf'
import { studioLightingGlsl } from './studioLighting'

/** Surface finish of the implicit view. Titanium, bone and stress keep their Phase 15 meaning. */
export type ImplicitColorMode = 'titanium' | 'blastedTitanium' | 'aluminum' | 'bone' | 'stress'
export const implicitColorModes: readonly ImplicitColorMode[] = ['titanium', 'blastedTitanium', 'aluminum', 'bone', 'stress']
/** Draft is used while the camera moves; studio adds soft shadows, 6-tap AO and the full ground shadow. */
export type ImplicitRenderQuality = 'draft' | 'studio'
export const softShadowSteps = 48
/** Draft (orbiting) frames skip the ground shadow trace; only the two contact taps remain. */
export const groundShadowSteps = { draft: 0, studio: 48 } as const
export const implicitStressPalette = ['#182840', '#127ba8', '#3cc39c', '#f4d568', '#f86b60'].map(value => new Color(value))
const marchSteps = 768
const analyticalCapacity = 16
const hitEpsilon = (field: ImplicitField, settings: ImplicitSettings) =>
  Math.min(isSolidImplicit(settings.style) ? Infinity
    : (settings.style === 'shellInfill' ? shellInfillWalls(settings).minWallMm : settings.minWallMm) * 0.025,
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
const fragmentHeader = `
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
uniform bool organicBionic;
uniform bool shellInfill;
uniform float organicPitch;
uniform vec3 stressPalette[5];
uniform int featureCount;
uniform vec4 featureA[${analyticalCapacity}];
uniform vec4 featureB[${analyticalCapacity}];
uniform int finish;
uniform bool studio;
uniform bool softShadows;
uniform float pixelAngle;
`

// Geometry only. Everything in this chunk is covered by the CPU parity tests.
const sdfLibrary = `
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

// Shell + TPMS: passive bosses, analytical solids and bores, voxel cutouts. Monotone in the material.
float infillFinish(float material, vec2 hardware, float boss, float cutout) {
  if (hasSolid) material = smin(material, boss, blendMm);
  material = max(smin(material, hardware.x, blendMm), -hardware.y);
  return hasVoid ? max(material, cutout) : material;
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

// bounds: Shell + TPMS lower (body replaced by the topology) and upper (body replaced by +1e20) bounds.
float materialSdf(vec3 p, float domain, vec4 raw, out float distance, out float norm, out vec3 caps, out vec2 bounds) {
  FieldTaps taps = fieldTaps(p);
  vec4 field = (organicBionic || shellInfill || driver != 2 || usesTopology || hasSolid) ? sampleField(fieldTexture, taps) : vec4(0.0);
  float cutout = hasVoid ? -sampleField(voidTexture, taps).r : 0.0;
  caps = vec3(field.a, cutout, field.b);
  bounds = vec2(0.0);
  distance = 0.0;
  norm = 1.0;
  float phi = field.a;
  if (!organicBionic) {
    float grade = driver == 0 ? field.r : driver == 1 ? field.g : 0.5;
    norm = max(length(raw.yzw), ${tpmsGradientFloor});
    distance = abs(raw.x) / (wave * norm);
    phi = distance - 0.5 * mix(minWall, maxWall, grade);
    if (shellInfill) {
      // Skin of the outer boundary (topology, box, bores, cutouts) filleted onto the stress-graded sheet,
      // inside the topology (createShellInfillEvaluator).
      vec2 hardware = analyticalDistances(p);
      float outer = max(max(field.a, domain), max(-hardware.y, hasVoid ? cutout : -1e20));
      phi = max(field.a, smin(-outer - skinMm, phi, blendMm));
      bounds = vec2(infillFinish(field.a, hardware, field.b, cutout), infillFinish(1e20, hardware, field.b, cutout));
      phi = infillFinish(phi, hardware, field.b, cutout);
    } else {
      if (skinMm > 0.0) phi = smin(phi, -(usesTopology ? max(field.a, domain) : domain) - skinMm, blendMm);
      if (usesTopology) phi = max(phi, field.a);
    }
  }
  if (!shellInfill) {
    if (hasSolid) phi = smin(phi, field.b, blendMm);
    phi = composeAnalytical(p, phi);
    if (hasVoid) phi = organicBionic ? max(phi, cutout) : smax(phi, cutout, blendMm);
  }
  return phi;
}

float sceneSdf(vec3 p) {
  float domain = sdBox(p, vec3(0.0), domainSize);
  float distance, norm;
  vec3 caps;
  vec2 bounds;
  return max(domain, materialSdf(p, domain, implicitRaw(p), distance, norm, caps, bounds));
}

float boxInterior(vec3 p) {
  vec3 box = max(-p, p - domainSize);
  return max(box.x, max(box.y, box.z));
}

float refineMaterial(vec3 p) {
  float distance, norm;
  vec3 caps;
  vec2 bounds;
  return materialSdf(p, boxInterior(p), implicitRaw(p), distance, norm, caps, bounds);
}

vec3 calcNormal(vec3 p) {
  const vec3 a = vec3(1.0, -1.0, -1.0);
  const vec3 b = vec3(-1.0, -1.0, 1.0);
  const vec3 c = vec3(-1.0, 1.0, -1.0);
  const vec3 d = vec3(1.0, 1.0, 1.0);
  vec2 hardware = abs(analyticalDistances(p));
  // Half a texel of the current field hides trilinear facets without smearing fillets.
  float e = organicBionic && min(hardware.x, hardware.y) > 0.2 * organicPitch
    ? max(2.0 * epsilon, 0.5 * organicPitch) : 2.0 * epsilon;
  // Shell + TPMS: only the outer skin face is smoothed this way; lattice sheets keep a sharp normal.
  if (shellInfill && min(hardware.x, hardware.y) > 0.2 * organicPitch && sampleField(fieldTexture, fieldTaps(p)).a > -0.5 * skinMm)
    e = max(e, min(0.5 * organicPitch, 0.25 * skinMm));
  return a * sceneSdf(p + e * a) + b * sceneSdf(p + e * b)
    + c * sceneSdf(p + e * c) + d * sceneSdf(p + e * d);
}

vec3 boxFaceNormal(vec3 distances, float hit, vec3 ray) {
  if (distances.x == hit) return vec3(sign(ray.x), 0.0, 0.0);
  if (distances.y == hit) return vec3(0.0, sign(ray.y), 0.0);
  return vec3(0.0, 0.0, sign(ray.z));
}
`

// Shading runs only after the hit, so it never changes hit distances or picking.
const shadingLibrary = `${studioLightingGlsl}
// Material beyond a section cut is hidden, so it neither occludes nor casts shadows.
float visibleSdf(vec3 q) {
  vec3 overflow = q - sectionMax;
  return max(sceneSdf(q), max(overflow.x, max(overflow.y, overflow.z)));
}

float aoTap(vec3 p, vec3 n, vec3 direction, float distance) {
  float expected = distance * dot(direction, n);
  return clamp((expected - visibleSdf(p + direction * distance)) / distance, 0.0, 1.0);
}

// Hemisphere AO: one tap along the normal, four tilted at 35 degrees, and one
// long-range tap. Strides follow the field pitch; the long tap also follows the
// part size. Draft frames use three taps along the normal.
float hemisphereAO(vec3 p, vec3 n) {
  float stride = organicBionic ? 0.9 * organicPitch : min(0.075 * cellSizeMm, 0.55 * maxWall);
  float far = max(6.0 * stride, 0.022 * max(domainSize.x, max(domainSize.y, domainSize.z)));
  float occlusion = 0.0, total = 0.0;
  if (studio) {
    // Duff et al. (2017) branchless orthonormal basis.
    float s = n.z >= 0.0 ? 1.0 : -1.0;
    float a = -1.0 / (s + n.z);
    float b = n.x * n.y * a;
    vec3 t1 = vec3(1.0 + s * n.x * n.x * a, s * b, -s * n.x);
    vec3 t2 = vec3(b, s + n.y * n.y * a, -n.y);
    const float c35 = 0.819152, s35 = 0.573576;
    float tilted = 2.2 * stride;
    occlusion += aoTap(p, n, n, stride);
    occlusion += 0.55 * aoTap(p, n, c35 * n + s35 * t1, tilted);
    occlusion += 0.55 * aoTap(p, n, c35 * n - s35 * t1, tilted);
    occlusion += 0.55 * aoTap(p, n, c35 * n + s35 * t2, tilted);
    occlusion += 0.55 * aoTap(p, n, c35 * n - s35 * t2, tilted);
    occlusion += 0.8 * aoTap(p, n, n, far);
    total = 4.0;
  } else {
    occlusion += aoTap(p, n, n, stride);
    occlusion += 0.8 * aoTap(p, n, n, 2.5 * stride);
    occlusion += 0.8 * aoTap(p, n, n, far);
    total = 2.6;
  }
  // Interreflection keeps real crevices out of pure black.
  return clamp(1.0 - 1.5 * occlusion / total, 0.22, 1.0);
}

// Distance at which a ray leaves the visible section box.
float sectionExit(vec3 origin, vec3 direction) {
  vec3 safe = mix(direction, vec3(1e-8), step(abs(direction), vec3(1e-8)));
  vec3 t0 = -origin / safe, t1 = (sectionMax - origin) / safe;
  vec3 leaves = max(t0, t1);
  return min(leaves.x, min(leaves.y, leaves.z));
}

// Soft shadow sphere-traced toward the key light, penumbra k = 10.
float softShadow(vec3 p, vec3 n, vec3 l) {
  vec3 origin = p + n * (2.0 * epsilon);
  float leave = sectionExit(origin, l);
  float t = 2.0 * epsilon;
  if (leave <= t) return 1.0;
  float minStep = max(leave / 80.0, epsilon);
  float result = 1.0;
  for (int i = 0; i < ${softShadowSteps}; ++i) {
    if (t >= leave) break;
    float h = visibleSdf(origin + l * t);
    result = min(result, 10.0 * h / t);
    if (result <= 0.0) break;
    t += clamp(h, minStep, 0.125 * leave);
  }
  result = clamp(result, 0.0, 1.0);
  return result * result * (3.0 - 2.0 * result);
}

float grainHash(vec3 p) {
  p = fract(p * 0.1031);
  p += dot(p, p.zyx + 31.32);
  return fract((p.x + p.y) * p.z);
}

// Smooth value noise in [-1, 1]^3, anchored to the part.
vec3 grainNoise(vec3 x) {
  vec3 i = floor(x), f = x - i;
  f = f * f * (3.0 - 2.0 * f);
  vec3 sum = vec3(0.0);
  for (int k = 0; k < 8; ++k) {
    vec3 o = vec3(float(k & 1), float((k >> 1) & 1), float((k >> 2) & 1));
    vec3 w = mix(1.0 - f, f, o);
    vec3 c = i + o;
    sum += w.x * w.y * w.z * vec3(grainHash(c), grainHash(c + 17.31), grainHash(c + 41.73));
  }
  return 2.0 * sum - 1.0;
}

struct Finish {
  vec3 diffuse;
  vec3 F0;
  float roughness;
  float wrap;
};

const vec3 titaniumF0 = vec3(0.542, 0.497, 0.449);
const vec3 aluminumF0 = vec3(0.913, 0.922, 0.924);

// Single exit: the Direct3D HLSL compiler warns about struct returns in branches.
Finish surfaceFinish(vec3 p) {
  Finish result = Finish(vec3(0.0), titaniumF0, finish == 1 ? 0.48 : 0.28, 0.0);
  if (finish == 4) {
    float stress = clamp(sampleField(fieldTexture, fieldTaps(p)).g, 0.0, 1.0) * 4.0;
    int band = min(3, int(floor(stress)));
    vec3 color = mix(stressPalette[band], stressPalette[band + 1], stress - float(band));
    // Scaled so a key-lit face shows the palette colour itself.
    result = Finish(0.72 * color, vec3(0.04), 0.5, 0.45);
  } else if (finish == 3) {
    result = Finish(vec3(0.5, 0.4, 0.28), vec3(0.035), 0.6, 0.3);
  } else if (finish == 2) {
    result = Finish(vec3(0.0), aluminumF0, 0.18, 0.0);
  }
  return result;
}

// Bead-blasted titanium: a micro-normal of at most 0.02 rad at a 0.3 mm grain.
// It fades out once the grain is smaller than a pixel, so it never shimmers.
// A grain tint is added whose scale is never finer than 1.5 pixels.
const float grainMm = 0.3;
vec3 blastNormal(vec3 p, vec3 n, float footprint) {
  float fade = 1.0 - smoothstep(0.6, 2.0, footprint / grainMm);
  if (fade <= 0.0) return n;
  vec3 g = grainNoise(p / grainMm);
  vec3 tangential = g - n * dot(g, n);
  tangential /= max(1.0, length(tangential));
  return normalize(n + 0.02 * fade * tangential);
}

float blastGrain(vec3 p, float footprint) {
  float level = log2(max(1.0, 1.5 * footprint / grainMm));
  float lo = floor(level);
  float a = grainNoise(p / (grainMm * exp2(lo)) + 7.1).x;
  float b = grainNoise(p / (grainMm * exp2(lo + 1.0)) + 3.7).x;
  return mix(a, b, level - lo);
}
`

const mainShader = `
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
    vec2 bounds;
    float phi = materialSdf(at, boxInterior(at), raw, distance, norm, caps, bounds);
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
    // Shell + TPMS: the hardware composition of the topology bounds the material below, that of +1e20 above.
    if (shellInfill) clear = max(clear, (phi > 0.0 ? bounds.x : -bounds.y) / max(otherSlope, 1e-20));
    if (featureCount == 0 && !organicBionic && !shellInfill && hasSolid && phi < 0.0) {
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
  vec3 v = -ray;
  float footprint = t * pixelAngle;
  Finish surface = surfaceFinish(p);
  if (finish == 1 && !cut) {
    n = blastNormal(p, n, footprint);
    float grain = blastGrain(p, footprint);
    surface.F0 *= 1.0 + 0.045 * grain;
    surface.roughness += 0.04 * grain;
  }
  float NoV = max(dot(n, v), 1e-4);
  float ao = cut ? 1.0 : hemisphereAO(p, n);
  float keyShadow = softShadows && studio && !cut && dot(n, studioKey) > 0.0 ? softShadow(p, n, studioKey) : 1.0;
  // Direct light is never ambient-occluded. Only the soft shadow gates the key.
  vec3 lit = studioDirect(n, v, studioKey, studioKeyIrradiance * keyShadow, surface.diffuse, surface.F0, surface.roughness, surface.wrap)
    + studioDirect(n, v, studioFill, studioFillIrradiance, surface.diffuse, surface.F0, surface.roughness, surface.wrap);
  // Split-sum environment with AO and specular occlusion (Lagarde 2014).
  vec3 reflected = reflect(ray, n);
  vec3 environmentF = envBRDFApprox(surface.F0, surface.roughness, NoV);
  float specularAO = clamp(pow(NoV + ao, exp2(-16.0 * surface.roughness - 1.0)) - 1.0 + ao, 0.5 * ao, 1.0);
  float keyAlong = smoothstep(0.75, 0.97, dot(reflected, studioKey));
  lit += studioRadiance(reflected, surface.roughness) * environmentF * specularAO * mix(1.0, keyShadow, keyAlong);
  lit += studioIrradiance(n) * surface.diffuse * ao;
  if (cut) {
    vec3 capBase = finish == 3 || finish == 4 ? surface.diffuse : 0.62 * surface.F0;
    float capLight = 0.72 + 0.28 * max(dot(n, studioKey), 0.0);
    lit = mix(lit, capBase * vec3(1.16, 1.04, 0.9) * capLight, 0.76);
  }
  vec4 clip = worldToClip * vec4(p, 1.0);
  gl_FragDepth = 0.5 + 0.5 * (clip.z / clip.w);
  fragColor = vec4(lit, 1.0);
  #include <tonemapping_fragment>
  #include <colorspace_fragment>
}
`

const fragmentShader = fragmentHeader + sdfLibrary + shadingLibrary + mainShader

const groundVertexShader = `
out vec3 worldPoint;
void main() {
  vec4 world = modelMatrix * vec4(position, 1.0);
  worldPoint = world.xyz;
  gl_Position = projectionMatrix * viewMatrix * world;
}
`

// The ground shadow catcher shares the field textures and uniforms. It traces
// from the floor toward the key light through the domain box and darkens a
// soft pool of light that fades into the background.
const groundFragmentShader = fragmentHeader + `
uniform vec3 groundCenter;
uniform float groundRadius;
uniform bool groundHidden;
uniform int groundSteps;
` + sdfLibrary + studioLightingGlsl + `
void main() {
  if (groundHidden) discard;
  vec2 offset = (worldPoint.xz - groundCenter.xz) / groundRadius;
  float fade = 1.0 - smoothstep(0.2, 1.0, length(offset));
  if (fade <= 0.0) discard;
  vec3 origin = worldPoint;
  vec3 l = studioKey;
  vec3 t0 = -origin / l, t1 = (domainSize - origin) / l;
  vec3 enters = min(t0, t1), leaves = max(t0, t1);
  float enter = max(0.0, max(enters.x, max(enters.y, enters.z)));
  float leave = min(leaves.x, min(leaves.y, leaves.z));
  float visibility = 1.0;
  // Draft frames (groundSteps = 0) skip the trace for fast orbiting on weak GPUs.
  if (groundSteps > 0 && leave > enter) {
    float t = enter;
    // Every step advances at least span / steps, so the trace always reaches
    // the exit: a long grazing path cannot run out of steps before the solid
    // it passes through (which left a speckled band under flat top webs).
    float minStep = (leave - enter) / float(groundSteps);
    for (int i = 0; i < ${groundShadowSteps.studio}; ++i) {
      if (i >= groundSteps || t >= leave) break;
      float h = sceneSdf(origin + l * t);
      visibility = min(visibility, 10.0 * h / t);
      if (visibility <= 0.0) break;
      t += clamp(h, minStep, 0.25 * (leave - enter));
    }
    // Material flush with the exit face (a web on the domain top) always shades.
    if (visibility > 0.0) visibility = min(visibility, 10.0 * sceneSdf(origin + l * (leave - 0.25 * minStep)) / leave);
    visibility = clamp(visibility, 0.0, 1.0);
    visibility = visibility * visibility * (3.0 - 2.0 * visibility);
  }
  // Contact occlusion straight above the floor.
  float lift = -origin.y;
  float reach = 0.03 * max(domainSize.x, domainSize.z);
  float contact = 0.0;
  for (int i = 1; i <= 2; ++i) {
    float d = reach * float(i * i) * 0.25;
    contact += clamp((d - sceneSdf(vec3(origin.x, d, origin.z))) / (d + lift), 0.0, 1.0);
  }
  float light = (0.2 + 0.8 * visibility) * (1.0 - 0.3 * contact);
  fragColor = vec4(vec3(0.052, 0.057, 0.064) * light, fade);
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
    stressPalette: { value: implicitStressPalette },
    organicBionic: { value: false }, shellInfill: { value: false }, organicPitch: { value: 0 },
    featureCount: { value: 0 }, finish: { value: 0 }, studio: { value: true }, softShadows: { value: true }, pixelAngle: { value: 0 },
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
  const drawingBuffer = new Vector2()
  mesh.onBeforeRender = (renderer, _scene, camera) => {
    const max = uniforms.sectionMax.value.copy(size)
    for (const plane of planes) {
      const axis = plane.normal.x ? 0 : plane.normal.y ? 1 : 2
      max.setComponent(axis, plane.constant)
    }
    uniforms.worldToClip.value.multiplyMatrices(camera.projectionMatrix, camera.matrixWorldInverse)
    uniforms.cameraNear.value = (camera as PerspectiveCamera).near
    uniforms.cameraFar.value = (camera as PerspectiveCamera).far
    // Size of one pixel at unit distance, for screen-stable surface grain.
    const height = Math.max(1, renderer.getDrawingBufferSize(drawingBuffer).y)
    uniforms.pixelAngle.value = 2 * Math.tan(MathUtils.degToRad((camera as PerspectiveCamera).fov ?? 37) / 2) / height
    material.uniformsNeedUpdate = true
  }
  // Ground shadow catcher, a soft light pool slightly below the domain. It
  // shares the field textures and uniforms by reference, so it follows every
  // solver frame without extra uploads.
  const span = size.length()
  const groundRadius = 0.75 * Math.hypot(size.x, size.z) + 0.8 * size.y
  const groundY = -0.004 * span
  const groundUniforms = {
    ...uniforms,
    groundCenter: { value: new Vector3(size.x / 2, groundY, size.z / 2) }, groundRadius: { value: groundRadius },
    groundHidden: { value: false }, groundSteps: { value: groundShadowSteps.studio as number },
  }
  const groundMaterial = new ShaderMaterial({ glslVersion: GLSL3, vertexShader: groundVertexShader, fragmentShader: groundFragmentShader,
    uniforms: groundUniforms, side: FrontSide, transparent: true, depthWrite: false, toneMapped: false })
  const groundGeometry = new PlaneGeometry(2 * groundRadius, 2 * groundRadius)
  groundGeometry.rotateX(-Math.PI / 2)
  groundGeometry.translate(size.x / 2, groundY, size.z / 2)
  const ground = new Mesh(groundGeometry, groundMaterial)
  ground.name = 'implicitGround'
  ground.raycast = () => {}
  ground.renderOrder = -1
  ground.onBeforeRender = () => {
    // A section view shows the inside of the part, so it has no floor.
    groundUniforms.groundHidden.value = planes.length > 0
    groundMaterial.uniformsNeedUpdate = true
  }
  mesh.add(ground)
  return {
    mesh,
    ground,
    /** Draft frames drop soft shadows, use 3 AO taps and skip the ground shadow trace. */
    setQuality(quality: ImplicitRenderQuality, shadows = true) {
      uniforms.studio.value = quality === 'studio'
      uniforms.softShadows.value = shadows
      groundUniforms.groundSteps.value = groundShadowSteps[quality]
    },
    dispose() {
      mesh.removeFromParent()
      ground.removeFromParent()
      groundGeometry.dispose()
      groundMaterial.dispose()
      geometry.dispose()
      material.dispose()
    },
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
      const organic = isSolidImplicit(settings.style)
      const infill = settings.style === 'shellInfill' ? shellInfillWalls(settings) : undefined
      uniforms.minWall.value = infill?.minWallMm ?? settings.minWallMm
      uniforms.maxWall.value = infill?.maxWallMm ?? settings.maxWallMm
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
      uniforms.shellInfill.value = !!infill
      uniforms.organicPitch.value = Math.min(...next.size.map((span, axis) => span / next.dimensions[axis]))
      uniforms.skinMm.value = organic ? 0 : infill ? infill.skinMm : implicitSkinThickness(settings)
      uniforms.blendMm.value = settings.blendMm
      uniforms.epsilon.value = hitEpsilon(next, settings)
      uniforms.lattice.value = tpmsTypes.indexOf(settings.lattice)
      const usesTopology = organic || (!infill && settings.composition !== 'gradedLattice')
      const wallRange = 0.5 * (uniforms.maxWall.value - uniforms.minWall.value)
      const driver = infill ? (infill.graded ? 1 : 2)
        : wallRange === 0 || settings.driver === 'uniform' ? 2 : settings.driver === 'density' ? 0 : 1
      uniforms.driver.value = driver
      uniforms.usesTopology.value = usesTopology
      uniforms.finish.value = Math.max(0, implicitColorModes.indexOf(color))
      uniforms.gradeSlopes.value.set(...(driver < 2 ? next.slopes[driver] : next.slopes[0])).multiplyScalar(driver < 2 ? wallRange : 0)
      uniforms.solidSlopes.value.set(...next.slopes[2]).multiplyScalar(Number(next.hasSolid))
      uniforms.topologySlopes.value.set(...next.slopes[3]).multiplyScalar(Number(usesTopology || !!infill))
      uniforms.voidSlopes.value.set(...next.slopes[4])
    },
  }
}
