import {
  BackSide, GLSL3, Mesh, PMREMGenerator, Scene, ShaderMaterial, SphereGeometry, Vector3,
  type Texture, type WebGLRenderer,
} from 'three'

// One analytic photo studio, shared by the implicit ray marcher (evaluated per
// pixel) and the FEM CAD meshes (baked once into a PMREM cube map). It needs no
// HDR download, so it works on GitHub Pages, and uses no texture memory in the
// ray marcher. World space is Y-up in millimetres.

/** Direction toward the key light. The key is high on the left, so the shadow falls to the right in the iso view. */
export const studioKeyDirection = new Vector3(-0.55, 1, 0.32).normalize()
/** Direction toward the cool fill light: low, front-right. */
export const studioFillDirection = new Vector3(0.82, 0.3, 0.62).normalize()
const rimDirection = new Vector3(0.18, 0.78, -0.6).normalize()

type Softbox = { direction: Vector3; halfSize: [number, number]; radiance: [number, number, number] }
/** Rectangular softboxes. Half sizes are tangent-plane extents, so 0.4 is about 22°. */
export const studioSoftboxes: Softbox[] = [
  { direction: studioKeyDirection, halfSize: [0.46, 0.32], radiance: [6.2, 5.9, 5.5] },
  { direction: studioFillDirection, halfSize: [0.13, 0.62], radiance: [2.2, 2.4, 2.7] },
  { direction: rimDirection, halfSize: [0.62, 0.17], radiance: [3.4, 3.4, 3.3] },
]

const vec3 = (v: Vector3 | readonly number[]) => {
  const [x, y, z] = v instanceof Vector3 ? v.toArray() : v
  return `vec3(${[x, y, z].map(value => value.toFixed(6)).join(', ')})`
}

function softboxFrame(direction: Vector3) {
  const tangent = new Vector3(0, 1, 0).cross(direction)
  if (tangent.lengthSq() < 1e-8) tangent.set(1, 0, 0)
  tangent.normalize()
  return [tangent, direction.clone().cross(tangent).normalize()] as const
}

const softboxCalls = studioSoftboxes.map(({ direction, halfSize, radiance }) => {
  const [tangent, bitangent] = softboxFrame(direction)
  return `studioSoftbox(d, ${vec3(direction)}, ${vec3(tangent)}, ${vec3(bitangent)}, vec2(${halfSize.map(v => v.toFixed(6)).join(', ')}), ${vec3(radiance)}, spread)`
})

const irradianceTerms = studioSoftboxes.map(({ direction, halfSize, radiance }) =>
  // A softbox of tangent half sizes (a, b) subtends about 4ab sr. Wrap the
  // cosine slightly because the source is an area, not a point.
  `${vec3(radiance)} * ${(4 * halfSize[0] * halfSize[1] / Math.PI).toFixed(6)} * max(0.0, (dot(n, ${vec3(direction)}) + 0.15) / 1.15)`)

/**
 * GLSL ES 3.0 chunk: analytic studio radiance, irradiance, Karis split-sum
 * `EnvBRDFApprox`, and GGX / Smith-correlated / Schlick direct lighting.
 * Radiance is linear. Everything is a pure function, so it is shared between
 * the ray marcher, the ground catcher and the PMREM bake.
 */
export const studioLightingGlsl = `
const float STUDIO_PI = 3.14159265;
const vec3 studioKey = ${vec3(studioKeyDirection)};
const vec3 studioFill = ${vec3(studioFillDirection)};
const vec3 studioKeyIrradiance = vec3(2.7, 2.6, 2.45);
const vec3 studioFillIrradiance = vec3(0.42, 0.5, 0.62);
const vec3 studioFloor = vec3(0.2, 0.202, 0.208);
const vec3 studioHorizon = vec3(0.6, 0.61, 0.63);
const vec3 studioCeiling = vec3(1.05, 0.98, 0.88);

// A softbox in its own tangent plane. Roughness widens the smoothstep edges,
// and the integral is kept close to constant so rough metal does not glow.
vec3 studioSoftbox(vec3 d, vec3 c, vec3 t, vec3 b, vec2 halfSize, vec3 radiance, float spread) {
  float z = dot(d, c);
  if (z <= 0.05) return vec3(0.0);
  vec2 q = abs(vec2(dot(d, t), dot(d, b))) / z;
  vec2 edge = vec2(spread);
  vec2 extent = max(halfSize, edge);
  vec2 window = 1.0 - smoothstep(extent - edge, extent + edge, q);
  return radiance * (window.x * window.y * halfSize.x * halfSize.y / (extent.x * extent.y)) * smoothstep(0.05, 0.25, z);
}

// Dark floor, neutral horizon, warm ceiling.
vec3 studioGradient(vec3 d, float spread) {
  float w = 0.06 + spread;
  vec3 color = mix(studioFloor, studioHorizon, smoothstep(-0.7 - w, -0.1 + w, d.y));
  return mix(color, studioCeiling, smoothstep(0.08 - w, 0.95 + w, d.y));
}

vec3 studioRadiance(vec3 d, float roughness) {
  float alpha = roughness * roughness;
  float spread = 0.012 + 1.6 * alpha;
  return studioGradient(d, 0.6 * alpha) + ${softboxCalls.join(' + ')};
}

// Cosine-weighted irradiance divided by pi, so Lambert diffuse is albedo * this.
// The softboxes stand in for the key and fill, which are also lit directly,
// so they add only a quarter of their area light here. The hemisphere is
// damped so matte finishes keep their form against the bright cyclorama.
vec3 studioIrradiance(vec3 n) {
  float up = 0.5 + 0.5 * n.y;
  vec3 hemisphere = mix(mix(studioFloor, studioHorizon, 0.75), mix(studioHorizon, studioCeiling, 0.62), smoothstep(0.0, 1.0, up));
  return 0.65 * hemisphere + 0.25 * (${irradianceTerms.join(' + ')});
}

// Karis, "Physically Based Shading on Mobile" (2014).
vec3 envBRDFApprox(vec3 F0, float roughness, float NoV) {
  const vec4 c0 = vec4(-1.0, -0.0275, -0.572, 0.022);
  const vec4 c1 = vec4(1.0, 0.0425, 1.04, -0.04);
  vec4 r = roughness * c0 + c1;
  float a004 = min(r.x * r.x, exp2(-9.28 * NoV)) * r.x + r.y;
  vec2 AB = vec2(-1.04, 1.04) * a004 + r.zw;
  return F0 * AB.x + AB.y;
}

float studioGGX(float NoH, float alpha) {
  float a2 = alpha * alpha;
  float f = NoH * NoH * (a2 - 1.0) + 1.0;
  return a2 / (STUDIO_PI * f * f);
}

float studioSmithCorrelated(float NoV, float NoL, float alpha) {
  float a2 = alpha * alpha;
  float v = NoL * sqrt(NoV * NoV * (1.0 - a2) + a2);
  float l = NoV * sqrt(NoL * NoL * (1.0 - a2) + a2);
  return 0.5 / max(v + l, 1e-5);
}

vec3 studioSchlick(vec3 F0, float VoH) {
  float f = pow(1.0 - VoH, 5.0);
  return F0 + (1.0 - F0) * f;
}

// Direct light of irradiance E (at normal incidence) from direction l.
// wrap > 0 softens the terminator for translucent finishes such as bone.
vec3 studioDirect(vec3 n, vec3 v, vec3 l, vec3 E, vec3 diffuseColor, vec3 F0, float roughness, float wrap) {
  float NoL = dot(n, l);
  float lambert = max((NoL + wrap) / (1.0 + wrap), 0.0);
  if (lambert <= 0.0) return vec3(0.0);
  NoL = max(NoL, 0.0);
  vec3 h = normalize(l + v);
  float NoV = max(dot(n, v), 1e-4);
  float NoH = max(dot(n, h), 0.0);
  float VoH = max(dot(v, h), 0.0);
  float alpha = max(roughness * roughness, 0.0064);
  vec3 F = studioSchlick(F0, VoH);
  vec3 specular = studioGGX(NoH, alpha) * studioSmithCorrelated(NoV, NoL, alpha) * F * NoL;
  return E * ((1.0 - F) * diffuseColor * (lambert / STUDIO_PI) + specular);
}
`

const environmentVertex = `
out vec3 direction;
void main() {
  direction = normalize(position);
  gl_Position = projectionMatrix * modelViewMatrix * vec4(position, 1.0);
}
`

const environmentFragment = `
in vec3 direction;
out vec4 fragColor;
${studioLightingGlsl}
void main() {
  fragColor = vec4(studioRadiance(normalize(direction), 0.0), 1.0);
}
`

/** A unit sphere that radiates the studio environment inward, for PMREM baking or debugging. */
export function makeStudioEnvironmentMesh() {
  const material = new ShaderMaterial({ glslVersion: GLSL3, vertexShader: environmentVertex, fragmentShader: environmentFragment,
    side: BackSide, depthWrite: false, depthTest: false, toneMapped: false })
  return new Mesh(new SphereGeometry(1, 64, 32), material)
}

/**
 * Bakes the analytic studio into a prefiltered PMREM once per renderer, for
 * `MeshPhysicalMaterial.envMap`. Returns undefined when the renderer cannot
 * render (for example a test double), so callers keep working without it.
 */
export function createStudioEnvironment(renderer: WebGLRenderer): { texture: Texture; dispose: () => void } | undefined {
  let generator: PMREMGenerator | undefined
  const scene = new Scene()
  const mesh = makeStudioEnvironmentMesh()
  scene.add(mesh)
  try {
    generator = new PMREMGenerator(renderer)
    const target = generator.fromScene(scene, 0, 0.1, 10)
    return { texture: target.texture, dispose: () => target.dispose() }
  } catch {
    return undefined
  } finally {
    generator?.dispose()
    mesh.geometry.dispose()
    mesh.material.dispose()
  }
}
