import { Geometry, Mesh, Program, Renderer, Texture, Transform } from 'ogl';
import { gaussians, mulberry32 } from '../lib/gp';
import { Y_BOTTOM, Y_TOP } from '../lib/domain';

/**
 * The static. Every speck is a sample from the model, placed on the GPU:
 *
 *   loose specks    y = mean(x) + z · sd(x)
 *   threaded specks y = mean(x) + one whole curve drawn from the posterior
 *
 * z turns slowly as z₁cos t + z₂sin t. A pair of independent normals rotated
 * like this is still exactly normal, so the picture moves without ever
 * misstating the uncertainty.
 */

type Rgb = [number, number, number];

interface FieldOptions {
  cols: number;
  draws: number;
  specks: number;
  priorSd: number;
  ink: Rgb;
  bone: Rgb;
  fit: Rgb;
}

const MODEL = /* glsl */ `
  uniform sampler2D tModel;
  uniform float uCols;
  uniform float uPriorSd;
  uniform vec2 uView;
  uniform vec2 uSize;

  float texel(float u) { return (clamp(u, 0.0, 1.0) * (uCols - 1.0) + 0.5) / uCols; }
  vec2 model(float u) { return texture(tModel, vec2(texel(u), 0.5)).xy; }
  float clipX(float u) { return (u - uView.x) / (uView.y - uView.x) * 2.0 - 1.0; }
  float clipY(float y) { return (y - (${Y_BOTTOM.toFixed(3)})) / ${(Y_TOP - Y_BOTTOM).toFixed(3)} * 2.0 - 1.0; }
`;

const SPECK_VERTEX = /* glsl */ `#version 300 es
  precision highp float;
  in vec4 seed;  // time, phase, speed, curve number (or -1)
  in vec3 gauss; // two standard normals, then a size from 0 to 1
  uniform sampler2D tDraws;
  uniform float uDraws;
  uniform float uTime;
  uniform float uDpr;
  uniform float uProbe;
  ${MODEL}
  out float vAlpha;
  out float vFit;

  void main() {
    float u = fract(seed.x + uTime * 0.0011 * (0.4 + gauss.z));
    vec2 m = model(u);
    bool threaded = seed.w >= 0.0;
    float turn = seed.y + uTime * seed.z;
    float off;
    if (threaded) {
      vec2 pair = texture(tDraws, vec2(texel(u), (seed.w + 0.5) / uDraws)).xy;
      off = pair.x * cos(turn) + pair.y * sin(turn) + gauss.x * m.y * 0.025;
    } else {
      off = (gauss.x * cos(turn) + gauss.y * sin(turn)) * m.y;
    }

    float known = clamp(1.0 - m.y / uPriorSd, 0.0, 1.0);
    float shimmer = 0.62 + 0.38 * sin(uTime * (1.2 + 2.4 * gauss.z) + seed.y * 9.0);
    float probed = exp(-pow((u - uProbe) / (0.0035 * (uView.y - uView.x)), 2.0));
    vAlpha = (threaded ? 0.9 : 0.62) * mix(shimmer, 1.0, known) * mix(1.0, 0.36, known) + probed * 0.7;
    vFit = known * known * exp(-pow(off / 0.055, 2.0));

    gl_Position = vec4(clipX(u), clipY(m.x + off), 0.0, 1.0);
    gl_PointSize = (threaded ? 1.35 : 1.2 + 1.7 * gauss.z * gauss.z * gauss.z) * max(uDpr, 1.15) + probed;
  }
`;

const SPECK_FRAGMENT = /* glsl */ `#version 300 es
  precision highp float;
  uniform vec3 uBone;
  uniform vec3 uFit;
  in float vAlpha;
  in float vFit;
  out vec4 color;

  void main() {
    float d = length(gl_PointCoord - 0.5) * 2.0;
    float a = vAlpha * smoothstep(1.0, 0.35, d);
    color = vec4(mix(uBone, uFit, vFit) * a, a);
  }
`;

const CURVE_VERTEX = /* glsl */ `#version 300 es
  precision highp float;
  in vec2 edge; // time, side of the line
  uniform float uWidth;
  ${MODEL}
  out float vSide;
  out float vKnown;

  void main() {
    float e = 0.002;
    vec2 a = vec2(clipX(edge.x - e), clipY(model(edge.x - e).x)) * uSize;
    vec2 b = vec2(clipX(edge.x + e), clipY(model(edge.x + e).x)) * uSize;
    vec2 along = normalize(b - a);
    vec2 m = model(edge.x);
    vec2 at = vec2(clipX(edge.x), clipY(m.x));
    vSide = edge.y;
    vKnown = clamp(1.0 - m.y / uPriorSd, 0.0, 1.0);
    gl_Position = vec4(at + vec2(-along.y, along.x) * edge.y * uWidth / uSize, 0.0, 1.0);
  }
`;

const CURVE_FRAGMENT = /* glsl */ `#version 300 es
  precision highp float;
  uniform vec3 uFit;
  in float vSide;
  in float vKnown;
  out vec4 color;

  void main() {
    float d = abs(vSide);
    float core = smoothstep(0.085, 0.04, d);
    float glow = pow(1.0 - d, 3.0) * 0.42;
    float a = (core + glow) * pow(vKnown, 1.25);
    color = vec4(uFit * a, a);
  }
`;

export class Field {
  private renderer: Renderer;
  private scene = new Transform();
  private uniforms;
  private model: Texture;
  private draws: Texture;
  private modelData: Float32Array;
  private drawData: Float32Array;
  private specks: Geometry;
  private count: number;

  constructor(
    canvas: HTMLCanvasElement,
    options: FieldOptions,
  ) {
    const { cols, draws, specks, priorSd, ink, bone, fit } = options;
    this.renderer = new Renderer({
      canvas,
      webgl: 2,
      alpha: false,
      antialias: false,
      depth: false,
      dpr: Math.min(window.devicePixelRatio || 1, 2),
    });
    const gl = this.renderer.gl;
    if (!(gl instanceof WebGL2RenderingContext)) throw new Error('WebGL 2 is not available');
    gl.clearColor(ink[0], ink[1], ink[2], 1);

    this.modelData = new Float32Array(cols * 4);
    this.drawData = new Float32Array(cols * draws * 4);
    const texture = (image: Float32Array, height: number) =>
      new Texture(gl, {
        image,
        width: cols,
        height,
        type: gl.FLOAT,
        format: gl.RGBA,
        internalFormat: gl.RGBA16F,
        minFilter: gl.LINEAR,
        magFilter: gl.LINEAR,
        generateMipmaps: false,
        flipY: false,
      });
    this.model = texture(this.modelData, 1);
    this.draws = texture(this.drawData, draws);

    this.uniforms = {
      tModel: { value: this.model },
      tDraws: { value: this.draws },
      uCols: { value: cols },
      uDraws: { value: draws },
      uPriorSd: { value: priorSd },
      uView: { value: [0, 1] },
      uSize: { value: [1, 1] },
      uTime: { value: 0 },
      uDpr: { value: this.renderer.dpr },
      uWidth: { value: 24 },
      uProbe: { value: -1 },
      uBone: { value: bone },
      uFit: { value: fit },
    };

    const program = (vertex: string, fragment: string) => {
      const p = new Program(gl, {
        vertex,
        fragment,
        uniforms: this.uniforms,
        transparent: true,
        depthTest: false,
        depthWrite: false,
        cullFace: false,
      });
      p.setBlendFunc(gl.ONE, gl.ONE);
      return p;
    };

    this.count = specks;
    this.specks = this.speckGeometry(specks, draws);
    new Mesh(gl, {
      mode: gl.POINTS,
      geometry: this.specks,
      program: program(SPECK_VERTEX, SPECK_FRAGMENT),
      frustumCulled: false,
    }).setParent(this.scene);

    new Mesh(gl, {
      mode: gl.TRIANGLE_STRIP,
      geometry: this.curveGeometry(640),
      program: program(CURVE_VERTEX, CURVE_FRAGMENT),
      frustumCulled: false,
    }).setParent(this.scene);
  }

  private speckGeometry(count: number, draws: number): Geometry {
    const random = mulberry32(1503);
    const normal = gaussians(count * 2, random);
    const seed = new Float32Array(count * 4);
    const gauss = new Float32Array(count * 3);
    for (let i = 0; i < count; i++) {
      const threaded = i % 20 < 11;
      const curve = threaded ? Math.floor(random() * draws) : -1;
      seed[i * 4] = random();
      // Specks on the same curve share a phase, or the curve would fall apart.
      seed[i * 4 + 1] = threaded ? curve * 2.399963 : random() * Math.PI * 2;
      seed[i * 4 + 2] = threaded ? 0.16 : (0.1 + 0.4 * random()) * (random() < 0.5 ? -1 : 1);
      seed[i * 4 + 3] = curve;
      gauss[i * 3] = normal[i * 2]!;
      gauss[i * 3 + 1] = normal[i * 2 + 1]!;
      gauss[i * 3 + 2] = random();
    }
    return new Geometry(this.renderer.gl, {
      seed: { size: 4, data: seed },
      gauss: { size: 3, data: gauss },
    });
  }

  private curveGeometry(steps: number): Geometry {
    const edge = new Float32Array(steps * 4);
    for (let i = 0; i < steps; i++) {
      const u = i / (steps - 1);
      edge.set([u, -1, u, 1], i * 4);
    }
    return new Geometry(this.renderer.gl, { edge: { size: 2, data: edge } });
  }

  /** Hand the current state of the model to the GPU. */
  setModel(mean: Float32Array, sd: Float32Array, a: Float32Array, b: Float32Array): void {
    for (let c = 0; c < mean.length; c++) {
      this.modelData[c * 4] = mean[c]!;
      this.modelData[c * 4 + 1] = sd[c]!;
    }
    for (let i = 0; i < a.length; i++) {
      this.drawData[i * 4] = a[i]!;
      this.drawData[i * 4 + 1] = b[i]!;
    }
    this.model.needsUpdate = true;
    this.draws.needsUpdate = true;
  }

  resize(width: number, height: number): void {
    this.renderer.setSize(width, height);
    this.uniforms.uSize.value = [width, height];
  }

  /** Milliseconds to draw one frame, waiting for the GPU to really finish. */
  cost(): number {
    const { gl } = this.renderer;
    const pixel = new Uint8Array(4);
    const draw = () => {
      this.render(0, 0, 1, -1);
      gl.readPixels(0, 0, 1, 1, gl.RGBA, gl.UNSIGNED_BYTE, pixel);
    };
    draw();
    draw();
    const start = performance.now();
    for (let i = 0; i < 4; i++) draw();
    return (performance.now() - start) / 4;
  }

  /** Draw only a share of the specks, for machines that cannot keep up. */
  thin(share: number): void {
    this.specks.setDrawRange(0, Math.floor(this.count * share));
  }

  /**
   * `from` and `to` are the visible slice of the time axis, 0 to 1.
   * `probe` is the moment being read, which lights up, or -1.
   */
  render(seconds: number, from: number, to: number, probe: number): void {
    this.uniforms.uProbe.value = probe;
    this.uniforms.uTime.value = seconds;
    this.uniforms.uView.value = [from, to];
    this.renderer.render({ scene: this.scene, sort: false, frustumCull: false });
  }
}
