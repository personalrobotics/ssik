// The page's materials: Menagerie's palette recast as porcelain and graphite,
// and a rim-lit (Fresnel) ghost that is clear where the surface faces you.
import * as THREE from 'three';

export const porcelain = () =>
  new THREE.MeshPhysicalMaterial({ color: '#f3f0ea', roughness: 0.38, clearcoat: 0.35, clearcoatRoughness: 0.5 });
export const graphite = () => new THREE.MeshPhysicalMaterial({ color: '#2a2f38', roughness: 0.55, metalness: 0.15 });

// A ghost; set its colour with material.uniforms.color.value.
export function ghost(color) {
  return new THREE.ShaderMaterial({
    uniforms: { color: { value: new THREE.Color(color) } },
    transparent: true, depthWrite: false,
    vertexShader: `varying vec3 vN; varying vec3 vV;
      void main() { vec4 mv = modelViewMatrix * vec4(position, 1.0);
        vN = normalize(normalMatrix * normal); vV = normalize(-mv.xyz); gl_Position = projectionMatrix * mv; }`,
    fragmentShader: `uniform vec3 color; varying vec3 vN; varying vec3 vV;
      void main() { float f = pow(1.0 - abs(dot(normalize(vN), normalize(vV))), 2.2);
        gl_FragColor = vec4(color, mix(0.03, 0.75, f)); }`,
  });
}
