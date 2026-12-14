import React, {useMemo} from 'react';
import {Color} from 'three';

// Intersect a view ray with the floor for each pixel. This keeps the grid
// anchored in world space without allocating more geometry as the camera moves.
const vertexShader = `
  varying vec3 worldRay;
  void main() {
    vec2 screen = position.xy;
    vec3 ray = vec3(screen.x / projectionMatrix[0][0], screen.y / projectionMatrix[1][1], -1.0);
    worldRay = ray * mat3(viewMatrix);
    gl_Position = vec4(screen, 1.0, 1.0);
  }
`;

const fragmentShader = `
  uniform vec3 canvasColor;
  uniform vec3 gridColor;
  varying vec3 worldRay;

  float gridLine(vec2 point, float spacing, vec2 footprint) {
    vec2 distanceToLine = abs(fract(point / spacing + 0.5) - 0.5) * spacing;
    vec2 pixels = distanceToLine / max(footprint, vec2(0.000001));
    return 1.0 - smoothstep(0.15, 1.15, min(pixels.x, pixels.y));
  }

  void main() {
    float rayY = worldRay.y < 0.0 ? min(worldRay.y, -0.000001) : max(worldRay.y, 0.000001);
    float distanceAlongRay = (-4.86 - cameraPosition.y) / rayY;
    vec2 point = cameraPosition.xz + distanceAlongRay * worldRay.xz;
    vec2 footprint = fwidth(point);
    // Crossfade adjacent world-aligned scales before their lines alias.
    float level = log2(max(0.000001, 14.0 * max(footprint.x, footprint.y)));
    float spacing = exp2(floor(level));
    float lines = mix(gridLine(point, spacing, footprint),
                      gridLine(point, 2.0 * spacing, footprint), smoothstep(0.0, 1.0, fract(level)));
    float horizon = smoothstep(0.005, 0.12, abs(normalize(worldRay).y));
    if (distanceAlongRay <= 0.0) discard;
    gl_FragColor = vec4(mix(canvasColor, gridColor, lines * horizon), 1.0);
    #include <colorspace_fragment>
  }
`;

export function GroundGrid({background, color}) {
  const uniforms = useMemo(() => ({
    canvasColor: {value: new Color(background)},
    gridColor: {value: new Color(color)},
  }), [background, color]);
  return <mesh frustumCulled={false} renderOrder={-1000} raycast={() => null}>
    <planeGeometry args={[2, 2]}/>
    <shaderMaterial uniforms={uniforms} vertexShader={vertexShader} fragmentShader={fragmentShader}
      depthTest={false} depthWrite={false} toneMapped={false}/>
  </mesh>;
}
